"""Per-trajectory capture hook for the TSR smoke test.

Lives on the SSH-side verl/RAGEN project (under tools/). Drafted in the research
workspace for review before being shipped over.

Reads a verl ``DataProto`` at the post-recompute capture slot
(``RayAgentTrainer.fit``, line 1311 in ragen.trainer.agent_trainer) and writes
one JSONL line per trajectory per the contract in
``formal_proposal/trajectory_schema.md``.

Diagnostic-only. The hook is:

  * read-only with respect to ``batch`` (no in-place mutation, no field add),
  * ``@torch.no_grad`` so no autograd state is touched,
  * cadence-gated so the common path is a single modulo.

Wiring (two lines in ``RayAgentTrainer.fit()`` right after
``batch = batch.union(old_log_prob)``):

    if self.trajectory_capture is not None:
        self.trajectory_capture.maybe_capture(batch, self.global_steps)

Requires the ctx_manager.py training-mode patch documented in
plan_smoke_4090.md, which removes the ``if self.mode == "val":`` gate at
ragen/llm_agent/ctx_manager.py:1380 so ``non_tensor_batch["history"]`` is
populated during training as well as validation.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

SCHEMA_VERSION = "smoke_v0"


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@dataclass
class TrajectoryCaptureConfig:
    """All knobs the hook needs.

    ``actor_state_dict_fn`` returns the actor's parameter dict at capture time
    — already gathered if FSDP-sharded. Used by the cheap-fingerprint hash;
    keep cheap (no full state_dict materialisation on host RAM per call if
    avoidable).
    """

    run_id: str
    output_dir: str
    tokenizer: Any
    actor_state_dict_fn: Callable[[], Dict[str, torch.Tensor]]
    cadence: int = 10
    capture_all: bool = True
    sokoban_env_seed: Optional[int] = None
    wandb_run_id: Optional[str] = None


# ---------------------------------------------------------------------------
# Capture hook
# ---------------------------------------------------------------------------


class TrajectoryCapture:
    """Cadence-gated, read-only trajectory dumper.

    State held on the instance: the pre-tokenised marker token sequences, the
    resolved output directory (lazy), and the config. No per-step state.
    """

    def __init__(self, cfg: TrajectoryCaptureConfig):
        self.cfg = cfg
        if cfg.tokenizer is None:
            raise ValueError("TrajectoryCapture requires a tokenizer")
        if cfg.actor_state_dict_fn is None:
            raise ValueError(
                "actor_state_dict_fn is required for the cheap-fingerprint hash. "
                "Pass a callable returning the (gathered) actor state_dict."
            )
        
        #Tokenize marker text for matching from trajectory text
        self.tokenizer = cfg.tokenizer

        # <|im_end|> is a single special token so subseq-match in token space
        # is correct for it. The <think>/<answer> tags are NOT special tokens
        # on Qwen2.5 — they BPE-merge with neighbours when packed without
        # whitespace (e.g. ``Up</think><answer>[`` collapses ``>`` + ``<``
        # into a single ``><`` token). Isolated-tokenisation of the tag
        # would not match what appears in the rollout, so we match those
        # in character space inside `_inner_span` instead.
        self._marker_ids: Dict[str, Tuple[int, ...]] = {
            "im_end": self._encode("<|im_end|>"),
        }
        # Role disambiguation: "<|im_start|>assistant" vs "<|im_start|>user".
        # The bare <|im_start|> token does not tell us which role opens the
        # block, so we match the compound pattern.
        self._role_assistant = self._encode("<|im_start|>assistant")
        self._role_user = self._encode("<|im_start|>user")

        #path to save JSON output
        self._out_root: Optional[Path] = None

    def _encode(self, s: str) -> Tuple[int, ...]:
        ids = self.tokenizer.encode(s, add_special_tokens=False)
        if not ids:
            raise ValueError(f"Marker {s!r} encoded to empty token sequence")
        return tuple(ids)

    def _ensure_out_dir(self) -> Path:
        if self._out_root is None:
            root = Path(self.cfg.output_dir) / "runs" / self.cfg.run_id / "trajectories"
            root.mkdir(parents=True, exist_ok=True)
            self._out_root = root
        return self._out_root

    # --- public entry --------------------------------------------------

    @torch.no_grad()
    def maybe_capture(self, batch, global_step: int) -> Optional[Path]:
        #cadence = interval for which the capture function is invoked
        #default 10 meaning we record data once every 10 RL steps (rollout + advantage + update)
        """Cadence-gated. Returns the written path, or None when skipped."""
        if self.cfg.cadence <= 0 or (global_step % self.cfg.cadence) != 0:
            return None
        return self._capture(batch, global_step)

    # --- main path -----------------------------------------------------

    def _capture(self, batch, global_step: int) -> Path:
        #Main script translating data from batch into JSON format
        out_dir = self._ensure_out_dir()
        out_file = out_dir / f"step_{global_step:06d}.jsonl"

        bt = batch.batch

        # Pull tensors once, copy to host. We upcast logprobs bf16 -> fp32 at
        # serialisation time because (a) dkl_metric.md §4 mandates fp32 for
        # any KL math and (b) doing the upcast here means the offline probe
        # never has to know what dtype the trainer ran in.
        input_ids = bt["input_ids"].detach().to("cpu", dtype=torch.long)
        old_log_probs = bt["old_log_probs"].detach().to("cpu", dtype=torch.float32)
        rm_scores = bt["rm_scores"].detach().to("cpu", dtype=torch.float32)

        B, T = input_ids.shape
        # Response-aligned tensors are length T-1 (see RAGEN-2's ctx_manager
        # get_masks_and_scores at line 69: `score_tensor[:, 1:]`). The schema
        # requires len(logprobs) == len(rm_scores) == len(input_ids), so we
        # left-pad with 0.0 at index 0 below. Assert the source shape now so
        # any upstream shape drift fails loud here instead of in the probe.
        assert old_log_probs.shape == (B, T - 1), (
            f"old_log_probs shape {tuple(old_log_probs.shape)} != ({B},{T-1})"
        )
        assert rm_scores.shape == (B, T - 1), (
            f"rm_scores shape {tuple(rm_scores.shape)} != ({B},{T-1})"
        )

        ntb = batch.non_tensor_batch
        if "history" not in ntb:
            # Stock ctx_manager.py only attaches history when mode=="val".
            # The smoke build removes that gate; if this fires, the patch
            # was not applied on the SSH side.
            raise RuntimeError(
                "non_tensor_batch missing 'history'. Apply the ctx_manager "
                "training-mode patch (plan_smoke_4090.md, ctx_manager.py:1380)."
            )
        histories = ntb["history"]
        env_ids = ntb["env_ids"]
        group_ids = ntb["group_ids"]
        # uid is the canonical trajectory id when present; fall back to a
        # row-derived placeholder so we never silently lose disambiguation.
        uids = ntb.get("uid", np.array([f"row_{i}" for i in range(B)], dtype=object))
        # n_turns is informational; derive from history length if absent.
        n_turns = ntb.get(
            "n_turns",
            np.array([len(h) if h is not None else 0 for h in histories], dtype=int),
        )

        if self.cfg.capture_all:
            indices: Sequence[int] = range(B)
        else:
            # Trajectory schema's original "first 32 in batch order" rule.
            # Superseded by the plan's Phase-0 amendment for the smoke run.
            indices = range(min(32, B))

        # One fingerprint per capture step, not per trajectory.
        ckpt_hash = self._fingerprint_actor()

        with out_file.open("w", encoding="utf-8") as fh:
            for i in indices:
                line = self._build_line(
                    i=i,
                    input_ids_row=input_ids[i],
                    old_log_probs_row=old_log_probs[i],
                    rm_scores_row=rm_scores[i],
                    history=list(histories[i]) if histories[i] is not None else [],
                    env_id=int(env_ids[i]),
                    group_id=int(group_ids[i]),
                    uid=str(uids[i]),
                    num_turns=int(n_turns[i]),
                    global_step=global_step,
                    ckpt_hash=ckpt_hash,
                )
                fh.write(json.dumps(line, separators=(",", ":")))
                fh.write("\n")

        return out_file

    # --- per-trajectory packing ----------------------------------------

    def _build_line(
        self,
        *,
        i: int,
        input_ids_row: torch.Tensor,
        old_log_probs_row: torch.Tensor,
        rm_scores_row: torch.Tensor,
        history: List[Dict[str, Any]],
        env_id: int,
        group_id: int,
        uid: str,
        num_turns: int,
        global_step: int,
        ckpt_hash: str,
    ) -> Dict[str, Any]:
        ids = input_ids_row.tolist()
        T = len(ids)

        # logprobs[0] = 0.0 because input_ids[0] has no predecessor (schema
        # §4). Same shift for rm_scores: the trainer-side rm_scores tensor
        # is response-aligned (length T-1) and corresponds to the prediction
        # of input_ids[1..T-1]. Prepending 0.0 keeps `logprobs[span_a:span_b]`
        # and `input_ids[span_a:span_b]` index-aligned, which is what the
        # offline probe assumes when it slices the action span.
        logprobs = [0.0] + old_log_probs_row.tolist()
        rm = [0.0] + rm_scores_row.tolist()
        assert len(logprobs) == T and len(rm) == T

        turns = self._demarcate_turns(ids, history)

        return {
            "schema_version": SCHEMA_VERSION,
            "trajectory_id": uid,
            "env_id": env_id,
            "group_id": group_id,
            "num_turns": num_turns,
            "input_ids": ids,
            "logprobs": logprobs,
            "rm_scores": rm,
            "turns": turns,
            "meta": {
                "schema_version": SCHEMA_VERSION,
                "run_id": self.cfg.run_id,
                "training_step": global_step,
                "model_checkpoint_hash": ckpt_hash,
                "wandb_run_id": self.cfg.wandb_run_id,
                "sokoban_env_seed": self.cfg.sokoban_env_seed,
            },
        }

    # --- span demarcation (trajectory_schema.md §3) --------------------

    def _demarcate_turns(
        self, ids: List[int], history: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Token side is authoritative for the three ranges; history is
        authoritative for env-side fields (reward, actions, info, llm_*).

        If the number of assistant blocks does not match the history length,
        we still emit one turn per max(n_assist, n_hist) and set parse_ok=
        False on turns that lack one side. The probe (dkl_metric.md §5)
        skips non-parse_ok turns, so degraded capture is acceptable; an
        exception here would abort training.
        """
        assistant_blocks = self._find_blocks(ids, self._role_assistant)
        user_blocks = self._find_blocks(ids, self._role_user)

        n_assist = len(assistant_blocks)
        n_hist = len(history)
        n_turns = max(n_assist, n_hist)

        turns: List[Dict[str, Any]] = []
        for t in range(n_turns):
            obs_range = user_blocks[t] if t < len(user_blocks) else None

            if t < n_assist:
                a_start, a_end = assistant_blocks[t]
                reasoning_range = self._inner_span(
                    ids, a_start, a_end, "<think>", "</think>",
                )
                action_range = self._inner_span(
                    ids, a_start, a_end, "<answer>", "</answer>",
                )
                parse_ok = reasoning_range is not None and action_range is not None
            else:
                reasoning_range = None
                action_range = None
                parse_ok = False

            h = history[t] if t < n_hist else {}
            # "actions" is set only when the turn parsed. RAGEN-2 stores an
            # empty list when parsing failed (es_manager._extract_map_valid_actions);
            # we mirror that to avoid two parse_ok signals drifting apart.
            raw_actions = h.get("actions") or []
            metrics = h.get("metrics")
            manager_invalid = bool(h.get("manager_invalid_action", False))

            # final_state_only marks the terminal observation: the env has
            # produced a state but no assistant response follows (e.g. the
            # last user message after the final action). Detect as: there is
            # history but no corresponding assistant block at this index, AND
            # the history entry has no actions.
            final_state_only = (
                t < n_hist
                and t >= n_assist
                and not raw_actions
            )

            turn = {
                "turn_idx": t,
                "obs_range": list(obs_range) if obs_range is not None else None,
                "reasoning_range": list(reasoning_range) if reasoning_range is not None else None,
                "action_range": list(action_range) if action_range is not None else None,
                "reward": float(h.get("reward", 0.0)),
                "actions": [str(a) for a in raw_actions] if parse_ok else [],
                "actions_left": int(h.get("actions_left", 0)),
                "info": _json_safe(h.get("info", {}) or {}),
                "llm_response": str(h.get("llm_response", "") or ""),
                "llm_raw_response": str(h.get("llm_raw_response", "") or ""),
                "parse_ok": parse_ok,
                "final_state_only": final_state_only,
            }
            # Schema: emit manager_invalid_action only when true.
            if manager_invalid:
                turn["manager_invalid_action"] = True
            # Schema: metrics only on the last turn.
            if t == n_turns - 1 and metrics is not None:
                turn["metrics"] = _json_safe(metrics)
            turns.append(turn)

        return turns

    @staticmethod
    def _find_subseq(haystack: Sequence[int], needle: Sequence[int], start: int = 0) -> int:
        """Linear-scan subseq find. Marker patterns are short (<=4 ids), so
        this is fine; KMP/Rabin-Karp would be overkill."""
        nlen = len(needle)
        if nlen == 0:
            return -1
        needle_list = list(needle)
        end = len(haystack) - nlen
        i = start
        while i <= end:
            if haystack[i:i + nlen] == needle_list:
                return i
            i += 1
        return -1

    def _find_blocks(
        self, ids: List[int], role_marker: Tuple[int, ...]
    ) -> List[Tuple[int, int]]:
        """Return half-open (content_start, content_end) for each block opened
        by ``role_marker`` and closed by ``<|im_end|>``. The returned range
        excludes both markers, so it spans only the block's *content*
        positions in input_ids."""
        im_end = self._marker_ids["im_end"]
        rlen = len(role_marker)
        elen = len(im_end)
        out: List[Tuple[int, int]] = []
        i = 0
        while True:
            j = self._find_subseq(ids, role_marker, i)
            if j < 0:
                break
            content_start = j + rlen
            k = self._find_subseq(ids, im_end, content_start)
            if k < 0:
                # Unterminated block at end of sequence (e.g. truncation):
                # skip rather than emit a half-block.
                break
            out.append((content_start, k))
            i = k + elen
        return out

    def _inner_span(
        self,
        ids: List[int],
        lo: int,
        hi: int,
        open_tag: str,
        close_tag: str,
    ) -> Optional[Tuple[int, int]]:
        """Half-open content range strictly between ``open_tag`` and
        ``close_tag`` within the assistant block ``[lo, hi)``. Thin wrapper
        over the module-level :func:`find_inner_span_charspace` so offline
        scripts (backfill, tools/dkl_offline.py) can call the same matcher
        without instantiating a TrajectoryCapture."""
        return find_inner_span_charspace(
            self.tokenizer, ids, lo, hi, open_tag, close_tag,
        )

    # --- cheap-fingerprint actor hash ----------------------------------

    def _fingerprint_actor(self) -> str:
        """Deterministic, low-cost fingerprint of the actor parameters.

        Purpose: detect "wrong checkpoint loaded into offline probe." The
        offline probe should recompute this fingerprint after loading and
        refuse to run if it disagrees with the captured value.

        Method: for each (name, tensor) in the state_dict (sorted by name),
        feed into sha256 the name, the dtype, the shape, and a 64-byte
        prefix + 64-byte suffix of the tensor's raw byte view. Sub-millisecond
        per capture; sensitive to any change in weight values at either end of
        any tensor; insensitive to storage stride or layout. Not cryptographic.
        """
        try:
            sd = self.cfg.actor_state_dict_fn()
        except Exception as exc:
            return f"error:{type(exc).__name__}:{exc.__class__.__module__}"

        h = hashlib.sha256()
        for name in sorted(sd.keys()):
            t = sd[name]
            if not torch.is_tensor(t):
                continue
            h.update(name.encode("utf-8"))
            h.update(str(t.dtype).encode("utf-8"))
            h.update(str(tuple(t.shape)).encode("utf-8"))
            flat = t.detach().to("cpu").contiguous().view(torch.uint8).reshape(-1)
            n = flat.numel()
            if n <= 128:
                h.update(flat.numpy().tobytes())
            else:
                h.update(flat[:64].numpy().tobytes())
                h.update(flat[-64:].numpy().tobytes())
        return h.hexdigest()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def find_inner_span_charspace(
    tokenizer: Any,
    ids: Sequence[int],
    lo: int,
    hi: int,
    open_tag: str,
    close_tag: str,
) -> Optional[Tuple[int, int]]:
    """Half-open token range of the content between ``open_tag`` and
    ``close_tag`` inside ``ids[lo:hi]``. Returns None if either tag is
    missing, out of order, or yields an empty range.

    Match in character space, not token space: Qwen2.5 BPE merges tag
    boundaries with adjacent text when packed without whitespace (e.g.
    ``Up</think><answer>[`` collapses ``>`` + ``<`` into one token
    ``><``), so isolated-tokenisation of each tag does not match what
    actually appears in the rollout. Decode the block token-by-token,
    record which token produced each character, find tags via
    ``str.find()``, then map char positions back to token indices.

    Boundary handling: when a tag boundary falls mid-token (common for
    BPE-merged action boundaries on Qwen2.5), the straddling token is
    included in the content range (rounded outward). Reproducible; may
    include up to one BPE-merged token of markup at each end of the
    action span (e.g. ``>[`` at the start, ``]</`` at the end). The Δ_KL
    probe treats those as ordinary action tokens — the math is unaffected
    by ≤2 extra-token markup tail.

    Exposed at module scope so offline scripts (backfill, dkl_offline)
    can use the same matcher without instantiating a TrajectoryCapture.
    """
    block_ids = ids[lo:hi]
    text_parts: List[str] = []
    char_to_tok: List[int] = []
    for i, tid in enumerate(block_ids):
        chunk = tokenizer.decode([tid])
        text_parts.append(chunk)
        char_to_tok.extend([i] * len(chunk))
    text = "".join(text_parts)

    open_pos = text.find(open_tag)
    if open_pos < 0:
        return None
    content_start_char = open_pos + len(open_tag)
    close_pos = text.find(close_tag, content_start_char)
    if close_pos < 0 or close_pos == content_start_char:
        return None
    if content_start_char >= len(char_to_tok):
        return None

    start_tok_local = char_to_tok[content_start_char]
    end_tok_local = char_to_tok[close_pos - 1] + 1
    if start_tok_local >= end_tok_local:
        return None
    return (lo + start_tok_local, lo + end_tok_local)


def _json_safe(obj: Any) -> Any:
    """Coerce arbitrary env info / metrics dicts to JSON-serialisable.

    Sokoban info is small and predictable but other envs (and future smoke
    variants) may inject numpy scalars / arrays / non-serialisable objects.
    We coerce numpy types, recurse into dicts/lists, and fall back to repr()
    for anything else so capture never crashes on an unexpected field.
    """
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return repr(obj)
