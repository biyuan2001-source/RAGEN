"""Online Δ_KL probe — Phase 3 lift of tools/dkl_offline.py into the trainer.

Spec: Sokoban_test/dkl_metric.md (Form A, single-scale, pad-token mask).
Plan: Sokoban_test/plan_smoke_4090.md §Phase 3 last two bullets.

Mirrors ragen.trainer.collapse_metrics.CollapseDetector's shape:

  * ``should_compute(global_step)``       — cadence gate, identical pattern.
  * ``compute_metrics(batch, actor_compute_logits_fn, global_step)``
                                          — returns Dict[str, float] for
                                            trainer to ``metrics.update(...)``.

The probe scores, for each eligible turn t in the batch:

    dkl_t = sum_l KL( pi_a(. | X_t, z_t)        ||   pi_a(. | X_t^M)        )
                        ^^^ p_1 ^^^                  ^^^ p_2 ^^^
                       full reasoning              pad-masked reasoning

where X_t is the persisted context, z_t the realised reasoning span, M
replaces z_t with the tokenizer pad id (dkl_metric.md §2), and the sum
is over action-token positions (single token under our Sokoban config
but the code handles K > 1 — see plan §2.1 BPE boundary impurity).

Two design decisions that distinguish online from offline:

  1. Uses the trainer's actor via a new diagnostic RPC
     (``actor_rollout_wg.compute_logits_at_positions``) rather than
     loading a separate HF model. The offline probe had to default to
     the base ``Qwen2.5-0.5B-Instruct`` because RAGEN's save_freq does
     not checkpoint every capture step; online sees the live policy and
     avoids that proxy.

  2. Reuses ``self.trajectory_capture._demarcate_turns(...)`` so the
     reasoning/action ranges scored online are byte-identical to the
     ranges captured to JSONL on the same step. No drift between the
     online metric and the offline-reproducible probe.

Multi-GPU: the verl-side patch in
verl/workers/actor/dp_actor.py:_forward_micro_batch handles single-GPU
and FSDP-without-SP today. Under ulysses_sequence_parallel_size > 1 it
raises NotImplementedError with a clear message; the user-facing failure
mode is "disable the probe or set sp_size=1 until the SP gather is
implemented." See Setonix-first-run checklist in plan §Phase 3.
"""

from __future__ import annotations

import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from verl import DataProto


# --- Defaults --------------------------------------------------------------

DEFAULT_COMPUTE_FREQ = 25
DEFAULT_MASK_MODES: Tuple[str, ...] = ("pad",)
DEFAULT_NUM_SAMPLES = 64
DEFAULT_RANDOM_SEED = 0
DEFAULT_EMA_DECAY = 0.9

VALID_MASK_MODES = ("pad", "random")


# --- Config ---------------------------------------------------------------


@dataclass
class DklProbeConfig:
    """Knobs for the online Δ_KL probe.

    ``trajectory_capture`` is required — the probe reuses its turn
    demarcator so the ranges scored online match the ranges captured
    to disk on the same step. Document this constraint in the smoke
    config: ``trainer.dkl_probe.enabled=true`` requires
    ``trainer.trajectory_capture.enabled=true``.
    """

    tokenizer: Any
    trajectory_capture: Any   # ragen.tools.capture_rollouts.TrajectoryCapture
    compute_freq: int = DEFAULT_COMPUTE_FREQ
    mask_modes: Tuple[str, ...] = DEFAULT_MASK_MODES
    num_samples: int = DEFAULT_NUM_SAMPLES
    random_seed: int = DEFAULT_RANDOM_SEED
    ema_decay: float = DEFAULT_EMA_DECAY


# --- Probe ----------------------------------------------------------------


class DklProbe:
    """Cadence-gated, read-only Δ_KL diagnostic over training batches."""

    def __init__(self, cfg: DklProbeConfig):
        if cfg.tokenizer is None:
            raise ValueError("DklProbe requires a tokenizer")
        if cfg.trajectory_capture is None:
            raise ValueError(
                "DklProbe requires a TrajectoryCapture to reuse its "
                "_demarcate_turns matcher. Set "
                "trainer.trajectory_capture.enabled=true when enabling "
                "the probe."
            )
        for m in cfg.mask_modes:
            if m not in VALID_MASK_MODES:
                raise ValueError(
                    f"unknown mask_mode={m!r}; choose from {VALID_MASK_MODES}"
                )
        if not cfg.mask_modes:
            raise ValueError("dkl_probe.mask_modes must be non-empty")

        self.cfg = cfg
        self.tokenizer = cfg.tokenizer
        self.trajectory_capture = cfg.trajectory_capture

        self._pad_id, self._pad_fallback = self._resolve_pad_id(cfg.tokenizer)
        self._vocab_size = self._resolve_vocab_size(cfg.tokenizer)

        # CPU-pinned generator so re-running with the same seed reproduces
        # the random mask across machines.
        self._rng = torch.Generator()
        self._rng.manual_seed(cfg.random_seed)

        # EMA store keyed by mask_mode so pad and random can both EMA
        # independently when both are enabled.
        self._ema_mean: Dict[str, float] = {}

    # --- public surface --------------------------------------------------

    def should_compute(self, global_step: int) -> bool:
        """Mirror CollapseDetector.should_compute: skip step 0, always
        fire step 1 (confirms wiring), then every compute_freq steps."""
        if self.cfg.compute_freq <= 0:
            return False
        if global_step == 0:
            return False
        if global_step == 1:
            return True
        return global_step % self.cfg.compute_freq == 0

    def compute_metrics(
        self,
        batch: DataProto,
        actor_compute_logits_fn: Callable[[DataProto], DataProto],
        global_step: int,
    ) -> Dict[str, float]:
        """Wrapped in try/except: a probe failure must not abort training."""
        if not self.should_compute(global_step):
            return {}

        try:
            return self._compute_metrics_inner(batch, actor_compute_logits_fn, global_step)
        except Exception as exc:  # noqa: BLE001
            print(f"[DklProbe] error at step {global_step}: {exc}")
            traceback.print_exc()
            return {}

    # --- main path ------------------------------------------------------

    def _compute_metrics_inner(
        self,
        batch: DataProto,
        actor_compute_logits_fn: Callable[[DataProto], DataProto],
        global_step: int,
    ) -> Dict[str, float]:
        t0 = time.perf_counter()

        turns = self._collect_eligible_turns(batch)
        n_eligible_total = len(turns)
        if not turns:
            return {"dkl/n_eligible": 0, "dkl/n_scored": 0}

        # Sample if more than num_samples eligible turns.
        if self.cfg.num_samples is not None and len(turns) > self.cfg.num_samples:
            idx = torch.randperm(
                len(turns), generator=self._rng,
            )[: self.cfg.num_samples].tolist()
            turns = [turns[i] for i in idx]

        # Pre-pull tensors from the batch once. We need input_ids per
        # eligible row (NOT the full batch — there's no point packing
        # rows we will not score).
        input_ids = batch.batch["input_ids"]  # (B, T)
        # Attention mask is useful as a sanity check on position validity;
        # we re-derive it per-probe-row from the truncation we apply.

        # Build the probe batch (unmasked + masked rows for each turn).
        metrics: Dict[str, float] = {"dkl/n_eligible": float(n_eligible_total),
                                     "dkl/n_scored": float(len(turns))}

        for mask_mode in self.cfg.mask_modes:
            mode_metrics = self._score_mask_mode(
                turns, input_ids, mask_mode, actor_compute_logits_fn,
            )
            metrics.update(mode_metrics)

        metrics["timing_s/dkl_probe_step"] = time.perf_counter() - t0
        return metrics

    def _score_mask_mode(
        self,
        turns: List["_TurnSpec"],
        input_ids_batch: torch.Tensor,
        mask_mode: str,
        actor_compute_logits_fn: Callable[[DataProto], DataProto],
    ) -> Dict[str, float]:
        """For one mask mode, build the (2N, T_max) probe batch, RPC the
        actor, KL-reduce in fp32, return scalar metrics under
        ``dkl/<mode>/*``.
        """
        N = len(turns)
        device = input_ids_batch.device

        probe_data, keep_mask = self._build_probe_dataproto(
            turns=turns,
            input_ids_batch=input_ids_batch,
            mask_mode=mask_mode,
        )

        # RPC: returns DataProto with batch["extra_logits"] of shape
        # (2N, K_max, V), fp32, on CPU per the new wrapper.
        out = actor_compute_logits_fn(probe_data)
        extra_logits = out.batch["extra_logits"]   # (2N, K_max, V)

        # Reduce in fp32 on CPU (cheap; (2N, K_max, V) at K_max≈8, V≈152K,
        # N=64 is ~620 MB — fine on host RAM).
        assert extra_logits.dtype == torch.float32, "expected fp32 from RPC"
        twoN, K_max, V = extra_logits.shape
        assert twoN == 2 * N, f"expected 2N rows, got {twoN}"

        # Split unmasked (rows 2i) vs masked (rows 2i+1).
        logits_unmasked = extra_logits[0::2]  # (N, K_max, V)
        logits_masked   = extra_logits[1::2]  # (N, K_max, V)

        log_p1 = F.log_softmax(logits_unmasked, dim=-1)
        log_p2 = F.log_softmax(logits_masked,   dim=-1)

        # dkl_metric.md §4 mandates: assert log_p2 finite. If log_p2 has
        # -inf, KL is undefined. With pad_id mask this should never happen
        # (pad is a valid token id), but be loud if it does.
        if not torch.isfinite(log_p2).all():
            print(f"[DklProbe] mode={mask_mode}: log_p2 has non-finite values")
            return {f"dkl/{mask_mode}/error": 1.0}

        per_position_kl = (log_p1.exp() * (log_p1 - log_p2)).sum(dim=-1)  # (N, K_max)

        # Mask out padded K positions (those we filled to make K_max).
        kmask = keep_mask.float()                                          # (N, K_max)
        per_turn_kl = (per_position_kl * kmask).sum(dim=-1)                # (N,) sum across action positions

        # Convert to a python list of floats for reduction.
        dkl_vals = per_turn_kl.detach().cpu().tolist()

        return self._reduce(dkl_vals, mask_mode)

    # --- batch construction ---------------------------------------------

    def _build_probe_dataproto(
        self,
        turns: List["_TurnSpec"],
        input_ids_batch: torch.Tensor,
        mask_mode: str,
    ) -> Tuple[DataProto, torch.Tensor]:
        """Pack 2N rows: even idx = unmasked, odd idx = masked counterfactual.

        All rows padded to ``T_max = max(ae for turn in turns)`` along
        the time axis. ``K_max = max(ae - as for turn in turns)`` along
        the position axis of ``extra_logit_positions``. K-padding fills
        with a valid in-range position (reused last real position) so
        verl's gather never errors; the returned ``keep_mask`` records
        which (row, k) slots are real.

        Returns:
            (probe_data, keep_mask):
                probe_data: DataProto carrying input_ids, attention_mask,
                            position_ids, responses, extra_logit_positions
                            — all shape (2N, ...).
                keep_mask: (N, K_max) bool. True for real action positions.
        """
        N = len(turns)
        device = input_ids_batch.device

        T_max = max(t.action_end for t in turns)
        K_max = max(t.action_end - t.action_start for t in turns)

        # Allocate the packed tensors on CPU first; the RPC dispatcher
        # will move them to the actor's device.
        input_ids = torch.full((2 * N, T_max), self._pad_id, dtype=torch.long)
        attention_mask = torch.zeros((2 * N, T_max), dtype=torch.long)
        position_ids = torch.arange(T_max, dtype=torch.long).unsqueeze(0).expand(2 * N, -1).clone()
        extra_positions = torch.zeros((2 * N, K_max), dtype=torch.long)
        keep_mask = torch.zeros((N, K_max), dtype=torch.bool)

        # Borrow input_ids per row from the trainer batch (CPU view).
        src_input_ids_cpu = input_ids_batch.detach().to("cpu", dtype=torch.long)

        for i, turn in enumerate(turns):
            row_unmasked = 2 * i
            row_masked = 2 * i + 1

            src_row = src_input_ids_cpu[turn.row_index, : turn.action_end]
            # Unmasked: copy source row up to action_end.
            input_ids[row_unmasked, : turn.action_end] = src_row
            # Masked: same, then replace [reasoning_start:reasoning_end] per mode.
            input_ids[row_masked, : turn.action_end] = src_row.clone()
            self._apply_mask_inplace(
                row=input_ids[row_masked],
                reasoning_start=turn.reasoning_start,
                reasoning_end=turn.reasoning_end,
                mask_mode=mask_mode,
            )

            # Attention mask: 1 over the active prefix.
            attention_mask[row_unmasked, : turn.action_end] = 1
            attention_mask[row_masked,   : turn.action_end] = 1

            # extra_logit_positions: positions whose logits predict tokens
            # at [action_start, ..., action_end - 1]. That is positions
            # [action_start - 1, ..., action_end - 2]. K_real = action span length.
            K_real = turn.action_end - turn.action_start
            for k in range(K_max):
                if k < K_real:
                    pos = turn.action_start - 1 + k
                else:
                    pos = turn.action_start - 1  # any valid; masked out at reduction
                extra_positions[row_unmasked, k] = pos
                extra_positions[row_masked,   k] = pos
                if k < K_real:
                    keep_mask[i, k] = True

        # responses field: verl's _forward_micro_batch reads
        # micro_batch["responses"].size(-1) to compute response_length
        # and gathers log_probs against it. We do not consume those
        # log_probs; making responses length-1 keeps the extra gather
        # cost trivial.
        responses = input_ids[:, -1:].clone()

        probe = DataProto.from_dict(
            tensors={
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "position_ids": position_ids,
                "responses": responses,
                "extra_logit_positions": extra_positions,
            },
            meta_info={},
        )
        return probe, keep_mask

    def _apply_mask_inplace(
        self,
        row: torch.Tensor,
        reasoning_start: int,
        reasoning_end: int,
        mask_mode: str,
    ) -> None:
        """Mutate `row` in-place over [reasoning_start, reasoning_end)."""
        span = reasoning_end - reasoning_start
        if mask_mode == "pad":
            row[reasoning_start:reasoning_end] = self._pad_id
            return
        if mask_mode == "random":
            rand_ids = torch.randint(
                low=0, high=self._vocab_size, size=(span,),
                generator=self._rng, dtype=row.dtype,
            )
            row[reasoning_start:reasoning_end] = rand_ids
            return
        raise ValueError(f"unhandled mask_mode={mask_mode!r}")

    # --- eligibility ----------------------------------------------------

    def _collect_eligible_turns(self, batch: DataProto) -> List["_TurnSpec"]:
        """Walk the batch, run the capture's matcher per row, and yield
        ``_TurnSpec`` for every turn that the offline probe's eligibility
        rules accept. Mirrors iter_dkl_eligible_turns in dkl_offline.py.
        """
        ntb = batch.non_tensor_batch
        if "history" not in ntb:
            raise RuntimeError(
                "DklProbe needs non_tensor_batch['history']; ensure the "
                "ctx_manager.py:1380 mode-gate patch is applied (it is "
                "required by trajectory capture as well)."
            )
        histories = ntb["history"]
        input_ids = batch.batch["input_ids"]
        B = input_ids.size(0)

        # Reuse the capture's matcher so ranges match the JSONL on disk
        # exactly. This is private API but the coupling is intentional
        # and documented in plan §Phase 3.
        demarcate = self.trajectory_capture._demarcate_turns

        out: List[_TurnSpec] = []
        for row_idx in range(B):
            ids_list = input_ids[row_idx].detach().cpu().tolist()
            hist = list(histories[row_idx]) if histories[row_idx] is not None else []
            try:
                row_turns = demarcate(ids_list, hist)
            except Exception as exc:  # noqa: BLE001
                # A demarcation error on one row shouldn't kill the probe.
                print(f"[DklProbe] demarcate failed for row {row_idx}: {exc}")
                continue
            for t in row_turns:
                if not t.get("parse_ok"):
                    continue
                if t.get("final_state_only"):
                    continue
                rr = t.get("reasoning_range")
                ar = t.get("action_range")
                if rr is None or ar is None:
                    continue
                if rr[1] <= rr[0] or ar[1] <= ar[0]:
                    continue
                if ar[0] < 1:
                    continue
                if rr[1] > ar[0]:
                    continue
                out.append(_TurnSpec(
                    row_index=row_idx,
                    turn_idx=t["turn_idx"],
                    reasoning_start=int(rr[0]),
                    reasoning_end=int(rr[1]),
                    action_start=int(ar[0]),
                    action_end=int(ar[1]),
                ))
        return out

    # --- reduction ------------------------------------------------------

    def _reduce(self, dkl_vals: List[float], mask_mode: str) -> Dict[str, float]:
        if not dkl_vals:
            return {f"dkl/{mask_mode}/n_turns_scored": 0.0}
        t = torch.tensor(dkl_vals, dtype=torch.float32)
        mean = float(t.mean())
        std = float(t.std(unbiased=False))
        p50 = float(t.median())
        # p95 via quantile; for very small N, quantile interpolates.
        p95 = float(torch.quantile(t, 0.95))
        ema = self._update_ema(mean, mask_mode)
        return {
            f"dkl/{mask_mode}/mean": mean,
            f"dkl/{mask_mode}/std": std,
            f"dkl/{mask_mode}/p50": p50,
            f"dkl/{mask_mode}/p95": p95,
            f"dkl/{mask_mode}/n_turns_scored": float(len(dkl_vals)),
            f"dkl/{mask_mode}/mean_ema": ema,
        }

    def _update_ema(self, current: float, key: str) -> float:
        prev = self._ema_mean.get(key)
        if prev is None:
            self._ema_mean[key] = current
        else:
            self._ema_mean[key] = self.cfg.ema_decay * prev + (1 - self.cfg.ema_decay) * current
        return self._ema_mean[key]

    # --- tokenizer helpers ----------------------------------------------

    @staticmethod
    def _resolve_pad_id(tokenizer) -> Tuple[int, str]:
        """Mirror dkl_offline.resolve_pad_id (dkl_metric.md §2)."""
        if getattr(tokenizer, "pad_token_id", None) is not None:
            return int(tokenizer.pad_token_id), "pad"
        if getattr(tokenizer, "eos_token_id", None) is not None:
            return int(tokenizer.eos_token_id), "eos"
        raise ValueError("tokenizer has neither pad_token_id nor eos_token_id")

    @staticmethod
    def _resolve_vocab_size(tokenizer) -> int:
        # tokenizer.vocab_size is the canonical, but some tokenizers
        # under-report (e.g. when added tokens exist). len(tokenizer) is
        # safer for randint range. We use the larger.
        vs = int(getattr(tokenizer, "vocab_size", 0))
        try:
            tl = int(len(tokenizer))
        except TypeError:
            tl = 0
        return max(vs, tl)


# --- internal types -------------------------------------------------------


@dataclass
class _TurnSpec:
    row_index: int          # which row in the trainer batch this turn belongs to
    turn_idx: int           # which turn within that trajectory
    reasoning_start: int    # half-open absolute (B, T) indices
    reasoning_end: int
    action_start: int
    action_end: int
