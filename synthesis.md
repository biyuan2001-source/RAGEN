---
paper_id: "ragen-multi-turn-agent-rl"
title: "RAGEN: Understanding Self-Evolution in LLM Agents via Multi-Turn Reinforcement Learning"
short_name: "RAGEN / StarPO"
one_line_summary: "Multi-turn agent RL: StarPO trajectory-level optimization, Echo Trap collapse mode, StarPO-S uncertainty filtering stabilization"
authors: "Zihan Wang*, Kangrui Wang*, Qineng Wang*, Pingyue Zhang*, Linjie Li*, et al. (Northwestern, UW, Stanford, Microsoft, NYU, UBC, SMU)"
venue: ""
year: 2025
published_date: "2025-04"
synthesized: "May 2025 (arXiv 2504.20073v2)"
keywords: [agents, multi-agent, multi-turn-rl, overthinking-efficiency, reasoning, rl, self-improvement, token-selection, tool-use, training]
related_papers: []
workflow_version: "1.0.0"
quality_metrics:
  extraction_completeness: 0.9
  section_coverage: 0.9
  figure_coverage: 0.8
  overall_confidence: 0.85
  flags: []
  human_review_required: false
---

# RAGEN: Understanding Self-Evolution in LLM Agents via Multi-Turn Reinforcement Learning

**Paper ID**: `ragen-multi-turn-agent-rl`
**Authors**: Zihan Wang*, Kangrui Wang*, Qineng Wang*, Pingyue Zhang*, Linjie Li*, et al. (Northwestern, UW, Stanford, Microsoft, NYU, UBC, SMU)
**Date**: May 2025 (arXiv 2504.20073v2)
**Links**: [Website](https://ragen-ai.github.io/) · [Code](https://github.com/RAGEN-AI/RAGEN)

---

## Main Ideas

### Primary Contribution
RAGEN introduces **StarPO (State-Thinking-Actions-Reward Policy Optimization)**, a general framework for trajectory-level RL training of LLM agents in multi-turn, stochastic environments. Unlike prior single-turn RL approaches (GRPO, PPO applied to math/code), StarPO treats *entire interaction trajectories*—observations, reasoning traces, actions, and environment feedback—as coherent optimization units.

### Key Findings (6 Findings)

1. **Single-turn RL doesn't transfer directly to multi-turn agent RL** — Vanilla PPO and GRPO achieve early gains but eventually collapse in agent settings. A critic (PPO) delays but doesn't prevent collapse.

2. **"Echo Trap" failure mode** — Agent RL training exhibits a recurring collapse pattern where models overfit to locally-rewarded reasoning templates, producing repetitive, deterministic outputs. Early-stage trajectories show diverse symbolic reasoning; late-stage trajectories become fixed templates. This is analogous to model autophagy / model collapse on self-generated data.

3. **Collapse is predictable via monitoring signals** — Reward standard deviation drops *before* performance degrades (early warning). Gradient norm spikes mark *irreversible* collapse. Entropy should follow stable decay during healthy learning.

4. **StarPO-S: Uncertainty-based filtering stabilizes training** — Filtering out low-variance (trivial/too-hard) prompts and retaining only the top p% highest-uncertainty instances delays or eliminates collapse. Active Learning principle: train on instances where the agent is most uncertain. Default: keep top 25%.

5. **Rollout design matters: diversity, granularity, frequency** — (a) More diverse initial states with ~4 responses per prompt yields best generalization; (b) 5–6 actions per turn balances planning room vs. noise; (c) Frequent re-rollouts (Online-1) outperform stale rollouts (Online-10) by keeping training data aligned with current policy.

6. **Reasoning fails to emerge without fine-grained reward design** — In single-turn tasks (Bandit), reasoning traces improve generalization. In multi-turn tasks (Sokoban, FrozenLake), reasoning traces *shrink over training* and eventually collapse to shortcuts. Sparse, delayed trajectory-level rewards can't distinguish coherent reasoning from trial-and-error success. Models can produce hallucinated reasoning yet still receive high rewards.

### Novel Aspects
- **Trajectory-level optimization** for multi-turn agent RL (vs. single-turn response optimization)
- **Echo Trap** phenomenon: a named, characterized failure mode specific to agent RL
- **StarPO-S** stabilization toolkit: uncertainty filtering + KL removal + asymmetric clipping
- Systematic ablation across symbolic and realistic environments (Bandit, Sokoban, FrozenLake, WebShop)

---

## Significance

### Impact
- Provides the first systematic study of *why* multi-turn agent RL training is unstable and *how* to stabilize it
- Identifies actionable training diagnostics (reward std, gradient norm, entropy) that practitioners can monitor
- Demonstrates that popular single-turn RL techniques (GRPO, PPO) require non-trivial adaptation for agent settings

### Applications
- Training LLM agents for interactive environments (web browsing, robotics, tutoring)
- Designing reward signals for multi-turn agent tasks
- Building RL training infrastructure for agent self-evolution

### Relevance to Current Research
- Directly extends DeepSeek-R1 style GRPO training from single-turn math/code to multi-turn agent settings
- Connects to the overthinking/underthinking line of work: reasoning quality degrades when rewards don't incentivize it
- The Echo Trap phenomenon relates to model collapse literature (Shumailov et al., 2024) and to the cognitive behaviors work (STaRs Habits): reasoning behaviors must be actively maintained

---

## Methodology

### Approach: StarPO Framework

**MDP Formulation**: Agent operates in MDP M = {S, A, P}. At each step t, the agent generates action a_t conditioned on state s_t and history τ_{<t}. Environment returns reward r_t and next state s_{t+1}. A full trajectory τ = {s_0, a_0, r_0, ..., s_K} forms the learning material.

**Trajectory-Level Objective**:
- *Previous methods*: J_step(θ) = E[R(x, y)] — optimize single-turn output y given input x
- *StarPO*: J_StarPO(θ) = E[R(τ)] — optimize total reward over full trajectory τ

**Reasoning-Guided Actions**: Each action includes thinking trace: a^T_t = `<think>...</think><answer>a_t</answer>`

**Optimization Strategies** (modular):
- **PPO**: Critic-based, token-level advantages via GAE. Better for tasks where state value is estimable (Bandit, Sokoban).
- **GRPO**: Critic-free, trajectory-level normalized advantages. Better for stochastic environments (FrozenLake) and tasks with strong priors (WebShop).

### StarPO-S Stabilization (3 techniques)

1. **Uncertainty-based trajectory filtering** — Define trajectory-level outcome uncertainty U(π_θ, M, s_0) = Std[R(τ)]. Sort prompts by reward std across rollouts; retain only top p% highest-uncertainty. Default p=25%.

2. **KL Term Removal** — Remove KL divergence penalty from the objective (borrowed from DAPO).

3. **Clip-Higher (Asymmetric Clipping)** — Use asymmetric clip bounds to allow more aggressive positive updates while constraining negative ones (borrowed from DAPO).

### Environments
| Environment | Turns | Stochastic | Complexity |
|---|---|---|---|
| Bandit | Single | Yes | Symbolic risk-reward reasoning |
| Sokoban | Multi | No | Irreversible symbolic planning |
| Frozen Lake | Multi | Yes | Planning + probabilistic transitions |
| WebShop | Multi | — | Natural language + web interaction |

### Training Setup
- Models: Qwen-2.5 Instruct 0.5B (symbolic tasks), 3B (WebShop)
- P=8 prompts, N=16 rollouts per prompt, up to 5 turns and 10 actions
- GRPO or PPO with GAE (γ=1.0, λ=1.0), Adam, entropy bonus β=0.001
- Format penalty −0.1 for missing `<think>`–`<answer>` structure
- 100–200 rollout-update iterations on H100 GPUs

### Evaluation
- 256 fixed prompts per environment, temperature T=0.5
- Metrics: success rate, rollout entropy, in-group reward variability, response length, gradient norm

---

## Key Results

### Baseline StarPO Performance (Figure 3)
- Bandit and Sokoban: early improvement → eventual collapse for both PPO and GRPO
- PPO stronger in Bandit/Sokoban (critic provides smoother reward signals)
- GRPO stronger in FrozenLake (hard to estimate state values) and WebShop (strong language prior)
- WebShop: both methods succeed, high initial rewards reduce critic need

### Echo Trap Dynamics (Figure 4)
- Reward std drops *before* performance degrades → early warning signal
- Gradient norm spikes mark irreversible collapse point
- Entropy shows erratic changes during collapse (especially GRPO on Bandit/Sokoban)

### StarPO-S vs. StarPO (Figure 6)
- StarPO-S consistently delays collapse and achieves higher final success rates across all 4 tasks
- Uncertainty filtering at 25% retention eliminates collapse on FrozenLake-PPO and significantly extends stable training on Sokoban

### Rollout Design Ablations
- **Task diversity** (Table 1): 4 responses per prompt (more diverse initial states) → best generalization (25.39% on SokobanNewVocab vs. 20.22% with 32 responses)
- **Action budget** (Table 2): 5–6 actions/turn optimal (33.59% on Sokoban with 6 actions vs. 12.11% with 1)
- **Rollout frequency** (Figure 7): Online-1 (fresh rollouts every iteration) → fastest convergence and best generalization

### Reasoning Analysis
- **Bandit** (single-turn): Reasoning traces significantly help generalization — 100% vs. 81.25% without thinking (Table 3)
- **Sokoban** (multi-turn): Reasoning has mixed/marginal effects — 21.48% vs. 20.73% without thinking
- **Reasoning length declines** over training (Table 4): Bandit think tokens drop from 66→17.6 over 200 steps
- Hallucinated reasoning: models produce incoherent thoughts but receive high rewards due to sparse trajectory-level signals

---

## Limitations

### Acknowledged by Authors
- Focus on relatively small-scale models (0.5B–3B) and tasks
- Omission of established RL practices like replay buffers
- No multimodal tasks
- Symbolic environments are deliberately minimalistic

### Additional Observations
- **Reasoning collapse remains unsolved** — StarPO-S stabilizes *training* but doesn't prevent reasoning degradation in multi-turn settings. The paper acknowledges but doesn't fully resolve the mismatch between trajectory-level rewards and intermediate reasoning quality.
- **No reward shaping for reasoning** — The paper identifies the need for fine-grained, reasoning-aware rewards but only applies a simple format penalty (−0.1). Designing effective intermediate reward signals is left as future work.
- **Limited scale** — All experiments use ≤3B models. Whether findings transfer to 7B+ or frontier models is unclear (though some 72B results appear in appendix).
- **Environment simplicity** — Bandit, Sokoban, FrozenLake have very small action spaces; findings may not generalize to environments with large, continuous, or compositional action spaces.

---

## Future Directions

1. **Fine-grained reasoning rewards** — Decouple action correctness from reasoning quality; reward partial correctness and coherent intermediate steps
2. **Replay buffers and off-policy methods** — Standard RL practices that may help with sample efficiency and stability
3. **Scale to larger models and realistic environments** — Web browsing, robotics, tutoring with 7B+ models
4. **Multimodal agent training** — Extend StarPO to vision-language agents
5. **Dynamic uncertainty thresholds** — Adapt the filtering percentage p over training rather than using a fixed 25%

---

## Connections

### Related Work / Builds On
- **DeepSeek-R1 / GRPO** (Shao et al., 2024a; DeepSeek-AI, 2025): StarPO extends GRPO from single-turn to trajectory-level optimization
- **DAPO** (Yu et al., 2025): KL removal and asymmetric clipping techniques adapted for multi-turn setting
- **PPO** (Schulman et al., 2017): Token-level PPO with GAE used as one of the optimization backends
- **Active Learning** (Settles, 2009): Uncertainty-based filtering principle
- **Model collapse** (Shumailov et al., 2024): Echo Trap is the agent-RL manifestation of training on self-generated data

### Enables
- Foundation for more complex agent RL training (web, robotics, multi-agent)
- Training diagnostics toolkit (reward std, gradient norm monitoring) for RL practitioners
- Research platform (RAGEN system) for studying agent self-evolution
- Insight that **reward design is the bottleneck** for reasoning emergence in multi-turn agent RL

### Cross-References to Other Processed Papers
- **DECS (overthinking)**: Both address RL training efficiency — DECS targets overthinking via token-level reward decoupling; RAGEN targets training *instability* via trajectory filtering. Both find that not all tokens/trajectories deserve equal training signal.
- **Underthinking**: RAGEN's Echo Trap (repetitive reasoning collapse) is conceptually related to underthinking's premature thought switching — both represent failure modes where the model doesn't reason deeply enough.
- **Forking Tokens**: The uncertainty-based filtering in StarPO-S resonates with entropy-based gradient masking — both papers argue that training signal should be concentrated on informative/uncertain instances rather than spread uniformly.
- **STaRs Habits**: RAGEN's Finding 6 (reasoning fails to emerge without fine-grained rewards) complements STaRs' finding that cognitive behaviors must be *primed* as preconditions for RL self-improvement. Both suggest that RL alone cannot reliably induce reasoning from scratch.
