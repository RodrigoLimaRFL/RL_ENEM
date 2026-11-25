# Algorithmic, LoRA and Reward-Design Knobs for GRPO-style RLVR on a Strong Reasoning Model (Qwen3-14B thinking)

Context being diagnosed: TRL 1.18.1 GRPO, Qwen3-14B thinking, LoRA r=16/alpha=32 all-linear, lr 1e-5 constant, G=8, 64 completions/step (= 8 prompts/step), num_iterations=1 (clip ratio always 0), beta=0, loss_type "grpo", scale_rewards "group", T=0.6, max completion 3072, binary MC correctness reward plus near-constant auxiliaries. 398 steps, entropy flat ~0.26, grad norm ~0.008, train reward flat 0.875, eval unchanged. Base eval: avg@8 0.83, pass@8 0.93, maj@8 0.84.

Research date: 2025-11-25 session (sources mostly 2025, some 2026). Some pages were only readable at abstract level; noted where relevant.

## 1. LoRA for RL: learning rate and rank (is lr 1e-5 too low?)

### Takeaway
The best LoRA-RL evidence ("LoRA Without Regret", Thinking Machines, Sep 29 2025) says RL works with LoRA even at rank 1, and the optimal LoRA LR is about 10x the full-FT LR. Full-FT RLVR recipes use about 1e-6, so 1e-5 for LoRA sits in the recommended range, not clearly too low. Rank 16 is more than enough. LR is probably not the main cause of the flat run. A modest sweep upward (2e-5 to 5e-5) is still cheap and defensible, because LoRA's near-optimal LR band is wide.

### Cited Findings
- The optimal LoRA LR is about 10x the full-FT LR for both SFT and RL. The fitted multiplier across 14 Llama/Qwen models was 9.8, from SFT sweeps. Short runs (under about 100 steps) anecdotally favor about 15x. Published Sep 29 2025 — [Thinking Machines, LoRA Without Regret](https://thinkingmachines.ai/blog/lora/)
- In RL, LoRA matched full FT "even with ranks as low as 1". Ranks tested ranged from 1 to 512. LoRA had a wider range of near-optimal LRs than full FT in RL. — [Thinking Machines](https://thinkingmachines.ai/blog/lora/)
- The info-theoretic argument: policy-gradient RL absorbs about O(1) bits per episode, versus O(tokens) for SFT. Example: MATH with about 10k problems × 32 samples is about 320k bits, against about 3M parameters in rank-1 LoRA on Llama-3.1-8B. The authors call this an upper bound. — [Thinking Machines](https://thinkingmachines.ai/blog/lora/)
- Layer placement: attention-only LoRA underperforms MLP-only LoRA in RL on MATH, and attention plus MLP adds nothing over MLP alone. Recommendation: apply LoRA to all layers, especially MLP. — [Thinking Machines](https://thinkingmachines.ai/blog/lora/)
- Their setup: alpha=32 with alpha/r scaling, B initialized to zero, the same LR for A and B, and a constant LR with no warmup. RL used policy gradient with importance-sampling correction and GRPO-style group mean-centering. Models were Llama-3.1-8B (MATH, GSM8K) and Qwen3-8B-base (DeepMath-103K, 8192-token cap). — [Thinking Machines](https://thinkingmachines.ai/blog/lora/)
- LR formula fitted from SFT: LR = M_LoRA · (2000/hidden_size)^(model_pow + LoRA_pow), with M_LoRA = 9.8 and LoRA_pow = 0. It is not validated for RL. — [Thinking Machines](https://thinkingmachines.ai/blog/lora/)
- Tina (LoRA + GRPO on DeepSeek-R1-Distill-Qwen-1.5B, ICLR 2026) used rank 32, alpha 128, dropout 0.05, LR 1e-6 by default. — [Tina arXiv 2504.15777](https://arxiv.org/html/2504.15777v1); [ICLR 2026 poster](https://iclr.cc/virtual/2026/poster/10009721)
- Tina rank ablation: rank 16 scored best (48.92% average), then rank 32 (48.47%). Ranks 4 and 64 were slightly worse. The LR sweep {5e-7, 1e-6, 5e-6} peaked at 1e-6 (48.47%) with modest differences. — [Tina](https://arxiv.org/html/2504.15777v1)
- Tina's gains came from a weak starting point: base 41.18% average across 6 benchmarks, Tina 48.16–50.60%. AIME24 went from 23.33% to 43.33%. The best checkpoints arrived early (19–57% of one epoch), just before a format-reward/length "phase transition". Setup: G=4, max completion 3,584. — [Tina](https://arxiv.org/html/2504.15777v1)
- Typical full-FT RLVR LRs: DAPO uses a constant 1e-6 with 20-step warmup [DAPO](https://arxiv.org/html/2503.14476v2). Skywork-OR1's baseline is 1e-6 [Skywork-OR1](https://arxiv.org/html/2505.22312). "Tricks or Traps" also uses 1e-6 [arXiv 2508.08221](https://arxiv.org/html/2508.08221).

### Inferences
- Full-FT 1e-6 × about 10 gives a LoRA LR of about 1e-5, so the run's LR matches the Thinking Machines rule. Their wide near-optimal band means trying 2e-5 to 5e-5 costs little. Beyond that, instability risk grows, and a 14B model has a larger hidden size (5120) than the 8B models tested.
- The observed grad norm (~0.008) and flat entropy fit a missing signal (few non-zero-advantage groups; see §2 and §5) better than an LR problem. Raising the LR only scales the small, noisy gradient that comes from the few informative groups.
- Rank 16 all-linear is fine. Rank is not a lever here, according to both TM and Tina.

### Gaps
- No source sweeps LoRA LR for RL specifically on a 14B thinking model. The TM formula's `model_pow` exponent was not exposed in the fetched text, so the exact recommended LR for hidden_size 5120 could not be computed.

## 2. Loss variants (GRPO, DAPO, Dr. GRPO, GSPO, CISPO, ...) and TRL 1.x options

### Takeaway
TRL 1.x defaults to `loss_type="dapo"` (token-level). It also offers `grpo`, `dr_grpo`, `sapo`, `cispo`, and `vespo`, plus `importance_sampling_level="sequence"` for GSPO-style ratios, `epsilon_high` for clip-higher, and `scale_rewards` in {"group", "batch", False}. With num_iterations=1 and fully on-policy updates, all PPO-style clip variants (clip-higher, CISPO, GSPO, SAPO) reduce to plain policy gradient, so changing loss_type alone barely matters in the current setup. What changes the gradient is advantage normalization and which samples carry signal. For aligned/thinking models, the evidence favors sequence-level loss and clip-higher. Removing std normalization helps when rewards are concentrated on easy data.

### Cited Findings
- TRL `loss_type` options: `"grpo"` (per-sample average, which has a length bias), `"dapo"` (token-level normalization over all tokens, the default), `"dr_grpo"` (divide by the constant L·G), `"sapo"` (soft sigmoid gate in place of hard clipping; `sapo_temperature_pos=1.0`, `sapo_temperature_neg=1.05`), `"cispo"` (clipped IS weights; `epsilon_high` defaults to 5.0), and `"vespo"` (sequence-level Gamma weighting). — [TRL GRPOTrainer docs](https://huggingface.co/docs/trl/main/en/grpo_trainer)
- Other TRL knobs:
  - `num_iterations` (default 1; "with μ=1 the clipped objective reduces to the unclipped one").
  - `epsilon=0.2`, `epsilon_high` (DAPO recommends 0.28), and `delta` for two-sided clipping.
  - `importance_sampling_level` ("token" default, or "sequence").
  - `mask_truncated_completions` (default False) and `top_entropy_quantile` (default 1.0).
  - `beta=0.0` by default.
  - `entropy_coef` (0.0) and `entropy_target` (0.2).
  - `vllm_importance_sampling_correction=True` (mode `"sequence_mask"`, clip_max 3.0).
  - `multi_objective_aggregation` (default `"sum_then_normalize"`).
  - `scale_rewards`: `"group"` (default), `"batch"` (group mean, batch std), or False.
  — [TRL docs](https://huggingface.co/docs/trl/main/en/grpo_trainer) (the docs page was truncated, so not every option for `multi_objective_aggregation` was visible)
- DAPO (Mar 17 2025, v2 May 20 2025), Qwen2.5-32B base, AIME24 avg@32 ablation:
  - Naive GRPO: 30
  - + overlong filtering: 36
  - + clip-higher (ε_low 0.2, ε_high 0.28): 38
  - + soft overlong punishment (L_max 16,384, L_cache 4,096): 41
  - + token-level loss: 42
  - + dynamic sampling (drop groups that are all 0 or all 1): 50
  Dynamic sampling was the single largest gain (+8). Hyperparameters: LR 1e-6, 512 prompts × 16 responses, mini-batch 512, so 16 gradient updates per rollout. — [DAPO](https://arxiv.org/html/2503.14476v2)
- Dr. GRPO (Mar 26 2025, rev. Oct 6 2025): GRPO's normalization creates an optimization bias that inflates response length, especially for incorrect outputs. Dr. GRPO improves token efficiency at equal accuracy, and its minimalist recipe reaches 43.3% AIME24 with a 7B base. — [Understanding R1-Zero-like Training, arXiv 2503.20783](https://arxiv.org/abs/2503.20783)
- In Tina's LoRA setting, GRPO and Dr. GRPO peaked about equally (49.45% vs 49.53%). Dr. GRPO reached its best checkpoint much earlier (17% vs 57% of an epoch). — [Tina](https://arxiv.org/html/2504.15777v1)
- "Tricks or Traps" (v3 Oct 27 2025) used Qwen3-4B/8B, base and aligned, with LR 1e-6, G=8, and an 8k max length:
  - Group-mean plus batch-std normalization is the most robust option.
  - Removing std helps on Easy data, where concentrated rewards and small std inflate advantages.
  - On aligned models, clip-higher slows entropy collapse and gives consistent gains. The best ε_high was 0.32 for 4B and 0.28 for 8B. On base models the effect is minor.
  - On aligned models, sequence-level loss beats token-level in most settings. Token-level is better on base models.
  - Overlong filtering helps at 8k but helps far less at 20k.
  - Aligned models gained only about 2% accuracy from RL.
  — [arXiv 2508.08221](https://arxiv.org/html/2508.08221)
- GSPO (Qwen team, Jul 2025) defines the importance ratio and clipping at the sequence level, aimed at stability, notably for MoE. In TRL it maps to `importance_sampling_level="sequence"`. — [GSPO arXiv 2507.18071](https://arxiv.org/abs/2507.18071) (abstract-level knowledge, not re-fetched this session); TRL mapping per [TRL docs](https://huggingface.co/docs/trl/main/en/grpo_trainer)
- CISPO (MiniMax-M1, Jun 2025) clips importance-sampling weights instead of token updates, so low-probability "fork" tokens keep their gradients. — [MiniMax-M1 arXiv 2506.13585](https://arxiv.org/abs/2506.13585) (not re-fetched); TRL implementation per [TRL docs](https://huggingface.co/docs/trl/main/en/grpo_trainer)

### Inferences
- Clip ratio was always 0 in the run because num_iterations=1 with on-policy data makes the ratio equal 1 (up to vLLM mismatch). So clip-higher, CISPO, GSPO, and SAPO have no effect unless num_iterations > 1 or generation runs off-policy/asynchronously.
- With aligned models, the evidence prefers sequence-level aggregation over token-level. The "grpo" loss_type already used is sequence-level, so switching to "dapo" is not clearly better for Qwen3-thinking. "dr_grpo" mainly removes length bias and may improve token efficiency.
- `scale_rewards="batch"` or False is the better choice on saturated (Easy-like) data. Group-std scaling turns a 7/8-correct group into large advantages on the single wrong sample. That noise can dominate when only a few groups are informative.
- The DAPO ablation shows that discarding or replacing zero-advantage groups (dynamic sampling) is the biggest lever. TRL has no native DAPO-style resampling loop. The practical options are offline filtering of prompts the model always solves (see §5), or Polaris-style in-batch substitution through a custom sampler.

### Gaps
- No head-to-head comparison of the TRL loss types (dapo, cispo, sapo, vespo, gspo) on a strong thinking model in a sparse-signal regime was found.
- SAPO and VESPO primary papers were not checked.

## 3. Multiple PPO epochs / num_iterations and off-policy correction

### Takeaway
Reusing rollouts (num_iterations > 1, or more mini-batches per rollout) extracts more gradient per expensive generation and activates clipping. DAPO uses 16 updates per rollout. Skywork-OR1 shows that more SGD steps per rollout speed entropy collapse and hurt test performance, even with large rollout batches. For a run whose entropy is not collapsing and whose gradient is tiny, num_iterations=2 to 4 combined with clip-higher is a reasonable experiment. Monitor entropy closely.

### Cited Findings
- DAPO: 512 prompts × 16 responses with mini-batch 512, giving 16 gradient updates per rollout step. — [DAPO](https://arxiv.org/html/2503.14476v2)
- Skywork-OR1 ablations define N_SGD = (D_R/D_T) × N_reuse.
  - Settings tested: baseline (64, 64, 1); N_SGD=2 as (64, 32, 1) and (64, 64, 2); N_SGD=4 as (64, 16, 1) and (64, 64, 4).
  - Higher N_SGD collapsed entropy faster and gave worse test performance.
  - Even with D_R=256 and N_SGD=4, entropy still collapsed faster than on-policy.
  — [Skywork-OR1 arXiv 2505.22312](https://arxiv.org/html/2505.22312)
- TRL: `num_iterations` (μ) defaults to 1. vLLM train/inference mismatch is corrected by `vllm_importance_sampling_correction=True` with the default `sequence_mask` mode and clip_max 3.0. — [TRL docs](https://huggingface.co/docs/trl/main/en/grpo_trainer)

### Inferences
- The run's entropy was flat (no collapse), so the Skywork risk applies less. With 8 prompts per step and maybe 2–3 informative groups (§5), more updates per batch, or larger batches (more prompts per step), would raise the signal.
- A larger generation batch (more prompts per step via `generation_batch_size` or `steps_per_generation`) is probably safer than reuse alone. Skywork reports the main entropy effect comes from off-policy-ness, not batch size.

### Gaps
- No source quantifies num_iterations > 1 specifically with LoRA.

## 4. Exploration and entropy: temperature, entropy bonus, clip-higher, pass@k

### Takeaway
T=0.6 (Qwen's inference recommendation) is low for RL rollouts. Skywork-OR1 reports that 0.6 produces very low entropy and stagnation, while 1.0 trains better. Polaris used 1.4 to 1.5 on Qwen3-4B, chosen per model from the "controlled exploration zone" just before accuracy degrades. Entropy bonuses are fragile: Polaris removed its entropy loss, while Skywork uses an adaptive bonus with a target of 0.2.

### Cited Findings
- Skywork-OR1 Ablation 4 (batch 64, G=16, 16K context, target entropy 0.2, no KL): at τ=0.6, entropy starts very low or reaches near zero within about 100 steps, and learning stagnates. At τ=1.0, entropy sits in a healthier range and early learning is stronger. The final recipe uses 1.0. — [Skywork-OR1](https://arxiv.org/html/2505.22312)
- Skywork-OR1 adaptive entropy control: target entropy 0.2, Δ=0.005, starting coefficient 0. The entropy loss is active only when entropy falls to or below the target. Among fixed coefficients, 5e-3 prevented collapse better than 1e-3. Results: 32B average across AIME24/25/LCB went from 57.8% to 72.8%. — [Skywork-OR1](https://arxiv.org/html/2505.22312); [abstract](https://arxiv.org/abs/2505.22312)
- Polaris (HKU, 2025) chose the initial temperature where diversity is highest just before performance falls: 1.4 for Qwen3-4B and 0.7 for R1-Distill-7B. Per-stage temperatures were 1.4/1.45/1.5 for 4B and 0.7/1.0/1.1 for 7B. The team says 0.6 and 1.0 were too low for Qwen3-4B to explore. They removed the entropy loss because it can make entropy explode, and noted that clip-high helps stabilize entropy. — [Polaris blog](https://hkunlp.github.io/blog/2025/Polaris); [search summary of Polaris repo/model card](https://huggingface.co/POLARIS-Project/Polaris-4B-Preview)
- Qwen3-14B's recommended inference settings for thinking mode: T=0.6, top-p 0.95, top-k 20, no greedy decoding, and an output budget of 32,768 tokens (38,912 for competition math/code). — [Qwen3-14B model card](https://huggingface.co/Qwen/Qwen3-14B)
- In DAPO, clip-higher (ε_high 0.28) counters entropy collapse by letting low-probability exploration tokens grow (+2 AIME24 in the ablation). — [DAPO](https://arxiv.org/html/2503.14476v2). On aligned Qwen3, it gives consistent gains (best 0.28–0.32). — [Tricks or Traps](https://arxiv.org/html/2508.08221)
- TRL offers `entropy_coef` / `entropy_target` (the docs note typical per-token entropies are 2–10 nats) and `top_entropy_quantile` to train only on high-entropy tokens. — [TRL docs](https://huggingface.co/docs/trl/main/en/grpo_trainer)

### Inferences
- Raising the rollout temperature to about 0.9–1.2 is probably the cheapest way to widen within-group variance. Sweep it first: generate 8 samples per prompt at several temperatures and pick the highest T before avg@8 drops sharply (the Polaris method). Higher T also lowers per-sample accuracy, which turns more 8/8 groups into mixed groups.
- Max completion 3072 is far below Qwen3's recommended 32k thinking budget. Truncated thinking traces likely produce wrong or unparsed answers that are length artifacts, not reasoning errors. Polaris reports that starting Qwen3-4B RL at 24K context (below its natural length) caused irreversible drops. If the budget cannot grow, consider `mask_truncated_completions=True` or the non-thinking / limited-thinking mode.

### Gaps
- No direct source reports pass@k changes from temperature or clip-higher on a strong MC benchmark.

## 5. Reward design: zero advantage from constant rewards, dense/soft MC rewards, calibration, guessing

### Takeaway
Under group-relative advantages, any reward term that is constant within a group adds exactly zero advantage. The format, length, and language bonuses were constant, so they did nothing. With train reward 0.875 and G=8, most groups are probably all-correct and carry zero signal. Useful auxiliaries must vary within groups (for example a Brier/confidence term as in RLCR, a probability-of-correct-option term as in PACR, or graded length shaping). Data must also be filtered toward prompts with mixed outcomes (Polaris, Skywork, DAPO).

### Cited Findings
- Groups where all rollouts are correct or all are wrong have zero GRPO advantage and give no learning signal. — [Polaris](https://hkunlp.github.io/blog/2025/Polaris); [DAPO](https://arxiv.org/html/2503.14476v2)
- Polaris drops prompts the model solves 8/8 before training, and drops prompts with accuracy above 0.9 at each stage end. Their 7B reward quickly passed 0.7, so "too simple". It also uses Rollout Rescue (swaps in a stored correct answer for all-fail prompts) and Intra-Batch Informative Substitution (duplicates mixed groups to replace zero-advantage groups). Results: Qwen3-4B AIME24/25 went from 73.8/65.6 to 81.2/79.4. — [Polaris](https://hkunlp.github.io/blog/2025/Polaris)
- Skywork-OR1 removes prompts with base-model correctness of 0 or 1 before training, drops prompts solved at 1.0 at each stage start, and excludes zero-advantage groups from batches. — [Skywork-OR1](https://arxiv.org/html/2505.22312)
- RLCR (Jul 22 2025; v2 May 15 2026) uses the reward R = 1[y≡y*] − (q − 1[y≡y*])², where q is the model's verbalized confidence. Base model: Qwen2.5-7B.
  - HotpotQA in-domain accuracy/ECE: RLVR 63.0% / 0.37, RLCR 62.1% / 0.03.
  - Math: RLVR 72.9% / 0.26, RLCR 72.7% / 0.10.
  - OOD after HotpotQA training: RLVR 53.9% / 0.46, RLCR 56.2% / 0.21.
  - GPQA: RLCR 41.5% / 0.155 vs RLVR 39.5% / 0.605.
  - Confidence-weighted majority voting beats plain voting.
  - Caveat: on CommonsenseQA (MC), RLCR ECE was 0.302 vs RLVR 0.092 and base 0.004.
  — [RLCR arXiv 2507.16806](https://arxiv.org/html/2507.16806v1)
- PACR (Oct 2025) gives a dense reward from the probability the model assigns to the ground-truth answer at each reasoning step, rewarding rising confidence. It reports faster exploration. — [PACR arXiv 2510.22255](https://arxiv.org/html/2510.22255v1) (search-snippet level only)
- Multiple-choice RLVR (Mar 13 2026): models can game MCQs by guessing or eliminating options. Option-count mismatch between train and test degrades performance. Strong distractors reduce guessing and make even 2-option RLVR effective. Iterative Distractor Curation improves gains. — [arXiv 2603.12826](https://arxiv.org/abs/2603.12826)
- RLVR mainly pushes models toward correct reasoning and reduces spurious guesses, measured by the stricter CoT-Pass@K. — [arXiv 2506.14245](https://arxiv.org/pdf/2506.14245) (search snippet)
- TRL sums multiple rewards and normalizes the total by default (`multi_objective_aggregation="sum_then_normalize"`). Rewards are weighted via `reward_weights`. — [TRL docs](https://huggingface.co/docs/trl/main/en/grpo_trainer)

### Inferences
- The arithmetic: advantage A_i = (r_i − mean_g(r)) / std_g(r). A +0.1 bonus that every sample in a group earns shifts the mean by 0.1 and changes no A_i. Under `sum_then_normalize`, a nearly constant auxiliary at most adds tiny noise.
- An auxiliary only helps if it separates samples inside a group. Ideally it also ranks correct answers among themselves (all-correct groups are the common case here). Candidates:
  - (a) An RLCR-style Brier term on a verbalized confidence. This varies across correct answers and penalizes confident guessing.
  - (b) A token-probability reward on the chosen correct letter, computed from the policy's logprobs at the answer position.
  - (c) Graded, not thresholded, length penalties relative to the group's lengths.
  - (d) Penalizing wrong answers more than abstaining or low-confidence answers.
- Reward hacking risk with (a) and (b): the model can inflate stated confidence, or the reward can reward overconfidence. Use proper scoring rules (Brier or log), keep correctness dominant, and watch calibration.
- Rough signal estimate: if per-prompt accuracy were uniform at 0.875, P(8/8) = 0.875^8 ≈ 0.34. Real accuracy is heterogeneous (pass@8 0.93 vs avg@8 0.83 implies many prompts at or near 100%), so the all-correct fraction is likely much higher. With only 8 prompts per step, that may leave about 2–4 informative groups per step, which fits grad norm ~0.008. Filtering the dataset to prompts with base accuracy in (0, 1) at the training temperature, and raising prompts per step, should multiply the effective signal.
- Consider making MC harder: more or stronger distractors, or open-ended conversion for some items, per arXiv 2603.12826.

### Gaps
- No source evaluates a probability-of-correct-option reward on standardized-exam MCQs (ENEM-like), or in Portuguese.
- The full PACR results were not read.

## 6. Does RLVR expand capability or only sharpen? Implications of pass@8 0.93 vs avg@8 0.83 vs maj@8 0.84

### Takeaway
Yue et al. (NeurIPS 2025 oral) find that RLVR-trained models beat their base at small k, but base models reach higher pass@k at large k. RLVR mostly reweights toward solutions the base can already sample. Their reasoning is bounded by the base model, and six RLVR algorithms behave similarly. In this case the realistic ceiling for RL is moving avg@8 (0.83) toward pass@8 (0.93), roughly +10 points at most and likely much less. Majority vote near avg means the errors are concentrated on a subset of questions where the model is consistently wrong, which is the hardest regime for sharpening.

### Cited Findings
- RLVR models outperform base at small k, while base models score higher pass@k at large k. Coverage and perplexity analyses suggest the reasoning comes from, and is bounded by, the base model. Six popular RLVR algorithms perform similarly and remain far from optimal at using the base model's potential. Distillation can genuinely expand capability. First version Apr 18 2025, v5 Nov 24 2025; NeurIPS 2025 oral. — [Yue et al., arXiv 2504.13837](https://arxiv.org/abs/2504.13837)
- Counterpoint: RLVR improves the correctness of the reasoning itself and reduces spurious guesses under CoT-Pass@K. — [arXiv 2506.14245](https://arxiv.org/pdf/2506.14245) (search snippet)
- ProRL (NVIDIA, May 2025) argues that prolonged RL with KL control and reference resets can expand reasoning boundaries. — [ProRL arXiv 2505.24864](https://arxiv.org/abs/2505.24864) (not re-fetched this session)

### Inferences
- pass@8 − avg@8 = 0.10 is the sharpening headroom. maj@8 (0.84) ≈ avg@8 implies a bimodal per-question accuracy profile: most questions are near 100%, and a minority are near 0% or split.
- On near-0% questions RL gets almost no positive samples, and Polaris-style rollout rescue or hints would be needed. Questions with 1–7 of 8 correct are where RL can help. Those are the prompts to oversample.
- Gains beyond pass@8 likely require new knowledge: SFT or distillation from a stronger teacher, better context/figures for ENEM items, or retrieval. This follows Yue et al.'s distillation finding.

### Gaps
- No ENEM or MC-specific pass@k-vs-RL study was found.

## 7. Starting from an already-RL'd thinking model (Qwen3) vs base: diminishing returns?

### Takeaway
The evidence is mixed but informative. "Tricks or Traps" finds aligned Qwen3 models gain only about 2% from further RL. Polaris shows large gains on Qwen3-4B (AIME25 65.6 to 79.4), but only with hard, model-calibrated data, high temperature (1.4+), and very long contexts (40K–52K). Skywork-OR1 also improved strong distilled models substantially. So further RL on a thinking model can work. It needs data at the model's frontier and settings matched to its native generation length. The failed run had neither (saturated data, T=0.6, 3072-token cap).

### Cited Findings
- Aligned Qwen3 models start with higher accuracy and longer responses, and RL then adds only about 2% accuracy. Several tricks behave differently on aligned vs base models (sequence-level loss and clip-higher favor aligned models). — [Tricks or Traps, arXiv 2508.08221](https://arxiv.org/html/2508.08221)
- Polaris-4B (from Qwen3-4B): AIME24 went from 73.8 to 81.2 and AIME25 from 65.6 to 79.4 (avg@32), using 30K model-calibrated hard problems, T=1.4–1.5, and lengths starting at 40K (24K caused irreversible drops), with max train length 52K. — [Polaris](https://hkunlp.github.io/blog/2025/Polaris)
- Skywork-OR1 on strong R1-distilled models: 32B went from 57.8% to 72.8% average, 7B from 43.6% to 57.5%. — [Skywork-OR1](https://arxiv.org/abs/2505.22312)
- Some RL runs saturate quickly into a "post-saturation" phase of diminishing returns. Models that generalize show a long pre-saturation phase with steadily rising train reward. — [arXiv 2604.18574](https://arxiv.org/html/2604.18574) (search snippet)
- Qwen3's own pipeline already includes reasoning RL, thinking-mode fusion, and general RL stages. — [Qwen3 Technical Report, arXiv 2505.09388](https://arxiv.org/pdf/2505.09388) (search snippet)

### Inferences
- A flat train reward at 0.875 from step 0 is the "post-saturation from the start" signature. The model already solves the training distribution.
- Priority order for a retry, by evidence strength:
  1. Filter or reweight data to prompts with mixed outcomes (DAPO +8, Polaris, Skywork).
  2. Raise the rollout temperature (Skywork, Polaris).
  3. Raise the completion budget or mask truncation (Polaris, Qwen card).
  4. Use within-group-varying auxiliaries (RLCR) and `scale_rewards="batch"` (Tricks or Traps).
  5. Use clip-higher with num_iterations 2 to 4 and more prompts per step.
  6. Sweep the LoRA LR moderately upward (TM).
- Expect at most a few points of avg@8 gain on this data. Larger gains need harder or new data.

### Gaps
- No source directly measures RL gains on Qwen3-14B thinking specifically, or on non-English MC exams.
- The Qwen3 tech report's RL-stage ablation numbers were not read in full.
