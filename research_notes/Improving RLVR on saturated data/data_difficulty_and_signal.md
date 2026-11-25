# Data difficulty, selection and learning signal in GRPO/RLVR on saturated data

Context being addressed: Qwen3-14B (thinking), LoRA r=16, GRPO in TRL 1.18.1, G=8, 8 prompts/step, 1,593 ENEM/vestibular MCQs, base train accuracy ~0.875; 79% all-correct groups, 6.5% all-wrong, 14% mixed (~1.1 informative prompts/step), ~30% zero-gradient steps; no val/test change.

Research date: 2026-11-25. About 17 searches and fetches. Most quantitative claims come from paper abstracts, project pages or blogs. Full ablation tables were not always reachable, and the notes say where.

---

## 1. Offline difficulty filtering by base-model pass rate

### Takeaway
Every strong open RLVR recipe of 2025 drops problems the starting policy always solves, and usually those it never solves, before training. They estimate pass rate with about 8 rollouts at the training temperature. Polaris goes further: it removes everything above 4/8 for the hardest-pushed model and keeps a hard-skewed "mirrored-J" distribution. On our data, filtering 8/8 problems alone would remove about 79% of the set, leaving roughly 330 questions. Theory and the small-data evidence (section 6) say that is probably enough.

### Cited Findings
- **Polaris (HKU NLP + ByteDance Seed, 2025 blog).**
  - Method: difficulty is estimated with the model being trained, using 8 rollouts per problem. The DeepScaleR analysis used temperature 0.6.
  - Filtering: the first step removes every 8/8 problem. On DeepScaleR-40K that keeps 26K (about 65%). A more aggressive filter that also drops pass rates above 4/8 keeps 19K (about 48%).
  - Final data: the 7B set is 53K (26K DeepScaleR plus 27K AReaL-boba). The 4B model gets a further per-model filter down to 30K. The authors call per-model calibration "a cornerstone" of the recipe.
  - Ablation: a 7B model trained on unfiltered DeepScaleR, which is mostly 8/8 problems, showed only marginal gains, and its average reward passed 0.7 quickly. Removing perfect-score samples gave "consistent performance improvements" (shown only in a figure, no number in the text). An aggressively filtered, all-hard set was also worse.
  - Whole-recipe results: Qwen3-4B went from 73.8 to 81.2 on AIME24 and from 65.6 to 79.4 on AIME25. DeepSeek-R1-Distill-7B went from 55.0 to 72.6 on AIME24.
  - Settings: G=8. The 4B run took about 10 days on 32 H800s.
  — [Polaris blog](https://hkunlp.github.io/blog/2025/Polaris); [Seed blog](https://seed.bytedance.com/en/blog/seed-s-open-source-rl-recipe-makes-4b-model-rival-235b-on-math-reasoning); [Polaris-4B model card](https://huggingface.co/POLARIS-Project/Polaris-4B-Preview)
- **Skywork-OR1 (May 2025, arXiv 2505.22312, 7B/32B).**
  - Offline: before training, prompts are removed if the base model's correctness rate is 1 or 0, which the report calls model-aware difficulty estimation.
  - Online: at the start of each stage, prompts the actor solved with correctness 1 in the previous stage are discarded.
  - Batches: only prompts whose group has at least one non-zero advantage are kept (rejection sampling). The stated reason is that zero-advantage groups still affect the entropy/KL terms and can destabilize training.
  - I found no numeric ablation isolating the filter in the part of the report I could read.
  — [Skywork-OR1 report](https://arxiv.org/html/2505.22312v2); [HF model card](https://huggingface.co/Skywork/Skywork-OR1-32B-Preview)
- **Theory of why intermediate difficulty matters (Bae et al., "Online Difficulty Filtering for Reasoning Oriented RL", arXiv 2504.03380, Apr 2025, rev. Jan 2026, EACL 2026).** Expected policy improvement is lower-bounded by the variance of task-level success probabilities, so "selecting tasks of intermediate difficulty maximizes learning efficiency." Their "balanced filtering" gives "up to +12% gains in less than half the training steps of standard GRPO" on math benchmarks. — [arXiv 2504.03380](https://arxiv.org/abs/2504.03380v2)
- **SPEED-RL (Jun 2025, arXiv 2506.09016).** The signal-to-noise ratio of the gradient estimator "significantly deteriorates" for prompts with pass rates near 0% or 100%. SPEED screens each prompt with a few rollouts and spends the full rollout budget only on prompts of intermediate pass rate. It reports 2x to 6x faster training (about 4x on average) without accuracy loss. Caveat: v2 carries an author note that the preprint "contains an issue that we are currently investigating." — [arXiv 2506.09016](https://arxiv.org/abs/2506.09016v1); [project page](https://zanette-labs.github.io/speed-rl)

### Inferences
- With base train accuracy at 0.875 and 79% all-correct groups at G=8, a Polaris/Skywork-style offline filter would keep about 14–21% of the data. That is roughly 230–330 questions: the 14% mixed plus some of the 6.5% all-wrong.
  - The pass-rate estimate is noisy at k=8. Estimating with k=16–32 at the training temperature, then keeping 0 < p < 1 or Polaris's stricter p ≤ 0.5, is cheap: about 1,593 × 32 generations with vLLM, a few GPU-hours on an H100.
  - The 6.5% all-wrong set should be inspected for label errors before it is kept. In ENEM-style data, an all-wrong group at k=8 is often a broken key, a missing figure or an ambiguous item.
- Training on the filtered ~300 items for several epochs is closer to the published regime than 2 epochs over 1,593 mostly-solved items. LIMR and 1-shot RLVR (section 6) suggest such small curated sets can work.

### Gaps
- No exact AIME numbers for "filter on vs off" were found in Skywork-OR1 or Polaris text. Polaris shows them only in a figure.
- DeepScaleR, Open-Reasoner-Zero and Light-R1 data-filtering details were not verified in this pass. I recall that Light-R1 used difficulty filtering by DeepSeek-R1 pass rate, but that is unverified and should not be cited without checking.
- No paper found studies humanities/language MCQ (non-math) difficulty filtering specifically.

---

## 2. Online/dynamic sampling and selective rollouts

### Takeaway
DAPO's dynamic sampling over-samples prompts and discards groups with accuracy exactly 0 or 1 until the batch is full. It is the standard fix, but its contribution to DAPO's accuracy is disputed (+8 vs about +2 AIME points across sources). It costs extra rollouts, and the cost grows when most prompts are saturated: about 5x over-sampling would be needed at our 14% informative rate. GRESO avoids most of that cost by skipping prompts that were zero-variance in recent epochs. TRL 1.18 has no built-in dynamic-sampling option, only the `frac_reward_zero_std` metric, so this must be done offline or with a custom sampler/trainer subclass.

### Cited Findings
- **DAPO (ByteDance Seed/Tsinghua, Mar 2025, arXiv 2503.14476).**
  - Method: keeps only groups with 0 < #correct < G, over-sampling and discarding prompts with accuracy exactly 0 or 1 so each batch is full of prompts with non-zero gradients. Reached 50 on AIME24 with Qwen2.5-32B, versus 47 for DeepSeek-R1-Zero-Qwen-32B, in about half the steps. — [DAPO paper](https://arxiv.org/pdf/2503.14476v2); [DAPO project](https://dapo-sia.github.io)
  - Disputed contribution: one reading note's cumulative table credits dynamic sampling with a 42 → 50 AIME increase. The verl reproduction reports 52 with dynamic sampling and 50 without. — [jianyuh note](https://jianyuh.github.io/dapo/2025/05/01/DAPO.html); [verl DAPO recipe](https://verl.readthedocs.io/en/v0.5.x/algo/dapo.html)
- **GRESO, "Act Only When It Pays" (Zheng et al., Jun 2025, arXiv 2506.02177, NeurIPS 2025).**
  - Observation: zero-variance prompts are temporally consistent. Over 90% of prompts flagged zero-variance in an epoch were also flagged in earlier epochs.
  - Method: GRESO skips such prompts probabilistically before rollout. About 20% of previously zero-variance prompts later become informative again, so it keeps some exploration.
  - Results: up to 2.4x rollout speedup and 2.0x total training speedup with no accuracy loss, and up to 3.35x fewer rollouts than Dynamic Sampling. Settings: Qwen2.5-Math-1.5B/7B and DeepSeek-R1-Distill-Qwen-1.5B on math. Code: Infini-AI-Lab/GRESO.
  — [GRESO project page](https://infini-ai-lab.github.io/GRESO); [arXiv HTML](https://arxiv.org/html/2506.02177v1); [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2025/hash/b42fb82fc3ffb88b872c4714f093875d-Abstract-Conference.html)
- **Polaris's in-training easy-data removal.** Each sample's accuracy is tracked starting from its offline pass rate. At the end of each training phase, samples with accuracy above 0.9 are removed. — [Polaris blog](https://hkunlp.github.io/blog/2025/Polaris)
- **Skywork-OR1's online filtering.** Prompts solved at correctness 1 in a stage are dropped from the next stage, and batches contain only prompts with a non-zero-advantage group. — [Skywork-OR1](https://arxiv.org/html/2505.22312v2)
- **Other pre-rollout predictors.** HIVE uses prompt entropy as a cheap online check before rollout, and DEPO filters prompts online with a difficulty estimator. — [HIVE arXiv 2603.25184](https://arxiv.org/html/2603.25184); [DEPO arXiv 2602.06375](https://www.arxiv.org/pdf/2602.06375)
- **TRL 1.18 support.** No dedicated zero-variance-group filter is documented. The metric `frac_reward_zero_std` reports the fraction of groups with zero reward std. Reward functions receive `trainer_state`, which can carry curriculum logic. — [TRL GRPO docs](https://huggingface.co/docs/trl/main/en/grpo_trainer)

### Inferences
- In our setting, plain over-sampling is expensive. To get 8 informative prompts per step at a 14% mixed rate, you would generate for about 57 prompts (456 completions at G=8) per step.
  - A cheaper TRL-native approach is to do the filtering offline (section 1), then re-estimate pass rates between epochs, Polaris/GRESO style. That means re-running a quick k=8–16 vLLM pass over the remaining pool and dropping items above 0.9.
  - A custom sampler could down-weight prompts that were all-correct last time, with GRESO-like probabilistic skipping at about 20% re-check probability.
- Because loss_type "grpo" averages over the batch, zero-advantage groups don't add gradient, but they dilute the effective batch. Combined with LoRA and lr 1e-5, the effective update per step was tiny, consistent with the null result.

### Gaps
- I did not verify whether TRL versions after 1.18 added a dynamic-sampling flag. The docs fetch was truncated at 100K characters.
- The cost/benefit of dynamic sampling at very high saturation (>75% all-correct) is not reported directly in any source found.

---

## 3. Larger groups and adaptive rollout budgets

### Takeaway
Larger G raises the chance that a p≈0.9 prompt produces at least one failure. At p=0.9, P(all correct) is about 0.43 at G=8, 0.19 at G=16 and 0.03 at G=32. Published work supports scaling rollouts per prompt (BroRL goes to N=512) and allocating rollouts adaptively, with more on uncertain or hard prompts and fewer on easy ones. A single-GPU TRL setup can afford G=16–32 by lowering prompts/step and using vLLM colocate.

### Cited Findings
- **BroRL (NVIDIA, Oct 2025, arXiv 2510.01180, ICML 2026).**
  - Method: scales rollouts per prompt to hundreds or thousands. Its mass-balance analysis argues that as N grows, the net change in correct-answer probability mass tends toward non-negative.
  - Results: it revived a 1.5B model that had saturated after 3K ProRL steps. With N=512 the dynamic-sampling pass rate was 62%, versus 41% before, meaning fewer all-correct/all-wrong groups.
  — [arXiv 2510.01180](https://arxiv.org/abs/2510.01180v1); [NVIDIA blog](https://developer.nvidia.com/blog/breaking-through-rl-training-limits-with-scaling-rollouts-in-brorl); [follow-up description](https://arxiv.org/pdf/2608.29296)
- **Skywork-OR1 on group size.** Group sizes 4, 8 and 16 had only minor effects on entropy dynamics. The report has a section claiming larger group size improves test performance, but I could not read its numbers. Ablations used G=16. — [Skywork-OR1](https://arxiv.org/html/2505.22312v2)
- **VIP (Nguyen et al., arXiv 2602.01601, ICLR 2026).** Predicts per-prompt gradient variance with a Gaussian process over prompt embeddings, then allocates a fixed rollout budget across the batch to minimize expected gradient variance, using a convex program with greedy integer rounding. — [arXiv 2602.01601](https://arxiv.org/html/2602.01601v1)
- **AERO (arXiv 2602.14338).** Adaptive allocation that gives more rollouts to hard all-fail prompts and fewer to easy ones. It reports a 48% reduction in total training compute under the same rollout budget. — [arXiv 2602.14338](https://arxiv.org/html/2602.14338v1)
- **Other allocation work.**
  - Difficulty-dependent budgets: [arXiv 2505.18573](https://arxiv.org/pdf/2505.18573v2).
  - AdaRoll-GRPO, allocation across vanilla GRPO, Dr. GRPO and DAPO: [arXiv 2610.37429](https://arxiv.org/pdf/2610.37429).
  - Early stopping of zero-variance groups mid-rollout: [arXiv 2605.05802](https://arxiv.org/pdf/2605.05802).
- **TRL support.** `num_generations` (default 8) sets G, and the effective batch must be divisible by it. `generation_batch_size`/`steps_per_generation` decouple generation from optimizer batch. — [TRL GRPO docs](https://huggingface.co/docs/trl/main/en/grpo_trainer)

### Inferences
- A practical option for our run is G=16 or 32 with 4 prompts/step. With 1,593 prompts at p≈0.875, G=32 would leave only about 1.4% of p=0.875 prompts all-correct. Compute grows linearly in G, though thinking-mode Qwen3-14B completions are long.
- A two-stage per-prompt budget that is easy to implement offline is "screen with 8, extend to 32 only if mixed or near-boundary." It approximates SPEED/AERO.

### Gaps
- I did not find a source for "Knapsack RL" or "Reinforce-Ada" in this pass, so their numbers are unverified.
- No source gives G-scaling results for 14B models on non-math MCQ.

---

## 4. Curriculum and making training data harder (esp. multiple-choice)

### Takeaway
The curriculum evidence favors online targeting of intermediate difficulty (SPEED-RL, balanced filtering, Polaris's staged easy-data removal) over a fixed easy-to-hard ordering. For MCQ data, two 2025–26 lines of work matter most:
- **Convert to open-form.** ReVeL rewrites MCQs as verifiable open-form questions and reports about +6 points OpenQA accuracy, with MCQ benchmarks showing up to 20 points of score inflation from option leakage.
- **Strengthen the distractors.** IDC shows that stronger distractors mitigate guessing and that train/test option-count mismatch hurts.

Both are direct ways to turn 87.5%-solved MCQs into harder, more informative items.

### Cited Findings
- **ReVeL, "Beyond Multiple Choice: Verifiable OpenQA for Robust Vision-Language RFT" (arXiv 2511.17405, Nov 2025; Qwen2.5-VL with GRPO).**
  - Method: an LLM rewrites MCQs into open-form questions, categorized by answer type, each type with its own rewriting and verification scheme.
  - Results: 20k MCQA examples converted. Training on the open-form version matches MCQA accuracy on MC benchmarks and improves OpenQA by about 6 points. MCQA benchmarks show up to 20 points of inflation versus OpenQA. Options "may leak exploitable signals" and encourage guessing during RFT.
  — [arXiv 2511.17405](https://arxiv.org/abs/2511.17405v2)
- **Iterative Distractor Curation (IDC), "Rethinking Multiple-Choice Questions for RLVR: Unlocking Potential via Distractor Design" (Guo et al., arXiv 2603.12826, Mar 2026, Findings of ACL 2026).**
  - MCQ RLVR risks reward hacking through guessing or elimination.
  - A mismatch between train and test option counts hurts performance.
  - "Strong distractors effectively mitigate random guessing," making RLVR work even with 2-way questions.
  - IDC actively builds harder distractors to block elimination shortcuts and reports "significant gains" over the original data (no numbers in the abstract).
  — [arXiv 2603.12826](https://arxiv.org/pdf/2603.12826); [ACL Anthology](https://preview.aclanthology.org/ingest-acl/2026.findings-acl.1003/)
- **VMR-RLVR (arXiv 2511.02463).** Goes the opposite direction: it converts open-ended prompts into 2-option comparisons (chosen vs rejected) for rule-based reward and reports +3.29 average over an RL-with-reward-model baseline on 7 open-ended benchmarks. Training only on MC data collapsed response lengths, so a small RLHF term was mixed in. — [arXiv 2511.02463](https://arxiv.org/html/2511.02463v3)
- **Curriculum by intermediate difficulty.** SPEED-RL reports about 4x average speedup ([project](https://zanette-labs.github.io/speed-rl)). Balanced online filtering reports +12% in under half the steps ([arXiv 2504.03380](https://arxiv.org/abs/2504.03380v2)). Polaris uses staged removal of samples above 0.9 accuracy plus a stage-wise temperature increase ([Polaris](https://hkunlp.github.io/blog/2025/Polaris)).
- **Polaris on temperature and diversity as a difficulty lever.**
  - Initial temperatures were chosen from a "Controlled Exploration Zone": 1.4 for Qwen3-4B (stages 1.4 → 1.45 → 1.5) and 0.7 → 1.0 → 1.1 for DeepSeek-R1-Distill-7B. The common 0.6 or 1.0 setting reportedly degraded performance, and for Qwen3-4B performance collapsed near 1.55.
  - Skywork-OR1 found that temperature 0.6 led to entropy collapse within about 100 steps, while 1.0 gave a stronger learning signal.
  - Higher temperature lowers training pass rate, so it also turns all-correct groups into mixed ones.
  — [Polaris](https://hkunlp.github.io/blog/2025/Polaris); [Skywork-OR1](https://arxiv.org/html/2505.22312v2)

### Inferences
- Candidate transformations for ENEM data, ordered by implementation ease:
  1. Shuffle option order and relabel letters, which removes positional memorization.
  2. Remove options and require the answer text, verified by string match or a judge. This is the ReVeL style.
  3. Replace weak distractors with model-generated strong distractors, IDC style.
  4. Increase the option count. Note IDC's warning about train/test option-count mismatch; ENEM has 5 options.
  5. Raise the sampling temperature from Qwen3's default 0.6 toward 1.0+.

  Each should be re-filtered by pass rate after transformation.
- Contamination matters: 0.925 test vs 0.883 contamination-free test suggests memorized items. Open-form rewriting also reduces the benefit of memorized answer letters.

### Gaps
- No specific paper on self-play/synthetic question generation (e.g., Absolute Zero, R-Zero, SwS) was verified in this pass.
- No source evaluates these transformations on Portuguese or humanities exams.

---

## 5. Learning from all-wrong groups (hints, partial solutions, off-policy traces) and from all-correct groups

### Takeaway
Hint/guidance methods add a hint or partial solution only when all rollouts fail and correct for the off-policy context with importance sampling. Examples are Guide-GRPO, QuestA, HINT and HiLL. LUFFY mixes in expert traces. They report about +4 to +10 points on math. For us, all-wrong groups are only 6.5% of the data, so these methods address a small slice. Most of the lost signal is in the 79% all-correct groups, which these methods don't touch. Those groups need harder data (sections 1 and 4) or larger G (section 3).

### Cited Findings
- **Guide-GRPO, "Adaptive Guidance Accelerates RL of Reasoning Models" (Nath et al., Scale AI, arXiv 2506.13923, Jun 2025, NeurIPS 2025).** Hints go into the context only for problems where all unguided rollouts failed, and the importance-sampling ratio is adjusted for those off-policy trajectories. Up to 4% macro-average improvement across math benchmarks at 7B and 32B. Evaluated only up to 32B and 8k context. — [arXiv 2506.13923](https://arxiv.org/html/2506.13923v1); [Scale Labs](https://labs.scale.com/papers/guide)
- **QuestA (arXiv 2507.13266, ICLR 2026).**
  - Method: injects partial solutions into prompts for problems where the base pass rate is near zero.
  - Results at 1.5B: AIME24 72.50 (+10.73), AIME25 62.29 (+12.79), HMMT25 41.67 (+10.11).
  - Training on easy prompts reduces diversity and pass@k at large k. QuestA reportedly preserves or improves pass@k across all k. Numbers differ between arXiv versions.
  — [arXiv 2507.13266](https://arxiv.org/html/2507.13266v3); [ICLR poster](https://iclr.cc/virtual/2026/poster/10011647)
- **HINT (arXiv 2510.09388) and HiLL (arXiv 2604.00698).** Both give hints to all-incorrect GRPO groups; HINT uses heuristic rather than answer-level hints. — [HINT](https://arxiv.org/html/2510.09388v1); [HiLL](https://arxiv.org/pdf/2604.00698)
- **LUFFY, "Learning to Reason under Off-Policy Guidance" (Yan et al., arXiv 2504.14945, NeurIPS 2025).** Mixed-policy GRPO that adds off-policy traces from a stronger model (DeepSeek-R1), with importance sampling and "regularized policy shaping" to keep exploration alive. Reports over +6.4 average across 6 math benchmarks, over +6.2 out of distribution, and success on weak models where on-policy RLVR fails. — [arXiv 2504.14945](https://arxiv.org/pdf/2504.14945v5); [NeurIPS](https://neurips.cc/virtual/2025/poster/115413)
- **One-shot RLVR on post-saturation gains.** Test performance kept improving after training accuracy saturated, and entropy loss alone with no outcome reward improved Qwen2.5-Math-1.5B on MATH500 by 27.4 points. This suggests all-correct phases are not useless when entropy/exploration terms are present. — [arXiv 2504.20571](https://arxiv.org/abs/2504.20571v1)
- **TRL options relevant to signal shaping.**
  - `loss_type`: `"grpo"`, `"dapo"` (TRL default), `"dr_grpo"`, `"sapo"`, cispo.
  - `scale_rewards`: `"group"` (default), `False` (Dr. GRPO, removes difficulty bias), or `"batch"` (Lite PPO).
  - Exploration: `epsilon_high` (DAPO uses 0.28), entropy controls `entropy_coef` and `use_adaptive_entropy` (Skywork-OR1 style), `top_entropy_quantile`.
  - Multiple rewards: several reward functions with `reward_weights`. A function returning `None` excludes that sample, which allows per-item reward routing.
  — [TRL GRPO docs](https://huggingface.co/docs/trl/main/en/grpo_trainer)

### Inferences
- Guide-style hints are easy to implement for ENEM because the answer key and often an official solution or commentary exist. They need a custom trainer step: regenerate with a hint, then apply the IS correction. They would fix only about 6.5% of groups, after removing bad-label items.
- A secondary reward on all-correct groups, such as a length penalty or a calibration/confidence reward, creates within-group variance. However, it optimizes efficiency rather than accuracy, so it would not be expected to move val/test accuracy. No source found quantifies this for accuracy.

### Gaps
- No verified source in this pass quantifies length/efficiency rewards on all-correct groups (e.g., Kimi k1.5 length penalty). That needs a separate check.
- None of the hint papers evaluate LoRA training or non-math domains.

---

## 6. How many training examples RLVR needs

### Takeaway
Very small, well-chosen sets suffice for RLVR on math. One example matched a 1.2K subset, and LIMR's 1,389 selected samples beat the full 8,523. So shrinking 1,593 ENEM items to a few hundred mixed-difficulty ones is consistent with the literature. Training longer (many epochs) on that subset is what these papers did. Caveat: these results are on Qwen2.5-Math, whose base models have strong latent abilities. Their transfer to a 14B thinking model already at 0.83–0.93 accuracy is unproven.

### Cited Findings
- **1-shot RLVR (Wang et al., arXiv 2504.20571, Apr 2025, NeurIPS 2025).** Qwen2.5-Math-1.5B went from 36.0% to 73.6% on MATH500 with one example, about 8.6 points of it beyond format correction. Two examples reached 74.8% MATH500 and 36.6% average, slightly above a 1.2K DeepScaleR subset (73.6%, 35.9%). The authors also report cross-domain generalization and continued test gains after training accuracy saturates. Code: ypwang61/One-Shot-RLVR. — [arXiv 2504.20571](https://arxiv.org/abs/2504.20571v1); [MSR page](https://www.microsoft.com/en-us/research/publication/reinforcement-learning-for-reasoning-in-large-language-models-with-one-training-example/)
- **LIMR (Li, Zou, Liu, GAIR, arXiv 2502.11886, Feb 2025).** Learning Impact Measurement scores each sample by how well its reward trajectory aligns with the model's overall learning curve. 1,389 selected MATH (levels 3–5) samples beat the full 8,523, and LIM beat random selection of the same size. AIME24 was 32.5 vs 15.8 for LIMO. Code: GAIR-NLP/LIMR. — [arXiv 2502.11886](https://arxiv.org/abs/2502.11886); [GitHub](https://github.com/GAIR-NLP/LIMR)
- **Polaris on overly easy data.** Unfiltered (mostly 8/8) training data gave marginal gains, with reward passing 0.7 quickly. — [Polaris](https://hkunlp.github.io/blog/2025/Polaris)

### Inferences
- A failed run with 1,593 mostly-solved items and about 1.1 informative prompts/step is consistent with Polaris's "unfiltered = marginal gain" finding.
- A plausible next run, drawn from the sources above:
  1. Offline-filter to 0 < p ≤ ~0.75 using k=16–32 at temperature about 0.8–1.0, after fixing broken all-wrong items.
  2. Optionally add open-form rewritten versions of saturated items and re-filter them.
  3. Train with G=16, 4–8 prompts/step, several epochs.
  4. Re-estimate pass rates between epochs and drop items above 0.9.
  5. Consider `loss_type="dapo"` with `epsilon_high=0.28`, and a higher lr for LoRA.

  Several of these choices (the 0.75 bound, the temperature, the lr) are not taken from any source here.
- The base model's ceiling matters. With 0.925 test accuracy, the room for improvement is small, and gains may only show up on a harder or open-form eval.

### Gaps
- No source tests 1-shot or LIMR-style results on 14B instruct/thinking models or on non-math MCQ.
- LoRA-specific effects (rank, lr) on saturated RLVR were not covered in this pass.
