# Evaluation methodology for RLVR fine-tuning on small exam benchmarks

Setup being assessed: GRPO-trained Qwen3-14B variants compared with the base model on val (N=189, ENEM 2020–21), test (N=270, ENEM 2022–24) and test_clean (N=82, FUVEST/UNICAMP 2027, after the training cutoff). Each question gets K=8 samples, scored as avg@8, maj@8 and pass@8, with paired bootstrap CIs and McNemar on maj@8. The observed differences are about ±1.5 points and none is significant. Checkpoints are saved every 25 steps (17 in total), and the best one is picked on val using 4 samples per question; val ranges from 0.820 to 0.844 across checkpoints. About 100 training questions were missed by all 8 samples, and in 74% of them all 8 samples chose the same wrong letter.

## 1. Minimum detectable effect and power for paired accuracy with N≈80–270 and K samples

### Takeaway
With N=82–270, a paired comparison can only reliably detect gaps of about 4–10 accuracy points (80% power, α=0.05). A ±1.5-point gap would need roughly 1,700–3,500 questions. Using K=8 samples per question removes the within-question sampling noise. It cannot remove the between-question variance, which is what limits small benchmarks, so a "not significant" result here is expected and says nothing in either direction.

### Cited Findings
- Miller, "Adding Error Bars to Evals" (Anthropic, arXiv 2411.00640, Nov 2024) treats eval questions as draws from a super-population.
  - Variance decomposes as Var(μ̂) = (Var(x) + E[σ²]) / n. Var(x) is the between-question variance of each question's true success probability, and E[σ²] is the mean within-question (sampling) variance.
  - With K samples per question, the within-question term becomes E[σ²]/K. — [arXiv 2411.00640](https://arxiv.org/html/2411.00640v1)
- Miller's power formula: MDE δ = (z_{α/2} + z_β)·√[(ω² + σ_A²/K_A + σ_B²/K_B)/n], where ω² = Var(x_A) + Var(x_B) − 2Cov(x_A, x_B). The sample-size formula is n = (z_{α/2}+z_β)²·(ω² + σ_A²/K_A + σ_B²/K_B)/δ². — [arXiv 2411.00640](https://arxiv.org/html/2411.00640v1)
- Miller's worked examples:
  - With uniform difficulty, K=2 cuts the variance of the mean by 1/3, K=4 by 1/2 and K=6 by 5/9. The asymptotic limit is 2/3, because the between-question variance stays.
  - With n=198, σ²=1/6, ω²=1/9 and correlation 0.5, raising K from 1 to 10 lowers the MDE from 13.2% to 7.5%.
  - Detecting δ=3 points at α=0.05 and 80% power needs about 969 questions, so Miller suggests at least 1,000 questions for new evals. — [arXiv 2411.00640](https://arxiv.org/html/2411.00640v1)
- Miller's other recommendations:
  - Use CLT standard errors, not the bootstrap, unless the estimator is complex.
  - Report the SE and the question count.
  - Use paired differences and report the score correlation.
  - Use clustered SEs when questions share a stimulus; naive SEs can be about 3× too narrow.
  - Do not lower the temperature to reduce variance, because it can add bias.
  - When chain-of-thought is not used, use next-token probabilities to remove within-question variance.
  — [arXiv 2411.00640](https://arxiv.org/html/2411.00640v1)
- Anthropic's companion post (Nov 19, 2024) gives the same five rules: CLT SEM, clustered SEs, resampling (the Inspect "epochs" parameter) or next-token probabilities, paired differences, and power analysis. It reports that frontier models' per-question scores correlate at about 0.3–0.7, so a paired analysis reduces error "at no cost". — [Anthropic, "A statistical approach to model evaluations"](https://www.anthropic.com/research/statistical-approach-to-model-evals)
- Madaan et al., "Quantifying Variance in Evaluation Benchmarks" (Meta, arXiv 2406.10229, Jun 2024; NeurIPS 2024 workshop), define seed variance as the standard deviation of benchmark scores across models that differ only in their training seed. They recommend comparing any gap between training setups against this noise. They also find that IRT and item-analysis methods "struggle to meaningfully reduce variance". — [arXiv 2406.10229](https://arxiv.org/html/2406.10229v1)

### Inferences (my calculations from the formulas above)
- **The McNemar/maj@8 MDE.** For a paired binary outcome, SE_diff ≈ √(d/N), where d = p₁₀ + p₀₁ is the discordant-pair rate. MDE at 80% power ≈ 2.80·SE_diff.

  | N | d = 5% | d = 10% |
  |---|---|---|
  | 82 (test_clean) | 6.9 pts | 9.8 pts |
  | 189 (val) | 4.6 pts | 6.4 pts |
  | 270 (test) | 3.8 pts | 5.4 pts |
  | 459 (val+test pooled) | 2.9 pts | 4.1 pts |

  Detecting a 1.5-point gap would need N ≈ 7.84·d/0.015², which is about 1,740 questions at d=5% and 3,480 at d=10%.
  - **Action:** compute d for each pair of models and report it with the MDE. The observed ±1.5 points falls well below every MDE in the table.
- **avg@8 is more powerful than maj@8.** maj@8 throws away information by turning each question into 0/1. avg@8 keeps a continuous per-question score. The paired SE for avg@8 is sd(Δᵢ)/√N, where Δᵢ is the per-question difference in mean correctness, and it is usually smaller.
  - Make avg@8 the primary metric, with a paired t-test or CLT CI on Δᵢ, which is what Miller recommends.
  - Report maj@8 and pass@8 as secondary metrics only.
  - pass@8 is close to its ceiling and mostly measures coverage, not whether RL improved the model.
- **Going beyond K=8 has almost no value at this N.** Once K≥8, the E[σ²]/K term is small next to ω². The remaining uncertainty comes from which questions are in the set.
- **Next-token probability scoring.** For the base model's non-chain-of-thought variant, scoring the probability of the correct letter would remove the sampling term entirely (per Miller). It does not apply to thinking-mode runs.
- **Pooling is the cheapest lever.** Pre-registering one pooled comparison (val+test, N=459, or all 541 questions) brings the MDE to roughly 3–4 points. Splitting results across three sets and three metrics multiplies the comparisons without adding power.
  - If several metrics or sets are reported as confirmatory, apply Holm or Bonferroni correction.
- **Clustered SEs.** ENEM and FUVEST include multi-question shared texts and figures. Cluster the SEs by stimulus where one exists, since naive SEs may be too narrow.
- **Equivalence testing.** A null result should be reported as a CI, for example "Δ = +0.8 [−2.9, +4.5]". If the claim is "no meaningful change", use an equivalence test (TOST) with a stated margin, for example ±3 points.

### Gaps
- I found no published per-question correlation or discordance rates for Qwen3-14B base vs GRPO on Portuguese exam MCQs. These must be measured on the project's own runs.
- I did not find a paper that gives closed-form MDEs specifically for avg@K, maj@K and pass@K side by side.

## 2. Seed and run variance in RLVR results, and evaluation pitfalls

### Takeaway
Hochlehnert et al. (2025) find that many reported RLVR gains on small math benchmarks fall within seed, sampling and hardware noise. Their causes include seed variance of 5–15 points on 30–40-question sets and up to 15-point swings from temperature alone. Some 2025 RL methods did hold up, notably DeepScaleR and FastCuRL. The authors recommend multiple seeds, fixed and tuned decoding settings, long max-token limits, the correct chat template, and paired tests.

### Cited Findings
- Hochlehnert, Bhatnagar, Udandarao et al., "A Sober Look at Progress in Language Model Reasoning" (arXiv 2504.07086, Apr 2025; COLM 2025), on seed variance:
  - The Pass@1 standard deviation across seeds is about 5–15 points on AIME'24 (up to 15) and AMC'23 (up to 13).
  - One question shifts Pass@1 by 2.5–3.3 points on these small sets.
  - For R1-Distill-1.5B, scores were 28.7±4.8 (AIME'24), 22.3±5.2 (AIME'25), 71.5±3.9 (AMC'23) and 84.9±0.3 (MATH500).
  — [arXiv 2504.07086](https://arxiv.org/html/2504.07086v2)
- The same paper on number of seeds: bootstrapped means stabilise at about 30 seeds, which the authors call the minimum standard. In their standardized runs they used 10 seeds for AIME and AMC and 3 for the larger benchmarks. — [arXiv 2504.07086](https://arxiv.org/html/2504.07086v2)
- The same paper on decoding and setup:
  - Temperature alone changes results by up to 15 points, and top_p by up to 8.
  - Reducing max_new_tokens hurts, especially on long problems; the authors recommend 32K+ tokens for reasoning models.
  - Omitting the chat template lowers accuracy.
  - Five compute clusters gave AIME'24 differences of up to 8 points, and the same container gave Qwen2.5-Math-1.5B 7.3±3.8 vs 11.3±3.6.
  - Evaluation frameworks differed too: S1.1-7B scored 22.2 with lighteval vs 17.7 with evalchemy.
  — [arXiv 2504.07086](https://arxiv.org/html/2504.07086v2)
- The same paper on which RL gains held up:
  - OpenRS (reported +10–15%), the L1 variants, Still-3 and Light-R1 showed no significant improvement over their base models.
  - II-Thought's AIME'24 gains did not carry over to AIME'25.
  - DeepScaleR, FastCuRL and Nemotron-RR showed robust gains.
  - RL-zero on Qwen2.5-Math beat its base model but was often at or below instruction tuning, and RL models dropped sharply from AIME'24 to AIME'25, which the authors read as overfitting.
  - SFT on reasoning traces generalised more consistently.
  — [arXiv 2504.07086](https://arxiv.org/html/2504.07086v2)
- The same paper's recommended protocol: a containerised stack with documented hardware; decoding settings tuned per model and then fixed; a long context; robust answer extraction; release of outputs; and paired significance tests against the baseline. — [arXiv 2504.07086](https://arxiv.org/html/2504.07086v2)
- ReasonBENCH (arXiv 2512.07795, Dec 2025) also reports substantial run-level instability in LLM reasoning, even under greedy decoding. I only saw a search snippet of this paper. — [arXiv 2512.07795](https://arxiv.org/pdf/2512.07795)
- Madaan et al. recommend comparing training-setup differences against the seed variance of models trained with different seeds. — [arXiv 2406.10229](https://arxiv.org/html/2406.10229v1)

### Inferences
- The project has one training run per variant, so its current CIs cover evaluation sampling only, not training-seed variance. Hochlehnert-style eval-seed variance is already largely averaged out by K=8, but variance between training runs is not measured at all.
  - **Action:** train at least 2–3 seeds of the best GRPO configuration, and at least 2 of the base-vs-variant contrast, before claiming any effect. Report the spread across training seeds next to the eval CI.
- **Pitfall checklist to verify:**
  - The base and RL models must be evaluated with identical temperature, top_p, max_tokens, chat template, thinking mode and answer-extraction regex.
  - Qwen3 in thinking mode needs a long max_tokens. Report the truncation rate per model, because RL often changes response length, and truncations become wrong answers by construction.
  - Use the same vLLM version, dtype and GPU type for every model.
  - Hochlehnert recommends tuning decoding settings per model. For a fair comparison, either use the vendor-recommended settings for Qwen3 for both models (for thinking mode, temperature 0.6 and top_p 0.95 per the Qwen3 model card; not verified in this session), or run a small sweep for both.
- Format-compliance gains (the RL model emitting a parseable letter more often) can masquerade as reasoning gains. Report the parse-failure rate separately.

### Gaps
- I found no quantified training-seed variance for GRPO on 14B models with multiple-choice exam data. Hochlehnert's numbers come from 1.5B–7B models on math and mix eval-seed with model differences.
- I did not verify the Qwen3 recommended sampling settings from a primary source in this session.

## 3. Checkpoint selection bias (the winner's curse) and its alternatives

### Takeaway
Picking the maximum of 17 noisy val estimates inflates the chosen checkpoint's val score. The observed 2.4-point spread (0.820–0.844) is about what pure sampling noise would produce, so the "best" checkpoint is likely no better than the others. Pre-specify the final checkpoint or a smoothed choice, use more samples per question for selection, and never report the selection val score as a result.

### Cited Findings
- When K models are evaluated on the same validation set of size n, the selected winner's apparent performance is biased upward. The bias is concentrated in small samples where the models are close together. — [arXiv 2602.19481 (2026)](https://arxiv.org/html/2602.19481v1)
- Any set that influences which model is picked becomes a validation set with optimistic bias; only an untouched test set gives an unbiased estimate. — [Georgia Tech ECE 6254 lecture notes](https://mdav.ece.gatech.edu/ece-6254-spring2024/notes/17-model-selection-validation.pdf)
- A meta-analysis of more than 100 Kaggle competitions studied the "adaptivity gap" from test-set reuse. Adaptive holdout mechanisms that add noise support more queries before overfitting. — [arXiv 1905.10360](https://arxiv.org/pdf/1905.10360.pdf)
- The risk of overfitting to the validation set grows with the total number of validation queries, including many checkpoints per run. — [arXiv 2603.11056](https://arxiv.org/pdf/2603.11056)
- In medical imaging, the top checkpoint chosen on a small validation set was unstable under resampling of the validation data and generalised poorly to out-of-domain test data. — [search result; arXiv 2310.16052](https://arxiv.org/pdf/2310.16052)
- Uncertainty-guided checkpoint selection for RL fine-tuning of LLMs (arXiv 2511.09864, Nov 2025) proposes choosing checkpoints without a validation set, from per-sample uncertainty and training rewards. The authors claim it matches or beats validation-based selection; I have not verified this. — [arXiv 2511.09864](https://arxiv.org/html/2511.09864v1)

### Inferences (my calculations)
- **How much of the val spread is noise.** The expected maximum of 17 independent N(0,σ²) draws is about 1.8σ, and the expected range is about 3.5σ. An observed range of 2.4 points implies σ ≈ 0.7 points per checkpoint.
  - σ here is checkpoint-specific noise. The questions are shared, so the between-question term mostly cancels.
  - This is roughly what K=4 sampling noise alone gives at N=189. For example, a mean within-question variance of about 0.06–0.08 gives √(0.07/(4·189)) ≈ 1.0 point.
  - So the val curve is consistent with a flat true curve. The expected optimistic bias of the chosen checkpoint is about 1.8×0.7 ≈ 1.2 points, which is the size of the effects being studied.
- **Recommendations, in order:**
  1. **Pre-register the final checkpoint**, or a fixed step chosen from training dynamics such as a reward plateau, as the primary result. Report the best-on-val checkpoint as secondary.
  2. **Use smoothing.** Pick the checkpoint with the best moving average over 3 adjacent checkpoints, or the plateau midpoint. Alternatively, average the weights of the last few checkpoints. The weight-averaging recommendation is general practice; I did not source it in this session.
  3. **Spend compute on selection samples.** Use K=8–16 on val for selection so the sampling term shrinks. Alternatively, evaluate fewer checkpoints (every 100 steps, giving about 5 candidates), which cuts the selection maximum from about 1.8σ to about 1.2σ.
  4. **Selection on val is fine as long as test and test_clean are never used for selection.** The val number for the selected checkpoint must not be presented as an estimate of performance.
  5. **Check the selection effect itself.** Bootstrap the whole selection procedure: resample val questions, re-pick the best checkpoint, and record which one wins. If the winner changes often, the selection is noise.
- A paired test of base vs the selected checkpoint on test is still valid, because test was not used for selection. Even so, report base vs the final checkpoint too, to show the conclusion does not depend on the choice.

### Gaps
- I found no LLM-RL-specific paper that quantifies the winner's-curse bias for checkpoint selection on small validation sets. The numbers above come from standard order-statistics reasoning applied to the project's own figures.

## 4. Detecting and handling label noise in multiple-choice benchmarks, and its effect on RLVR

### Takeaway
Error rates of 5–10% are typical in established benchmarks, and much higher in some subsets. Questions that strong models consistently miss are the best place to look for errors: Epoch estimated about 8% invalid on GPQA Diamond this way, and "Fantastic Bugs" reached up to 84% precision on its top-50 flagged items. The project's 100 all-wrong questions, 74% of them unanimous on the same wrong letter, should be expert-audited. Noisy labels measurably hurt RLVR once clean data is used as the reference: about 9 points on MATH-500 for fully wrong annotations, and up to 12% on real-world noisy Text2SQL.

### Cited Findings
- Gema et al., "Are We Done with MMLU?" (NAACL 2025, arXiv 2406.04127):
  - They estimate 6.49% of MMLU questions contain errors, and 57% of the analysed Virology questions do.
  - MMLU-Redux re-annotates 5,700 questions across all 57 subjects.
  - Rankings change on the corrected data: one model went from 16th to 1st on Virology.
  — [arXiv 2406.04127](https://arxiv.org/html/2406.04127v3); [ACL Anthology](https://aclanthology.org/2025.naacl-long.262)
- Vendrow et al., "Do Large Language Model Benchmarks Test Reliability?" (arXiv 2502.03461, Feb 2025), built "platinum" versions of 15 saturated benchmarks. On most of them, more than half of model failures were due to label noise or ambiguity. — [arXiv 2502.03461](https://arxiv.org/html/2502.03461v1)
- Epoch AI, "GPQA Diamond: What's left?" (Greg Burnham, May 30, 2025):
  - 14 models scoring at least 70% were used.
  - 40 of 198 questions were consistently missed (models scored 50% or less on them), and organic chemistry made up 70% of those vs 36% of the full benchmark.
  - The 7 questions with under 5% model accuracy were reviewed, and about 2.25 of the 6 assessed in detail were judged invalid.
  - The extrapolated estimate is about 15 of 198 (about 8%) invalid, so "at least 90% valid". This is similar to the roughly 7% estimated for FrontierMath.
  — [Epoch AI](https://epoch.ai/gradient-updates/gpqa-diamond-whats-left)
- Truong et al. (Stanford), "Fantastic Bugs and Where to Find Them in AI Benchmarks" (arXiv 2511.16842, Nov 2025):
  - They flag items from the correct/incorrect response matrix across many LLMs, using inter-item tetrachoric correlation, item scalability and item-total correlation. Items with negative or anomalous discrimination are flagged.
  - Up to 84% of the top-50 flagged items had confirmed flaws.
  - An LLM judge (o1) used as a first pass reached 98% precision on 100 GSM8K items.
  - Precision rises with the number and diversity of models; the authors recommend 60–80 LLMs from at least 10 organizations.
  — [arXiv 2511.16842](https://arxiv.org/html/2511.16842v1)
- An independent 2025 audit claims up to 12% of GPQA, MMLU-Pro and MMMU-Pro questions are broken. This is a blog source and unverified. A self-published Zenodo report claims a 26% defect rate for GPQA; it is polemical and not peer-reviewed, so treat it with caution. — [blog](https://0dev.duckdns.org/en/posts/audit-of-major-llm-benchmarks-reveals-12-of-questions-were-broken); [Zenodo](https://zenodo.org/records/18377266)
- Shao et al., "Spurious Rewards: Rethinking Training Signals in RLVR" (arXiv 2506.10947; ICML 2026):
  - Random rewards raised Qwen2.5-Math-7B on MATH-500 by 21.4 points, vs 29.1 with ground truth.
  - This is attributed to amplified "code reasoning" (65% to over 90% of responses) through GRPO clipping. With clipping disabled, random rewards gave no robust gain.
  - The effect does not transfer to Llama3 or OLMo2.
  — [arXiv 2506.10947](https://arxiv.org/abs/2506.10947); [PMLR v306](https://proceedings.mlr.press/v306/shao26d.html); clipping ablation summarised in [arXiv 2610.17824](https://arxiv.org/pdf/2610.17824)
- Wu et al., "Reasoning or Memorization?" (arXiv 2507.10532; AAAI 2026), attribute random-reward gains on Qwen to contamination. On their clean RandomCalculation benchmark, only accurate rewards produced steady gains; random rewards were unstable, and inverse rewards eroded math ability. — [arXiv 2507.10532](https://arxiv.org/abs/2507.10532)
- Zhu and Kang, "Noisy Data is Destructive to RLVR" (arXiv 2603.16140, Mar 2026; NeurIPS 2026 poster):
  - At least 16% of the "incorrect" annotations in prior noisy-label studies were actually correct.
  - After fixing these, training on 100% incorrect annotations lowers MATH-500 by 9 points relative to clean data (8–10 points elsewhere), and pure random annotations end below the base model.
  - Noise-robust algorithms failed to compensate.
  - Real-world noisy Text2SQL data cost up to 12% relative to a cleaned version.
  — [arXiv 2603.16140](https://arxiv.org/html/2603.16140v1)
- Noise-aware corrections exist:
  - Noise-corrected GRPO (El Mansouri et al., arXiv 2510.18924, Oct 2025; ICML 2026) models reward flips as Bernoulli noise, debiases the gradient, and reports up to +6.7 points on math and +1.5 on code. It argues group-normalised methods already damp individual-level noise. — [arXiv 2510.18924](https://arxiv.org/abs/2510.18924v2)
  - Cai et al. (arXiv 2510.00915) give backward and forward corrections for verifiers with false positives and negatives. — [arXiv 2510.00915](https://arxiv.org/html/2510.00915v3)

### Inferences
- **Why unanimous wrong answers point to the key or a trap.** ENEM questions have 5 options. If samples were independent uniform guesses, 8 of them agreeing on one letter would have probability 5·(1/5)⁸ ≈ 1.3×10⁻⁵. Unanimous agreement on a wrong letter therefore means the model has a confident, systematic belief. That is consistent with either a key error or a strong trap distractor. Of the roughly 74 unanimous-wrong items, Epoch-style base rates (about 1/3 of the hardest-missed items invalid) would suggest about 15–35 real key or ambiguity errors. This is an extrapolation and must be checked by audit.
- **Audit protocol:**
  1. Check against the official INEP and university answer keys, including annulled questions; ENEM publishes annulments.
  2. Get a second opinion from a different model family, such as a frontier API model. Items where a strong independent model agrees with Qwen's letter are top suspects.
  3. Send the remaining items to human expert review.
  4. Run the same audit on val, test and test_clean. Key errors in the eval sets cap measurable accuracy (around 0.84 may be near the ceiling of clean items) and compress real differences.
- **Effect on GRPO.** For an all-wrong question with binary rewards, every rollout gets reward 0, so the group advantage is 0 and there is no gradient.
  - Mis-keyed items the model is confidently "wrong" on are therefore mostly wasted compute, not active harm.
  - The harm comes from mis-keyed items where the model occasionally samples the wrong "official" letter: those rollouts get rewarded and push the model away from the correct answer.
  - Filtering zero-variance prompts (as in DAPO-style dynamic sampling) already removes the first group from the gradient. Dropping or fixing the flagged items is still the safe default.
- **Reporting.** Report eval accuracy both on the full set and on the audited "clean" subset, as MMLU-Redux and the platinum benchmarks do. Rankings can change, as the MMLU-Redux Virology example shows.
- **Fantastic Bugs at this scale.** The project has only 2 to a few models, so the "Fantastic Bugs" IRT signals will be weak; the authors recommend 60–80 models. A cheap proxy is the item-total correlation across the 17 checkpoints, the base model and other open models (Qwen, Llama, Gemma, Sabiá). Items that better checkpoints get *more* wrong are suspicious.

### Gaps
- I found no study of answer-key error rates specifically in ENEM, FUVEST or UNICAMP. Official annulments exist, but I did not quantify them.
- I found no paper on how multiple-choice key errors (as opposed to verifier false negatives) specifically affect GRPO.

## 5. Contamination detection for exam benchmarks, and the value of post-cutoff test sets

### Takeaway
Exam questions from before the cutoff (ENEM 2020–24) are very likely to be in Qwen3's pretraining web data. Detection methods (n-gram overlap, TS-Guessing, Min-K%) are unreliable and often disagree. A post-cutoff set like test_clean (2027 exams) is the strongest control, but at N=82 it can only detect gaps of about 7–10 points. A contamination check should compare base-model accuracy and memorisation signals on pre- vs post-cutoff items.

### Cited Findings
- Wu et al. (arXiv 2507.10532; AAAI 2026) ran a partial-prompt test:
  - Given the first 60% of each MATH-500 problem, Qwen2.5-Math-7B reproduced the remaining 40% exactly in 54.6% of cases and answered 53.6% correctly. Llama3.1-8B scored 3.8% and 2.4%.
  - On the post-release LiveMathBench (202505), Qwen's exact-completion rate was 0.0% and its partial-prompt accuracy 2.0%.
  - The authors recommend uncontaminated benchmarks and testing several model families before drawing conclusions about RL methods.
  — [arXiv 2507.10532v3](https://arxiv.org/html/2507.10532v3)
- The Ravaut et al. survey (TMLR, Jul 2025) covers more than 50 contamination-detection methods. It classifies TS-Guessing as a memorisation method (mask a wrong option and ask the model to fill it in) and Min-K% Prob as a confidence method (K=20 by default). — [arXiv 2404.00699](https://arxiv.org/html/2404.00699v5)
- A COLING 2025 evaluation of five detection approaches found that they all have limitations and do not agree consistently on newer benchmarks. A related 2025 paper questions contamination-mitigation strategies. — [COLING 2025](https://aclanthology.org/2025.coling-main.338.pdf); [arXiv 2503.16402](https://arxiv.org/pdf/2503.16402)
- A 2026 study on contamination in Brazilian Portuguese benchmarks (TS-Guessing plus 50-character n-gram overlap) found consistent evidence of contamination, and models with stronger memorisation scored artificially higher. — [arXiv 2602.06631](https://arxiv.org/abs/2602.06631)
- BLUEX Revisited (arXiv 2508.21294, Aug 2025) extends the Unicamp/USP entrance-exam benchmark with 2024–2025 exams, specifically to support contamination studies. — [arXiv 2508.21294](https://arxiv.org/html/2508.21294v1)
- Hochlehnert et al. observe RL models dropping sharply from AIME'24 to the newer AIME'25, which they read as overfitting or contamination. — [arXiv 2504.07086](https://arxiv.org/html/2504.07086v2)
- Spurious-reward gains on Qwen are disputed as a possible contamination artefact (Wu et al.), which shows why a clean post-cutoff set matters for RLVR claims. — [arXiv 2507.10532](https://arxiv.org/abs/2507.10532)

### Inferences
- **Cheap contamination checks to run:**
  1. Run Wu-style prefix completion on the base model: feed the first 50–60% of the question stem and measure ROUGE-L or exact match of the continuation on val, test and test_clean.
  2. Run TS-Guessing: mask one distractor and see whether the model reproduces it verbatim.
  3. Compare the base model's accuracy across exam years, controlling for difficulty with INEP's published IRT parameters for ENEM where available.

  If prefix completion is far above zero on ENEM 2020–24 and near zero on the 2027 items, the pre-cutoff results partly measure recall.
- **What test_clean can and cannot show.** It is the only set where RL-induced reasoning gains and memorisation effects can be told apart. With N=82, though, it can only rule out effects of about ±7–10 points.
  - **Action:** grow it with every post-cutoff exam available (other 2026–27 vestibulares, ENEM 2026 if it is after the cutoff), aiming for 300 or more questions.
  - Report test_clean results as CIs, not as significant or non-significant.
  - Note that FUVEST and UNICAMP differ in distribution from ENEM (style, discursive vs objective, difficulty), so a gap between test and test_clean mixes contamination with domain shift. Compare the base model's own accuracy on both before attributing anything to RL.
- If val and test are contaminated, the base model may already be near a memorisation ceiling there, which would partly explain why GRPO gains look small on saturated data.

### Gaps
- I found no study that measures Qwen3 contamination on ENEM specifically.
- I found no published validation of TS-Guessing or Min-K% on Portuguese multiple-choice exams with 5 options.
- I did not confirm Qwen3's exact pretraining data cutoff from a primary source in this session.
