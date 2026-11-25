# RL on Portuguese MCQ exams: reasoning-language control, MCQ-RLVR design, and ENEM/BLUEX state of the art

Context for the reader: GRPO + LoRA on Qwen3-14B (thinking mode), 1,593 ENEM/vestibular humanities+languages MCQs. Base acc 0.834 val / 0.925 test (possibly contaminated) / 0.883 test_clean (FUVEST/UNICAMP 2027). Reasoning ~100% English; +0.1 Portuguese-reasoning bonus fired 0.02% of the time. No RL variant improved accuracy. Notes gathered 2026-11-25. Most sources are 2025–2026 arXiv preprints, not yet independently replicated.

## Q1. Language of thought: can we control the reasoning language, and does reasoning in Portuguese help or hurt?

### Takeaway
Across every study found, forcing reasoning into a non-English language costs accuracy unless the model is first given target-language reasoning ability (cold-start SFT on correct, language-consistent traces) and then trained with a *hard* language gate. Accuracy-only GRPO actively drives reasoning toward English. No study found shows that reasoning in the target language *improves* accuracy on target-language questions; the best results only shrink the gap. Portuguese is a relatively high-resource language, so the cost is probably smaller than for Thai or Telugu, but no study measures it directly on Portuguese exam MCQs.

### Cited Findings
**Prompt or prefix forcing (no training)**
- "When Models Reason in Your Language" (Qi, Chen, Xiong, Fernández, Bitterman, Bisazza; arXiv 2505.22888, v2 1 Oct 2025). Models tested: R1-Distill 1.5B–32B and Skywork-OR1 7B/32B, on XReasoning (AIME, GPQA, MGSM in 11 languages; **Portuguese not included**). When asked to think in a given language, the models often fall back to English or produce fragmented traces — [arXiv](https://arxiv.org/html/2505.22888)
- Their "prompt hacking" appends a prefix after `<think>` (for example "By request, I will start thinking in {language}"). It raises language matching sharply but costs accuracy. R1-Distill-32B on AIME: matching 46.3%→97.9%, accuracy 25.5%→17.0%. On GPQA: matching 42.3%→96.6%, accuracy 40.3%→33.4%. The drops are smaller for bigger models and roughly flat on the easier MGSM — [arXiv](https://arxiv.org/html/2505.22888)
- Post-training R1-Distill-7B on only 100 translated LIMO traces pushed matching to about 100% (Thai, Telugu) and about 80% (Japanese), but accuracy fell on every dataset. Going to 250 examples did not reliably help. Merging the base model with the fine-tuned model recovers some accuracy, for example GPQA 21.6% (merged) vs 27.4% (base) vs 9.3% (250-SFT) — [arXiv](https://arxiv.org/html/2505.22888)

**RL with language rewards**
- DeepSeek-R1 (Jan 2025) added a language-consistency reward during RL, computed as the proportion of target-language words in the CoT, to fix language mixing. Its ablation reports a slight performance degradation in exchange for readability — [DeepSeek-R1 paper](https://arxiv.org/abs/2501.12948)
- "Think Natively" / **M-Thinker** (Zhang, Liang, Meng et al., Beijing Jiaotong + Tencent WeChat AI; arXiv 2510.07300, v2 14 Oct 2025). **Portuguese is one of the 5 training languages** (with ja, ko, fr, th). Their recipe:
  - (1) Cold-start SFT on about 20K DeepSeek-R1-0528 traces, kept only if language-consistent **and** correct.
  - (2) GRPO with a **hard** language-consistency (LC) reward: 0 if thinking and answer are both fully in the input language (checked with langdetect), −1 otherwise.
  - (3) A Cross-lingual Thinking Alignment reward: an LLM judge scores how well the non-English trace matches the model's own English trace, combined as acc × (1+CTA) and applied only when the format and LC checks pass.
  - (4) Rejection sampling plus 2 iterations.
  
  Model: R1-Distill-Qwen-7B. MMATH LC&Acc averaged over 10 languages went from 17.99 to 62.24, beating DeepSeek-R1-0528 (46.93). In-domain LC is about 99% — [arXiv](https://arxiv.org/html/2510.07300v2)
- In the same paper, accuracy-only GRPO ("Naive-RL") gets the best raw accuracy but **0.0 language consistency** (it collapses to English). A soft bonus of +0.1 for LC alongside 0.9 for correctness (SLC-RL, which is **essentially the setup used in our run**) still fails to hold the language, especially at small scale. Prompt-control baselines give only minor gains and depend on how well the model follows instructions — [arXiv](https://arxiv.org/html/2510.07300v2)
- "When Verifiable Rewards Switch the Language: Cross-lingual Collapse in CoT" (Park et al., NAVER Cloud/KAIST; arXiv 2506.05850, v3 Feb 2026):
  - GRPO amplifies pre-training language imbalance within a few hundred updates, and the trace drifts to English as accuracy rises. The drift is worse with long-CoT, harder tasks and high-entropy decoding, and it also appears outside math (Korean Global-MMLU-Lite target-word ratio fell to 23.4%).
  - With an LC reward (Llama-3.2-3B, Ukrainian GSM8K), accuracy went from 70.9% (vanilla) to 62.1–63.8% while the target-word ratio went from 0.3% to 82–88%.
  - Collapse looked hard to reverse with a second GRPO round, though that evidence comes from a single model.
  - Recommendations: constrained or multi-objective RL (Lagrangian), multilingual training, and lower temperature (which also costs accuracy) — [arXiv](https://arxiv.org/html/2506.05850)
- "GRPO Beyond English" (Dobler et al.; arXiv 2608.13698, Aug 2026): a large study across many base models and languages.
  - Training to reason in the native language "often leaves only a small gap" vs English reasoning.
  - There is strong cross-lingual transfer.
  - Some model and language combinations show severe out-of-domain regressions — [arXiv abs](https://arxiv.org/abs/2608.13698)
  - A search-engine summary reported a 6.6 pp English advantage in the multilingual setting. **I could not verify this number in the paper** (the PDF did not parse) — [search result PDF](https://arxiv.org/pdf/2608.13698)
- "LANG: RL for Multilingual Reasoning with Language-Adaptive Hint Guidance" (arXiv 2605.22567, 2026): strict consistency objectives make correct and consistent rollouts extremely scarce, which worsens reward sparsity, so the authors inject multilingual hints. This is the same failure mode as our 0.02% firing rate — [arXiv](https://arxiv.org/pdf/2605.22567)
- "Learn Globally, Speak Locally" (Hwang et al.; arXiv 2507.05418, Jul 2025): introduces the GeoFact-X factual-reasoning benchmark (en, hi, ja, sw, th) and BRIDGE/M2A, which combines SFT with test-time RL using a language-consistency reward. The authors report improved reasoning fidelity. The v1/v2 method names differ — [arXiv](https://arxiv.org/abs/2507.05418)
- Portuguese-native reasoning exists in small models. Tucano2-qwen-3.7B-Think is reported to produce its CoT entirely in Portuguese and to reach the top Knowledge & Reasoning score among the reasoning models compared, after SFT on Portuguese CoT data (Polygl0t/gigaverbo-v2-sft) plus preference data — [Tucano 2 arXiv 2603.03543](https://arxiv.org/html/2603.03543v1)

### Inferences
- Our +0.1 soft bonus is the documented failing configuration (M-Thinker's SLC-RL). If Portuguese reasoning is a real goal, the evidence favors this order: (a) cold-start SFT on Qwen3-14B's *own* correct traces regenerated in Portuguese, or on traces from a stronger model filtered for correctness and language; (b) a hard gate (reward = 0 or negative if the trace is not in pt), applied only after the base rate is well above zero; (c) optionally a forced prefix in `<think>` during rollouts so that the policy samples Portuguese.
- Expect an accuracy cost, roughly a few points for a 14B model on a high-resource language. Qi et al. show 7–8 pt drops at 32B on hard tasks, but MGSM (easier) was flat. Our humanities questions are knowledge-heavy rather than long-chain math, so the cost may be closer to the MGSM end. This needs testing.
- Treat the language of reasoning as a separate objective from accuracy. No source suggests it will *raise* ENEM accuracy. Its value is interpretability and product fit.
- A cheap diagnostic before any training: run base Qwen3-14B with a Portuguese `<think>` prefix on val and measure the accuracy delta per area. This quantifies the trade-off directly on our data.

### Gaps
- I found no study measuring Portuguese vs English reasoning accuracy on Portuguese exam MCQs (ENEM/BLUEX). M-Thinker includes pt, but only for math.
- I found no reliable source on Qwen3's own multilingual-thinking behavior or controls. I did not verify the Qwen3 report.
- The 6.6 pp figure from GRPO Beyond English is unverified.

## Q2. Making a rare behavior learnable by RL

### Takeaway
RL can only reinforce behaviors that appear in rollouts. Every successful recipe found first raises the base rate (cold-start SFT, forced prefix or hints) and only then applies the language reward. A bonus on a behavior with a ~0% base rate yields no gradient.

### Cited Findings
- M-Thinker's cold-start SFT is used explicitly so that RL starts from a model that produces valid (language-consistent and correct) samples. Cold-start SFT alone improves over the base model but trails SFT followed by RL — [arXiv 2510.07300](https://arxiv.org/html/2510.07300v2)
- LANG attributes failure under strict language objectives to scarce successful trajectories (reward sparsity) and addresses it with language-adaptive hints — [arXiv 2605.22567](https://arxiv.org/pdf/2605.22567)
- A prefix injected after `<think>` raises target-language matching to about 97% for 32B models without any training — [arXiv 2505.22888](https://arxiv.org/html/2505.22888)
- 100 SFT examples are enough to switch the thinking language almost completely, which shows the behavior is cheap to instill (at an accuracy cost) — [arXiv 2505.22888](https://arxiv.org/html/2505.22888)
- DeepSeek-R1 used a cold-start SFT on readable long-CoT data before RL partly to fix language mixing and readability, alongside the LC reward — [DeepSeek-R1](https://arxiv.org/abs/2501.12948)

### Inferences
- Options, in order of cost:
  - (1) Put a forced prefix such as `<think>\nVamos pensar em português.` in rollout prompts. This is an off-policy-ish trick, but with GRPO the prefix tokens are just prompt context, so the trained policy learns conditional on the prefix. At eval time, either keep the prefix or check whether the behavior persists without it.
  - (2) A Portuguese system instruction plus a hard gate.
  - (3) Cold-start SFT (a few hundred to thousands of correct pt traces generated by the model itself with the prefix and filtered by correctness), then GRPO with the LC gate.
  - (4) Merge the SFT LoRA with base weights to recover accuracy (Qi et al.).
- Monitor the LC firing rate. Only switch from bonus to gate once it is above ~20–30% of rollouts, so that groups contain variance.

### Gaps
- I found no direct ablation comparing prefix-forcing during RL rollouts with cold-start SFT on the same model.

## Q3. RL on multiple-choice: guessing, format conversion, and whether RLVR helps knowledge-heavy domains

### Takeaway
MCQ rewards are noisy: correct guesses (about 20–25% chance) and elimination of weak distractors reward wrong reasoning. Proposed fixes are open-ended conversion, more and stronger distractors, matching option counts between train and test, and filtering. Gains reported for RLVR on knowledge-heavy MCQ are small, typically 1–3 points in-domain with somewhat larger OOD gains. This is consistent with our null result at a high baseline (0.83–0.93).

### Cited Findings
- "Rethinking MCQs for RLVR: Distractor Design" (Guo et al., Fudan/Shanghai AI Lab; arXiv 2603.12826, Mar 2026; ACL Findings 2026):
  - MCQs invite reward hacking through guessing and elimination, and open-ended conversion discards the contrastive signal of distractors.
  - Matching option counts between train and test matters most.
  - Expanding 2-way questions to 10-way with self-generated distractors gave +3.7 (Llama-3.1-8B) and +4.0 (Qwen2-7B) on 10-way MMLU-Pro.
  - The spurious-reward rate (correct answer with wrong reasoning, judged by DeepSeek-V3.1 plus humans) fell from 0.241 to 0.095 going from 2-way to 10-way, and from 0.260 to 0.110 with curated distractors.
  - **Iterative Distractor Curation (IDC)**: the model generates distractors, keeps those that empirically attract its wrong answers, and dedups near-copies of the correct answer. It costs under 10% extra pipeline time.
  - Medical results: Qwen2-7B base 39.39 → RLVR on original MCQs 40.89 → IDC 42.62. Llama 48.63 → 49.45 → 51.90.
  - [arXiv](https://arxiv.org/html/2603.12826), [ACL Anthology](https://aclanthology.org/2026.findings-acl.1003/)
- The FEVO finance paper converted single- and multiple-choice questions to open-ended form because the small answer space makes guessing likely — [arXiv 2507.06057](https://arxiv.org/pdf/2507.06057)
- VMR-RLVR goes the other way, reformulating open-ended data as verifiable MCQs to extend RLVR to new domains — [arXiv 2511.02463](https://arxiv.org/pdf/2511.02463)
- "Same Answer, New Box" (arXiv 2610.20639, 2026) asks how much of RLVR's out-of-domain gain is answer *format*. It warns that MMLU-Pro and GPQA gains are often reported without specifying how answers were scored. I only saw the snippet — [arXiv](https://arxiv.org/pdf/2610.20639)
- Med-RLVR (3B base, medical MCQ; arXiv 2502.19655, Feb 2025): roughly matches SFT in-distribution and gains about 8 points OOD. Its reasoning traces are shorter than in math or code, which the authors attribute to lower reasoning demand — [arXiv](https://arxiv.org/pdf/2502.19655)
- "Knowledge or Reasoning?" (arXiv 2506.02126, 2025): in medicine, RL raises a knowledge index, while challenging medical tasks depend more on domain knowledge than math does. RL improves reasoning scores in both domains, and SFT hurt reasoning — [arXiv](https://arxiv.org/pdf/2506.02126)
- Rubrics as Rewards (arXiv 2507.17746): up to 7% relative gain on GPQA-Diamond over LLM-judge baselines, an alternative for non-verifiable answers — [arXiv](https://arxiv.org/html/2507.17746v2)
- Knowledge-to-Verification (arXiv 2605.18261) tests RLVR in agriculture, law and medicine. I did not retrieve its results — [arXiv](https://arxiv.org/pdf/2605.18261)

### Inferences
- With 5-option ENEM and 4–5-option vestibular questions, about 20% of positive rewards on hard items may be lucky guesses. Remedies to consider:
  - (a) Shuffle options per rollout and require consistency, for example by rewarding only if the answer is correct under 2 permutations.
  - (b) IDC-style option expansion (5 → 8–10) using Qwen3-14B's own distractors.
  - (c) An option-free variant: show the stem, ask for the answer content, and verify it with a judge or string match against the correct option text.
- At 0.83–0.93 baseline accuracy, most GRPO groups have all rollouts correct, which gives zero advantage. The useful signal is in the roughly 10–17% of items with errors, and many of those are ambiguous or rely on figures. Expect small gains at best. Literature effect sizes are about 1–3 pts in-domain.
- The literature suggests that knowledge-heavy MCQ gains come mostly from better use of existing knowledge plus format, not from new knowledge. RL cannot inject missing facts, such as specific literary works in "linguagens".

### Gaps
- I found no source on option-shuffling consistency rewards specifically.
- I found no RLVR results for legal or humanities MCQs (I did not retrieve the K2V law numbers).
- Med-R1 (the VLM) numbers were not retrieved.

## Q4. State of the art on ENEM/BLUEX, RL/fine-tuning on Brazilian exams, Portuguese training data

### Takeaway
Frontier models score in the high 80s to low 90s on ENEM. On BLUEX, the best text-only scores are about 0.85 on questions without images. Qwen2.5-14B is the strongest small open model at about 0.745. Qwen3-14B-thinking at 0.83–0.93 is therefore already near the frontier, so further gains are inherently small. I found no peer-reviewed paper doing RL (GRPO) on ENEM.

### Cited Findings
- Sabiá-3 Technical Report (Maritaca AI; arXiv 2410.12049, Oct 2024): Sabiá-3 scored 87.7% ENEM and 86.2% BLUEX vs GPT-4o 87.2% and 88.7%, with comparable accuracy across 93 Brazilian exams. GPT-4o led on medicine exams, and Sabiá-3 did well on CPNU — [arXiv](https://arxiv.org/html/2410.12049v2)
- BLUEX Revisited (Santos, Bonás, Almeida, UNICAMP/Maritaca; arXiv 2508.21294, 29 Aug 2025):
  - Adds the 2024–2025 exams and GPT-4o Portuguese captions, giving 1,422 usable questions and raising text-only accessibility by more than 40%.
  - Accuracy on questions without images: Sabiá-3 0.852, DeepSeek-V3 0.841, Llama-4-Maverick 0.820, GPT-4o 0.807, Qwen2.5-72B 0.796, Qwen2.5-14B 0.745, Llama-3.1-8B 0.595.
  - GPT-4o was best on questions with images.
  - [arXiv](https://arxiv.org/html/2508.21294)
- piresramon/gpt-4-enem (GitHub, not peer-reviewed): ENEM 2024 3-shot, GPT-4o 79.33 with no images vs 93.85 with captions + CoT; Sabiá-3 79.89 vs 90.50 — [GitHub](https://github.com/piresramon/gpt-4-enem)
- Original BLUEX benchmark (UNICAMP + USP exams; arXiv 2307.05410, 2023) — [arXiv](https://arxiv.org/pdf/2307.05410)
- An ENEM item-difficulty study benchmarks ten LLMs against official IRT parameters for 1,031 ENEM 2017–2022 items. This could be useful for difficulty-based curricula and filtering — [ResearchGate](https://www.researchgate.net/publication/400584261_Estimating_Exam_Item_Difficulty_with_LLMs_A_Benchmark_on_Brazil's_ENEM_Corpus)
- A GitHub project (lumi4b_lora, not peer-reviewed) trains a small model to reason in Portuguese with PEFT, followed by a GRPO-family stage. It evaluates on GSM8K-PT, MMLU-ProX-PT, ENEM, BLUEX and OAB, and the authors say they had not met their success criterion. This was the only ENEM+GRPO work found — [GitHub](https://github.com/Pires-De-Andrade/lumi4b_lora)
- Portuguese training resources:
  - Tucano 2 (Mar 2026) released GigaVerbo-v2 SFT with CoT (Polygl0t/gigaverbo-v2-sft) and a preference set (Polygl0t/gigaverbo-v2-preferences) — [arXiv 2603.03543](https://arxiv.org/html/2603.03543v1)
  - ClassiCC-PT corpus work (arXiv 2509.08824) — [arXiv](https://arxiv.org/pdf/2509.08824)

### Inferences
- Given a near-frontier baseline, "no improvement" is a plausible ceiling effect rather than a bug.
- More informative next experiments:
  - (a) Restrict RL to items the base model gets wrong at least sometimes (pass@k mixed), using difficulty filtering.
  - (b) Enlarge the hard pool with BLUEX (UNICAMP/USP 2018–2025 captions released) and ENEM 2009–2019, deduplicated against eval.
  - (c) Evaluate on BLUEX 2025 as an extra clean set.

### Gaps
- No published ENEM/BLUEX accuracy for Qwen3 (any size) was found.
- No Sabiá-4 information was found.
- Poeta was not found.
- OAB-Bench details were not retrieved.
- eduagarcia's Open PT LLM Leaderboard was not checked.

## Q5. Images in text-only training, and ENEM contamination

### Takeaway
Text captions measurably help text-only models (about +10 pts on image questions with context captions in BLUEX Revisited), and question-aware captions are about half the length of blind ones with similar accuracy. Contamination of ENEM in pretraining corpora is documented (LREC 2026). Post-cutoff exams (FUVEST/UNICAMP 2027, BLUEX 2025) are the right clean evaluation.

### Cited Findings
- BLUEX Revisited compares blind captions (image only) with context captions (image + question). Most models gained at least 10 pts on image-alternative questions with context captions, and larger models benefited more. Blind and context captions performed broadly the same overall, while context captions were about half the length — [arXiv 2508.21294](https://arxiv.org/html/2508.21294)
- GPT-4o on ENEM 2024 rose from 79.33 without images to 93.85 with captions + CoT — [GitHub piresramon/gpt-4-enem](https://github.com/piresramon/gpt-4-enem)
- "Benchmark Data Contamination in Underrepresented Languages: Brazilian Data" (Vilar, Maia, Brunet, Morais, Marinho; LREC 2026, pp. 4765–4777):
  - Uses TS-Guessing plus 50-character n-gram overlap on BLUEX, ENEM Challenge, OAB Exams and HealthQA-BR, and finds consistent evidence of contamination.
  - Models with stronger memorization and retrieval achieve artificially inflated scores — [ACL Anthology](https://aclanthology.org/2026.lrec-1.374/), [PDF](https://aclanthology.org/2026.lrec-1.374.pdf)
  - Secondary summary (not verified in the full text): ENEM Challenge and OAB items were found in corpora, and multilingual models showed stronger memorization than small Portuguese-specialized ones — [LREC page](https://lrec.elra.info/lrec2026-main-374)
- BLUEX Revisited argues that 2025 exams are probably unseen, but runs no formal contamination test — [arXiv](https://arxiv.org/html/2508.21294)

### Inferences
- Our test (0.925) > test_clean (0.883) > val (0.834) gap is consistent with contamination of ENEM 2022–24, though val being lower than test_clean suggests that difficulty differences matter too.
- Training data drawn from older ENEM editions is likely memorized as well, so RL on it may reward recall rather than reasoning. This is another reason for small RL gains.
- For figure questions, prefer question-aware captions, and consider filtering out items whose answer depends on visual detail the caption may omit. Those items make the reward noisy.

### Gaps
- Per-model contamination numbers (for example for Qwen) from the LREC paper were not retrieved.
- I found no study on training (rather than evaluating) with captioned figures.
