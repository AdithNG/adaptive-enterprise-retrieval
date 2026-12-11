# John-Final ablation plan: search, gate, citation checker

Goal: show what each of the three parts contributes to the **whole pipeline**
(answers, refusals, correctness, latency, tokens), not just to its own metric.
Companion to [the report draft](John-Final_report_draft.md).

## 0. What the midterm already covered

| Midterm work | What it ablated | Scope | Result |
| --- | --- | --- | --- |
| Retrieval baseline (`midterm-presentation` branch, `docs/MIDTERM.md`) | nothing, one dense MiniLM run | 100 questions, retrieval only, 120-word chunks | Hit@5 0.844, MRR 0.670; semantic questions weakest (Hit@5 0.64) |
| Ty's optimization suite (`feat-retrieval-optimizations`, `experiments/optimizations/`) | **search only**: Python cosine vs FAISS flat / HNSW / IVF-PQ, BM25 vs BM25S, hybrid, reranker, gated reranker, query2doc, LameR variants, combinations; 20 repeats | 62 dev questions, retrieval only, Llama 3.2 3B expander | Hybrid nDCG@5 80.7% → 84.6% and 190.6 → 34.5 ms; selective hybrid + LameR best (85.5%) but 592 ms |

Since then (Nov): chunk size 120 vs 240 words, and Llama-gated vs always-on LameR
(69 questions). **Never ablated:** the gate inside the full pipeline, and the
citation checker at all. Everything at the midterm was retrieval-only, so none
of it shows the effect on answers. The final report fills that gap.

## 1. Ground rules (so the results are credible)

- **Full system** = hybrid search + disagreement gate (expander E) + quote
  checker v5 (strict whole-token quotes plus two repairs) + one citation retry
  (`--citation-retry`). Each ablation changes one part only.
- **Code version:** run everything from `main` at or after 77b266c (PR #6). Check
  that each `per_question.jsonl` records `checker_version: whole-token-quotes-v5`
  and `prompt_version: midterm-v3-retry-format`, and that `summary.json`
  records the commit.
- Same John-Final corpus/index (4,952 chunks), generator (Qwen3-4B, temperature
  0), prompt, top-k 5, 4,096-token budget, machine (M4 Pro).
- **Design and predictions are written down before running** (this file). We
  report the result whichever way it goes. A part that doesn't help is still a
  finding: "the gate doesn't help on dev" is reportable; tuning until it
  does would invalidate the test run.
- Dev (310) for all ablations. Test (90) runs once, at the end, for the full system
  and the 2–3 ablations that matter most (§6).
- Paired comparison on the same questions; 95% CI from the grouped bootstrap
  already in `answer_evaluation.py` (2,000 replicates).
- Correctness graded the same way for every arm, by the same grader, without
  seeing which arm produced the answer (`answer_review.py` already hides it).

**Prerequisites**
1. ✅ **Expander E = Qwen3-4B** (`--expander mlx`, the default on `main` since
   c678783; temperature 0.3, seeds 42/43, same as Llama). Qwen-gated dev runs on
   `main` @ 77b266c, retry on: RAG `results/rag_eval_adaptive_dev_20261210-040426`,
   retrieval `results/retrieval_eval_adaptive_dev_20261210-060430` (8 repeats).
   Same 123 gate firings as Llama; on the 187 non-firing questions output is
   byte-identical to hybrid. Versus hybrid + retry (20261210-003341):

   | Gate expander | Answered | Gained / lost vs hybrid | nDCG@5 | Hit@1 | Semantic answered | Mean latency |
   | --- | --- | --- | --- | --- | --- | --- |
   | none (hybrid) | 203 | — | 0.876 | 0.818 | 46/70 | 7.17 s |
   | Llama 3.2 3B | 203 | 13 / 13 | not run | not run | 42/70 | 7.08 s* |
   | **Qwen3-4B** | **213** | **16 / 6** | **0.895** | **0.863** | **50/70** | 8.25 s |

   \*Llama run from Nov 29, not back to back. Sign test on 16 vs 6: p ≈ 0.05.
   Only 4 of the 10 extra answers cite the gold document, so grade correctness
   before claiming a gain. Llama-gated is now an ablation row (B2-Llama).
2. ✅ **Checker v5 + citation retry are on `main` (done 2026-12-09).** Before,
   `main` (a1a27c2) had checker v2 and no retry, while every John-Final RAG run
   from Nov 29 on used v5 and the retry prompt from uncommitted code kept only in
   `stash@{0}`. That code is now commit 849553b, merged into `main` as 77b266c
   ([PR #6](https://github.com/AdithNG/adaptive-enterprise-retrieval/pull/6);
   118 tests and 6 CI checks pass). Rerunning hybrid + retry on dev
   (`results/rag_eval_hybrid_dev_20261210-003341`) matched the Dec 1 run on all
   310 questions: same passages, raw generations, citations and outcomes. So the
   existing v5 dev runs count as reproducible from `main` and need no rerun.
   Latency did not repeat (mean 7.17 s vs 6.34 s): compare latency only between
   runs made back to back.

## 2. Part A: search

**Hypothesis H1.** Fusing keyword and dense search puts the right document in
the prompt more often, which turns into more correct answers, at ~1 ms extra.

| Arm | Status |
| --- | --- |
| A1 Dense only (`cosine`) | retrieval ✅ dev, val; RAG ✅ dev (no retry), ✅ val (retry); dev with retry 🔲 |
| A2 Keyword only (`bm25`) | retrieval ✅ dev, val; RAG ✅ val (retry); **dev RAG 🔲** |
| A3 Hybrid RRF (`hybrid`) | retrieval ✅ dev, val; RAG ✅ dev (with and without retry), ✅ val (retry), graded on val |

**Result so far (val, answer runs with retry):** answered dense 60 / keyword 62 / hybrid 66 of 89;
none of the paired differences is significant (dense vs hybrid 7 / 13, p = 0.26). Search: hybrid >
keyword > dense on both splits (nDCG@5 val 0.902 / 0.877 / 0.845); hybrid − keyword not significant
on val. Better search mostly removes "insufficient evidence" refusals (23 → 17 → 13).

Optional sensitivity runs, retrieval-only, minutes each: top-k 3 / 5 / 10 (RAG
for k = 10 too, because more passages cost generation time), RRF k 10 / 60, candidate
depth 20 / 50. Chunk size is already done (Nov).

**Measures:** nDCG@5, Recall@5, Hit@1 → gold in prompt → answer rate, false
refusals, **correct answers**, latency, tokens. Break down by question type
(semantic, completeness).

**Prediction:** hybrid > BM25 > dense on gold-in-prompt and on correct answers;
latency is the same within ~50 ms because generation dominates (~5.5 s).

**Figure:** a "retrieval → answer" funnel per arm: gold retrieved → gold in
prompt → answered → correct.

## 3. Part B: gate

**Hypothesis H2.** Disagreement between keyword and dense search marks the
questions where a second search helps, so a gated second search gets most of the
benefit of always searching twice at about 40% of the cost.

Key idea: **simulate every gate offline.** Generation is greedy (temperature 0),
so for any question the gated system's answer equals the hybrid answer when the
gate is off and the always-expand answer when it is on. With two full RAG runs
(A3 hybrid and B-always), any gate policy is a per-question choice between
them, and needs no new generation.

| Arm | Fires on | Runs needed |
| --- | --- | --- |
| B0 Never expand (= A3 hybrid) | 0% | ✅ |
| B1 **Always expand** (`hybrid_lamer`) | 100% | ✅ retrieval dev, val; RAG dev, val |
| B2 **Disagreement gate** (`adaptive`) | ~40% | ✅ retrieval dev (Qwen), val; RAG dev (Qwen, Llama), val (Qwen, graded) |
| B3 Random gate, same rate as B2 (average of 1,000 draws) | ~40% | ✅ offline: dev retrieval and answers, val retrieval |
| B4 Inverse gate (fires when the two searches agree) | ~60% | ✅ offline: dev (208 answered, nDCG@5 0.878), val (= hybrid) |
| B5 Oracle gate (expand only where it changes wrong → right) | upper bound | ✅ answer-count oracle on dev (232 answered); correctness oracle needs grading |
| B6 Score-margin gate (Ty's `gate_margin` 0.05), optional | varies | offline if trace has scores |

**Consistency check first:** the simulated B2 must match the real `adaptive` run
question-for-question (passages and answers). If it doesn't, report the mismatch
rate and use only real runs.

**Measures:** correct answers, latency, tokens, gate rate. Plus a 2×2 table for
gate decisions: (gate fired?) × (did expanding change wrong → right / right →
wrong / nothing?).

**Result (dev + val):** the consistency check passed (simulated B2 = real run: 213 answered
on dev; gated = always-expand on every fired question, 123/123 dev and 40/40 val). B2 keeps
88% (dev) / 100% (val) of B1's nDCG@5 gain at ~40–44% of its expansion calls, and beats every
random gate on dev retrieval (1,000/1,000) and 98.6% on val. Answers: dev B0 203 / B2 213 /
B1 218; val B0 66 / B2 62 / B1 64 of 89; correct on val B0 51 vs B2 49 (−2.2 pts [−7.7, +3.3]).
The gate selects the right questions for search, but the search gain does not carry into
answers on val.

**Prediction:** B2 beats B3 at the same rate (the signal is informative), and B2
approaches B1's quality at ~40% of its expansion cost. **Risk (reduced):** with
Llama expansion the gated run equals hybrid (13 gained, 13 lost), so no gate could
show value. With Qwen (E) it gains +10 answers, so there is now a benefit to
select; B1 (Qwen) and B3 decide whether the gate is what selects it. If B1 ≈ B0
anyway, the oracle gate B5 shows the ceiling.

**Figure:** cost-vs-quality plot (x = mean latency or tokens, y = correct
answers) with points B0, B1, B2, B3 (with spread), B5. The gate should sit
above the random-gate cloud.

## 4. Part C: citation checker

**Hypothesis H4.** The checker trades a few false refusals for fewer wrong
answers: answers it rejects are much more often wrong than answers it accepts,
and with it the system answers nothing it can't support.

Key idea: **replay the checker offline.** Every trace saves `raw_generation`, so
each checker variant can be re-applied to the same 310 outputs (A3 hybrid run,
and B2) at no generation cost.

| Arm | Accepts an answer when… | Runs |
| --- | --- | --- |
| C0 No check | the model said `answer` (strip citations if broken) | offline |
| C1 Format only | valid JSON + 1–4 citations with known source IDs | offline |
| C2 Lenient quotes (v1: substring / formatting-tolerant) | quotes roughly match | offline (v1 code in history) |
| C3 Strict quotes v2, no repairs | whole-token quote match + inline markers | offline (v2 code at a1a27c2) |
| C4 Checker v5 | as C3, plus quote repairs: `...` splices split into pieces; a quote found in exactly one other source is relabeled | ✅ hybrid, cosine (no-retry runs) |
| C5 **v5 + one citation retry (current, Full)** | as C4, plus one quotes-only retry | ✅ hybrid, adaptive |
| C6 v5 + NLI ≥ 0.8, optional | quotes also entail the claims | offline with `nli.py` |

C3 vs C4 isolates the quote repairs; C4 vs C5 isolates the retry (43 retries on
hybrid dev, 13 answers recovered).

**Extra stress test (bigger "should refuse" set):** dev has only 18 unanswerable
questions. Use the existing `ablate` command to remove the gold document for ~50
answerable dev questions with distinct gold documents (one ablated index without
all ~50 documents) and re-ask them (~6 min of generation). The correct behaviour
is to refuse. Compare C0 vs C5 on how often each answers anyway. (Check that no
other document still contains the answer; drop those.)

**Measures:** answer rate; **precision** = correct ÷ answered; correct answers
overall; wrong answers served; false refusals; refusal on unanswerable and on
gold-removed questions. Main figure: precision vs answer rate per arm.

**Grading needed:** only the answers that change status. Answers C5 rejects but C0
accepts (~60–90 of them), and answers only the repairs or the retry let through,
must be graded; everything else reuses the existing labels.

**Prediction:** C0 answers ~20–25 points more questions but its extra answers are
mostly wrong; precision C3 ≥ C2 > C1 > C0; the repairs and the retry (C4, C5)
add answers at about C3's precision; on gold-removed questions C0 answers far
more often than C5. **Honest note:** on the 18 unanswerable dev questions,
17 refusals came from the model itself, not the checker, so the checker's value
should show up in precision and the gold-removed test, not there.

## 5. Whole-pipeline leave-one-out table (the headline for slides)

| System | Correct | Precision | False refusal | Unans. / gold-removed refused | Latency | Tokens |
| --- | --- | --- | --- | --- | --- | --- |
| Full (hybrid + gate + checker v5 + retry), val | 49 / 89 | 79.0% | 30.3% | 1/1 / 🔲 | 8.31 s | 4,575 |
| − fusion (dense only), val | 🔲 grade | 🔲 | 32.6% | 1/1 / 🔲 | 5.62 s | 3,030 |
| − gate, never expand (hybrid), val | **51 / 89** | 77.3% | **25.8%** | 1/1 / 🔲 | 6.23 s | 3,233 |
| − gate, always expand, val | 🔲 grade | 🔲 | 28.1% | 1/1 / 🔲 | 11.89 s | 6,179 |
| − checker (C0) | | | | | | |
| − retry (C4) | | | | | | |
| − quote repairs and retry (C3, v2) | | | | | | |

Every row is either a real dev run or an offline replay of one. Report Δ vs Full
with 95% CI.

## 6. Run schedule (dev, M4 Pro)

| # | Run | Time | Needs |
| --- | --- | --- | --- |
| 1 | ✅ Retry code on `main` (77b266c); **choose E** | — | team |
| 2 | ✅ Retrieval-only `adaptive` (8 passes) and `hybrid_lamer` (1 pass), dev and val | ~1.5 h | E |
| 3 | RAG `bm25`, `cosine` (with retry): ✅ val; dev 🔲 | ~70 min | 1 |
| 4 | ✅ RAG `hybrid_lamer` (B1) and `adaptive` (Qwen), dev and val | ~45–90 min | 1 |
| 5 | Gold-removed set (~50 q) via `ablate` + RAG | ~30 min | script to batch `ablate` |
| 6 | Offline: gate simulator ✅; checker replay 🔲 | minutes | 2 small scripts |
| 7 | Grade new/changed answers, blind: ✅ val hybrid + gated; 🔲 val dense/keyword/always, dev | team time | review export |
| 8 | Bootstrap CIs, figures | minutes | 7 |
| 9 | ✅ Frozen 2026-12-10, ✅ val once; **test once** 🔲: Full, − gate (hybrid), − checker (replay) | ~30 min | 8 |

RAG on 310 dev questions ≈ 6–7 s × 310 ≈ 35 min per arm.

Commands (John-Final paths, from `main` at or after 77b266c). Retry is off unless
`--citation-retry` is passed, so pass it for every Full-system arm; leave it off
only for the "− retry" arm.

```bash
Q=data/processed/John-Final/questions.jsonl; I=data/processed/John-Final/qwen_index.jsonl; C=data/processed/John-Final/corpus.jsonl
python src/runner.py evaluate --retriever adaptive --expander mlx --split dev --repeats 8 --questions $Q --index $I --corpus $C
python src/runner.py rag-eval --retriever hybrid_lamer --expander mlx --split dev --citation-retry --questions $Q --index $I --corpus $C
python src/runner.py rag-eval --retriever bm25 --split dev --citation-retry --questions $Q --index $I --corpus $C
python src/runner.py rag-eval --retriever cosine --split dev --citation-retry --questions $Q --index $I --corpus $C
```

## 7. What goes where

- **Report §8:** one subsection per part (A, B, C), each with its table + one
  figure, then the leave-one-out table.
- **Slides:** (1) the funnel for search, (2) the cost-vs-quality plot for the gate,
  (3) precision vs answer rate for the checker, (4) the leave-one-out table.
- **Appendix:** per-type tables, top-k/RRF sensitivity, gate 2×2 tables, the
  answers each checker variant changed.
