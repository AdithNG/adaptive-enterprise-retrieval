# Cost-Aware Adaptive Retrieval for Enterprise Support — Final Report (DRAFT)

Team 13 · CSCI 544 · Fall 2026

> **Draft status.** Numbers marked ✅ come from saved runs in `results/` (John-Final
> **dev** split, 310 questions, and **val** split, 90 questions; Apple M4 Pro).
> Items marked 🔲 are slots for experiments not yet run. Every dev number is a
> *development* result: we tuned on these questions. The system was frozen on
> 2026-12-10 and run once on val (search, answers, graded correctness); **test has
> not been run** and is reserved for one final run.
> Page budget (8 pages, 10 pt, single space) is noted per section.
> Remove this box and the "Working notes" section before submitting.

---

## 1. What were we trying to do? (≈0.5 page)

**Plain-language objective (no jargon).** Companies keep their know-how scattered
across wikis, email, chat, meeting notes and code reviews. When an employee or a
customer asks a question, someone has to dig through all of it. We built an
assistant that reads those documents and answers questions, and we tried to make
it *spend effort only where effort is needed*:

- If someone has already asked the same question and we have a checked answer,
  give that answer again instead of doing the work over.
- If the question is easy, look things up once and answer.
- If the first look-up seems unreliable, look again a second way.
- If the documents do not contain the answer, say so instead of guessing.

Our goal was to make answers **faster and cheaper on average without making them
worse**, and to say "I don't know" when the documents don't support an answer.

## 2. Who cares? What difference would success make? (≈0.25 page)

- **Support and internal-help teams** answer the same questions over and over;
  every answer costs model time and (with hosted models) money.
- **Wrong answers are expensive** in enterprise settings (policy, pricing,
  incident procedures). A system that refuses when unsure is more trustworthy
  than one that always answers.
- **Small, local models** (ours runs fully on a laptop) matter for companies that
  cannot send internal documents to an outside service.
- If successful: lower average response time and compute per question, no loss in
  correctness, and every answer backed by a quote that can be checked.

## 3. How is it done today, and what are the limits? (≈0.75 page)

- **Standard retrieval-augmented generation (RAG):** one fixed search, top-k
  passages, one generation call, for every question regardless of difficulty
  (Lewis et al., 2020). Wastes work on easy and repeated questions; gives up on
  hard ones.
- **Adaptive RAG** (Jeong et al., 2024) routes questions by predicted complexity;
  **Self-RAG** (Asai et al., 2024) trains the model to decide when to retrieve and
  to critique itself. Both report quality on public QA sets; neither measures
  end-to-end latency/cost on noisy, jargon-heavy, multi-source company documents.
- **Query expansion** (LameR, HyDE, query2doc) improves recall but adds an LLM
  call to *every* query.
- **Semantic caching** (e.g., GPTCache-style similarity lookup) reuses answers for
  similar questions, but similarity alone cannot tell "same question, different
  wording" from "different question about the same document" — the main risk our
  proposal named.
- **Limits we target:** (1) uniform cost per question; (2) no reliable reuse of
  verified answers; (3) answers that are fluent but unsupported; (4) evaluation
  that reports retrieval scores (precision@k) as if they measured answer quality.

🔲 *Add 2–3 citations on semantic caching and on abstention/selective prediction
in QA; confirm the related-work list against the midterm feedback.*

## 4. What is new in our approach, and why did we think it would work? (≈1.25 pages)

Pipeline (Figure 1 🔲 — redraw the flowchart in `docs/ARCHITECTURE.md`):

1. **Hybrid search.** Keyword search (BM25S) and meaning-based search (Qwen3-
   Embedding-0.6B, exact FAISS) are fused with reciprocal rank fusion (k = 60).
   *Why:* enterprise text mixes exact identifiers (`snake_case` configs, ticket
   numbers) that keyword search finds, with paraphrased questions that dense
   search finds.
2. **Disagreement gate for a second search.** If keyword and dense search disagree
   on the top document, we run LameR expansion (a small LLM drafts two possible
   answers from the top keyword passages; those become a second keyword query).
   Otherwise we skip it. *Why:* disagreement is a free, training-free signal of a
   hard question, so we pay for expansion only on ~40% of questions.
   *Hybrid vs adaptive:* "adaptive" is hybrid plus this gate. When the gate stays
   off, adaptive is exactly hybrid: on dev, all 187 such questions got the same
   five passages and byte-identical model output. When it fires (123/310), the
   expanded keyword ranking replaces the original keyword ranking in the fusion
   (the dense ranking is kept). With the Llama 3.2 3B expander, 114 got different
   passages, 13 gained an answer and 13 lost one (net 0). With the Qwen3-4B
   expander (same gate decisions, same 187 identical questions), 110 got
   different passages, 16 gained and 6 lost (net +10).
   *Disagreement marks hard questions.* In plain hybrid (no gate), when the two
   searches agree the fused top document is right for 175/180 answerable
   questions (97%); when they disagree, only 64/112 (57%), and the gold document
   reaches the prompt 88% vs 99% of the time.
3. **Quote-checked generation with refusal.** Qwen3-4B (4-bit, MLX) must answer
   in JSON with verbatim quotes and `[S1]` markers, or return
   `insufficient_evidence`. Code verifies every quote is a contiguous span of
   whole tokens in the cited passage (no cropped negations, numbers or ranges).
   Failed checks become refusals with a reason. *Why:* makes every answer
   auditable and turns "unsupported" into an explicit refusal.
4. **Verified-answer cache with a same-question judge.** Only answers that passed
   the checker are stored. Lookup: question similarity ≥ 0.80 → source integrity
   check → an LLM judge that sees only the two questions must say exactly `YES`.
   *Why:* similarity finds candidates cheaply; the judge rejects near-misses
   (same document, different ask) that similarity cannot.

What is new relative to prior work: a training-free gate based on retriever
disagreement; a strict, adversarially-tested quote checker as the refusal
mechanism; a cache that separates paraphrases from near-misses; and a cost
accounting (latency, tokens) of every stage on a realistic multi-source
enterprise benchmark, run entirely on local hardware.

## 5. How did we run experiments? (≈1.25 pages)

### 5.1 Data — the John-Final benchmark

- Source: Onyx **EnterpriseRAG-Bench v1.0.0** (Confluence, Gmail, Slack, GitHub,
  Google Drive, Fireflies meeting transcripts, …).
- 490 questions = all 500 minus 10 `high_level` questions with no gold documents.
  Split **dev 310 / val 90 / test 90**; questions sharing a gold document stay in
  one split; every previously inspected question is in dev.
- One shared corpus of **921 documents → 4,952 chunks** (240-word paragraph-aware
  chunks, 40-word overlap). Includes hard negatives from the original subset.
- Question types (dev): basic 107, semantic 70, intra-document reasoning 32,
  constrained 24, project-related 21, info-not-found (unanswerable) 18,
  completeness (multi-document) 14, conflicting-info 14, miscellaneous 10.
- Corpus cleaning: 31 documents stored escaped text (`\n` as two characters);
  decoding them raised hybrid nDCG@5 0.853 → 0.862 on the old subset.

### 5.2 Systems compared (ablation ladder)

| Arm | Retrieval | Extra steps |
| --- | --- | --- |
| Dense | cosine only | — |
| Keyword | BM25S only | — |
| Hybrid (fixed baseline) | RRF(dense, BM25S) | — |
| Hybrid + LameR always | expansion on every question | +1 LLM call always |
| **Adaptive** | hybrid; expansion only when gate fires | +1 LLM call on ~40% |
| + Cache | any of the above + verified-answer cache | judge call on candidate hits |

Fixed settings: top-k = 5 passages, 4,096-token prompt budget, 512 new tokens,
one citation-format retry. Same models, corpus, index, prompt for every arm.

### 5.3 Protocol

- Tune only on dev; freeze; run val once to confirm; run test **once**. Frozen on
  2026-12-10 before any val answer was seen: Qwen3-4B expander, disagreement
  gate, top-k 5, checker v5 with one citation retry.
- Cache seeds come only from dev. Cache variants: one paraphrase (same question)
  and one near-miss (same document, different ask) per seed.
- Hardware: Apple M4 Pro, 48 GB; models warmed before timing; startup reported
  separately. Each run saves `summary.json` (commit, hashes, model revisions,
  hardware) and `per_question.jsonl`.

## 6. What hypotheses did the experiments test? (≈0.25 page)

- **H1 (hybrid search).** Fusing keyword and dense search finds the right document
  more often than either alone, at negligible extra latency.
- **H2 (adaptive second search).** Expanding only when the two searches disagree
  keeps most of the quality benefit of always expanding at a fraction of the cost,
  and improves answers on hard (semantic) questions over single-pass hybrid.
- **H3 (verified cache).** Reusing checked answers for repeated questions cuts
  latency and tokens sharply, **without** serving answers to different questions.
- **H4 (refusal).** Quote-checked generation refuses all unanswerable questions
  while keeping false refusals of answerable ones low; a second attempt on
  refusals recovers correct answers cheaply.

## 7. How did we evaluate quality? (≈0.5 page)

- **Retrieval (document level):** Hit@1, Hit@5, Recall@5, nDCG@5, MRR, over
  answerable questions (292 dev).
- **End-to-end:** answer rate; false-refusal rate (answerable but refused);
  unanswerable refusal recall; gold document in the prompt; answer cites a gold
  document; **answer correctness** against the benchmark's reference answer and
  required facts (refusing an answerable question counts as wrong).
- **Cost:** mean and p95 end-to-end latency, retrieval vs generation time, total
  LLM tokens (generation + expansion + judge). 🔲 *Cost per correct answer.*
- **Cache:** paraphrase hit rate, near-miss wrong-reuse rate, wrong stored answers
  served, hit/miss latency and tokens, warm-up break-even.
- **Statistics:** paired bootstrap (2,000 replicates, 95% CI; grouped by gold
  document for correctness) for arm-vs-arm deltas, plus sign tests on questions
  that change outcome. Val small (n = 89 answerable), so we report CIs, not just
  point estimates.
- **Who graded correctness:** AI reviewers, not people. Dev labels: Codex. Val
  labels: Claude Opus 5.5, **blinded** — both arms' answers merged into 85
  distinct (question, answer) pairs, shuffled with no arm label, judged against
  the reference answer and required-fact rubric. Single grader per split, so we
  compare arms within a split, not precision across splits. 🔲 *Human grading of
  a sample + agreement rate.*
- Why not precision@k (proposal): it measures retrieval, not answer correctness or
  faithfulness; we report those separately (midterm-feedback fix 🔲 confirm).

## 8. Results (≈2.5 pages)

### 8.1 H1 — Retrieval (✅ John-Final dev, 292 answerable)

| Retriever | nDCG@5 | Recall@5 | Hit@1 | MRR | Mean latency |
| --- | --- | --- | --- | --- | --- |
| Dense (cosine) | 0.789 | 0.846 | 0.726 | 0.799 | 30 ms |
| Keyword (BM25S) | 0.847 | 0.891 | 0.781 | 0.848 | 0.3 ms |
| **Hybrid (RRF)** | **0.876** | **0.920** | **0.818** | **0.878** | 31 ms |
| Adaptive (Qwen gate) | **0.895** | **0.922** | **0.863** | **0.905** | 1.87 s |
| Hybrid + LameR always (Qwen) | 0.897 | 0.924 | 0.863 | 0.905 | 4.66 s |

- Hybrid beats both single retrievers on every metric at ~1 ms extra.
- Hardest types for hybrid: **semantic** (Hit@1 0.543, nDCG@5 0.727) and
  **completeness/multi-document** (Recall@5 0.499) — where H2 should help.
- **Gate with Qwen expander (✅ dev, 8 repeats, gate 39.7%):** +0.019 nDCG@5 and
  +0.045 Hit@1 over hybrid, mostly on **semantic** questions (Hit@1 0.543 →
  0.657, nDCG@5 0.727 → 0.777); completeness Recall@5 unchanged (0.499). Cost:
  1.87 s mean / 5.2 s p95 search time vs 32 ms. 🔲 *Llama-gated retrieval row on
  John-Final dev not run.*
- **Always expanding (LameR on every question, as in the paper) adds almost
  nothing over the gate:** +0.003 nDCG@5, +0.000 Hit@1, at 2.1× the search time
  (4.66 s vs 2.17 s, same single-pass runs) and 2.5× the expansion tokens (3,016
  vs 1,188 per question). The gate keeps 88% of the nDCG gain and all of the
  Hit@1 gain with 40% of the expansion calls; a random gate at the same 40% rate
  never matched it (0 of 1,000 draws).
- Older 69-question subset (Llama 3.2 3B expander): hybrid 0.862 @ 31 ms,
  adaptive 0.859 @ 1.0 s (gate 42%), always-expand 0.855 @ 2.1 s. Gating halves
  the cost of always expanding, but neither beats plain hybrid.

**Val replication (✅ 90 questions, 89 answerable, settings frozen):**

| Retriever | nDCG@5 | Recall@5 | Hit@1 | MRR | Mean search |
| --- | --- | --- | --- | --- | --- |
| Dense (cosine) | 0.845 | 0.913 | 0.753 | 0.835 | 31 ms |
| Keyword (BM25S) | 0.877 | 0.909 | 0.831 | 0.878 | 0.4 ms |
| **Hybrid (RRF)** | 0.902 | 0.937 | 0.843 | 0.899 | 31 ms |
| Adaptive (Qwen gate) | **0.920** | **0.939** | **0.876** | **0.921** | 2.39 s |
| Hybrid + LameR always (Qwen) | 0.920 | 0.939 | 0.876 | 0.921 | 5.64 s |

- Same ordering as dev. Hybrid − dense +0.057 nDCG@5 [+0.019, +0.094]; hybrid −
  keyword +0.026 [−0.017, +0.071] — same size as dev but **not significant** at
  n = 89. Gate − hybrid +0.017 [+0.003, +0.036].
- Gate fired on 40/90 (44.4%). When the two searches disagree, the top document
  is right 26/39 (67%) for hybrid vs 49/50 (98%) when they agree; expansion lifts
  the disagree group to 29/39. Gated equals always-expand on all 40 fired
  questions and has the same document-level ranking as hybrid on the other 50,
  so **in search quality always-expand gains nothing over the gate on val**, at
  2.4× the search time.

### 8.2 End-to-end answers (✅ John-Final dev, 310 questions)

| Arm | Answered | False refusal | Unans. refused | Gold in prompt | Cites gold | Mean / p95 latency | Mean tokens |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Dense | 57.1% | 39.4% | 18/18 | 89.0% | 85.9% | 5.54 / 8.05 s | 2,833 |
| Hybrid | 61.3% | 34.9% | 18/18 | 94.9% | 91.6% | 5.76 / 8.08 s | 2,854 |
| Hybrid + citation retry | 65.5% | 30.5% | 18/18 | 94.9% | 91.6% | 6.34 / 13.2 s | 3,242 |
| Adaptive (Llama gate) + retry | 65.5% | 30.5% | 18/18 | 94.2% | 91.6% | 7.08 / 12.7 s | 4,395 |
| **Adaptive (Qwen gate) + retry** | 68.7% | 27.1% | 18/18 | **95.5%** | 89.2% | 8.25 / 14.3 s | 4,430 |
| Hybrid + LameR always (Qwen) + retry | **70.3%** | **25.3%** | 18/18 | 95.2% | 88.1% | 10.94 / 17.6 s | 6,305 |

(Dense and the first Hybrid row ran without the citation retry; compare like with
like.) Generation is ~5.5 s of every question; retrieval is 44 ms for hybrid,
~1.0 s for Llama-gated and ~1.9 s for Qwen-gated adaptive (gate fired on 39.7%,
same questions for both expanders). Latency is only comparable between runs made
back to back: the Dec 10 hybrid + retry rerun took 7.17 s mean, so Qwen-gated
costs ~1.1 s (+15%) more than hybrid. Qwen-gated answers 10 more questions than
hybrid (16 gained, 6 lost, all on gate-fired questions; sign test p ≈ 0.05), but
only 4 of the 10 extra answers cite the gold document (190 vs 186). Always
expanding answers 5 more than the gate (13 gained, 8 lost vs gated; p = 0.38) for
+2.7 s and +1,900 tokens per question; the gate keeps 67% of always-expand's
answer gain at 39% of its extra tokens. **On val this answer gain did not hold
(§8.5).**

**Correctness (✅ adaptive arm only, AI-graded):** 145 of 203 answers correct
(71.4% of answers); overall 163/310 = 52.6% including 18 correct refusals;
49.7% of answerable questions answered correctly. 🔲 *Same grading for hybrid and
dense arms; paired CI adaptive − hybrid.*

### 8.3 H4 — Refusals (✅ dev)

- All 18 unanswerable dev questions are refused in every arm (refusal recall 1.0;
  small denominator).
- **Most false refusals are not retrieval failures:** in the adaptive arm, 75 of
  the 89 false refusals had the gold document *in the prompt*. Reasons: model said
  "insufficient evidence" (40), quote not in source (16), invalid quote (10),
  format errors (~9).
- **Second attempt on refusals does not pay off:** re-asking the 68 eligible
  refusals (with visible feedback or the same documents) answered 1–2 more and
  recovered **1** correct answer, at +1.3 s and +645 tokens per dev question; 44
  of 68 retries failed on malformed JSON.

### 8.4 H3 — Verified cache (✅ John-Final dev seeds)

50 dev seeds (47 passed the checker and were cached); 23 paraphrases and 24
near-misses scored.

| Configuration | Paraphrase hits | Near-miss wrongly reused |
| --- | --- | --- |
| Similarity ≥ 0.80 only | 23/23 | **15/24** |
| + source/key-term checks, no judge | 22/23 | 12/24 |
| **+ Qwen same-question judge (default)** | **22/23** | **0/24** |
| Qwen judge, no key-term veto | 23/23 | 0/24 |
| Llama 3.2 3B judge | 0/23 | 0/24 |

- Gold-answer warm-up (isolates the cache from generation): 24/25 paraphrases
  served the right answer, 0/25 near-misses reused.
- Judge cost ≈ 0.36 s per lookup; full pipeline ≈ 6.2 s and 4,062 tokens per
  question. Earlier live audit (old subset): hit 431 ms / 287 tokens vs 6.48 s /
  3,861 tokens without cache.
- Caveat: a hit repeats whatever was stored. On the old subset, 3 of 14 hits
  served a wrong stored answer (AI-graded). 🔲 *Grade the 22 served generated
  answers on John-Final.*
- Savings depend on the repeat rate and on who pays for warm-up: 🔲 *break-even
  curve (Figure 🔲).*

### 8.5 Held-out results (✅ val 90; 🔲 test 90)

**Val** (both arms with citation retry; correctness graded blind; 89 answerable):

| Arm | Answered | Correct (of 89) | Correct / answered | False refusal | Unans. refused | Mean / p95 latency | Tokens | Latency / tokens per correct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Hybrid (fixed) | **66** | **51 (57.3%)** | 77.3% | **25.8%** | 1/1 | **6.23 / 12.2 s** | **3,233** | **11.0 s / 5,705** |
| Adaptive (Qwen gate) | 62 | 49 (55.1%) | **79.0%** | 30.3% | 1/1 | 8.31 / 16.9 s | 4,575 | 15.3 s / 8,403 |
| Δ adaptive − hybrid | −4 (2 gained / 6 lost, p = 0.29) | **−2.2 pts [−7.7, +3.3]** | +1.7 pts | +4.5 pts | — | +2.1 s | +1,342 | +4.3 s / +2,698 |
| Adaptive + cache (repeat workload) | 🔲 | 🔲 | 🔲 | 🔲 | 🔲 | 🔲 | 🔲 | 🔲 |

(Latency / tokens per correct = mean per question × 90 ÷ correct answers.)

**All five systems on val** (full answer runs, citation retry on, same frozen
generator and checker; correctness graded so far for hybrid and adaptive only):

| System | Answered (of 89) | False refusal | Gold in prompt | Mean latency | Tokens | Answered vs hybrid (gained / lost) |
| --- | --- | --- | --- | --- | --- | --- |
| Dense | 60 | 32.6% | 93.3% | **5.62 s** | **3,030** | 7 / 13 (p = 0.26) |
| Keyword | 62 | 30.3% | 93.3% | 6.27 s | 3,089 | 7 / 11 (p = 0.48) |
| **Hybrid** | **66** | **25.8%** | 96.6% | 6.23 s | 3,233 | — |
| Adaptive (Qwen gate) | 62 | 30.3% | 96.6% | 8.31 s | 4,575 | 2 / 6 (p = 0.29) |
| Hybrid + LameR always | 64 | 28.1% | 96.6% | 11.89 s | 6,179 | 6 / 8 (p = 0.79) |

- All five refuse the one unanswerable val question.
- Hybrid answers the most, but at n = 89 no difference is significant.
- **Better retrieval mainly removes "insufficient evidence" refusals** (23 dense,
  17 keyword, 13 for the three hybrid-based systems); most remaining refusals
  are quote-check failures with the gold document already in the prompt.
- **Always-expand reproduces the gate exactly where the gate fires** (identical
  output on 40/40 questions). Its 2 extra answers over adaptive come from the 50
  questions where both searches agreed: expansion swaps passages there (43/50
  prompts differ) without changing document-level ranking, and 6 outcomes flip
  (4 gained, 2 lost). It costs +3.6 s and +1,600 tokens per question over
  adaptive.

- **The gate's search gain held on val; its answer gain did not.** All 8
  outcome differences are on gate-fired questions, and on none did expansion
  hurt search: 6 had the same gold documents in the prompt with equal nDCG
  (5 the identical document set, reordered or swapped passages), 1 had better
  search for adaptive (yet it refused), 1 had no gold document in either. The
  differences come from the 4B generator reacting to passage order and
  selection — 3 of adaptive's 6 losses failed the quote check even after the
  retry.
- **Correct answers:** adaptive gains 2, loses 4 (sign test p = 0.69). Two of
  the 6 extra hybrid answers were wrong, so the refusals cost 4 correct
  answers. Adaptive serves slightly fewer wrong-but-checked answers (13 vs 15).
- **Dev and val pooled (answer counts):** 18 gained / 12 lost, p = 0.36.
- Unanswerable refusal on val rests on a single question (refused by both).
- Typical wrong answers in both arms: a document on the right topic but the
  wrong fact (18-month vs 90-day log retention; Finance vs Hiring Manager + HRBP
  approval; wrong endpoint), and multi-part questions answered only in part.

**Test:** 🔲 run once with the frozen system (hybrid and adaptive, same table).

## 9. What did we discover? Were the hypotheses supported? (≈0.75 page)

- **H1 — supported on dev, mostly on val.** Hybrid is the best single-pass
  retriever and costs ~1 ms extra. On val it clearly beats dense (+0.057
  nDCG@5) but its +0.026 edge over keyword search is not significant at n = 89.
  🔲 *Confirm on test.*
- **H2 — supported for search, not for answers.** The cost half holds: the gate
  fires on ~40–44% of questions, those are the hard ones (top document right
  57–67% vs 97–98% when the searches agree), and it matches always-expanding
  LameR on search quality (dev: 88% of the nDCG gain; val: 100%) at less than half
  the search time. Search gains replicate on val (nDCG@5 +0.019 dev, +0.017 val,
  both CIs above 0; Qwen expander — Llama 3.2 3B changed passages but netted 0
  answers on dev). The answer half does not: Qwen-gated answered 10 more dev
  questions (p ≈ 0.05) but 4 fewer on val, and on val it gets 49 vs 51 correct
  (−2.2 pts [−7.7, +3.3]). Better passages do not reliably become better answers
  with a 4B generator; adaptive costs ~1–2 s and ~1,200–1,300 tokens more per
  question (dev / val) for no measurable gain in correct answers on val.
  Always-expanding is no better on val answers (64 answered vs 66 hybrid, 62
  gated; none significant) at nearly 2× hybrid's latency.
- **H3 — partly supported.** Similarity alone is unsafe (15/24 near-misses
  reused); a same-question judge fixes that (0/24) while keeping 22/23 repeats.
  A hit is >10× cheaper. Not yet shown: that served answers are as correct as
  fresh ones, and net savings under realistic repeat rates.
- **H4 — half supported.** Refusing unanswerable questions works (18/18). But ~30%
  of answerable questions are refused, mostly with the right document in hand, and
  a retry does not fix it. **The bottleneck is the generator's ability to produce
  a checked, quoted answer, not retrieval.**
- **Biggest surprise:** quality was limited by generation/formatting, not search:
  95–97% of prompts already contain the gold document. Expansion measurably
  improves ranking, yet the answer outcomes it changes go both ways (dev +10, val
  −4): the generator is sensitive to which passages it sees and in what order,
  so retrieval gains of this size wash out at the answer step.

## 10. Main takeaways (≈0.25 page)

1. Cheap hybrid retrieval is a strong baseline; spend effort elsewhere first.
2. "Search harder" helps only if search is the failure; measure where failures
   come from (gold-in-prompt) before adding adaptive retrieval. Our gate improved
   search on dev and val but did not improve correct answers on val.
3. If you do expand, gate it: disagreement-gated expansion matched always-on
   LameR's search quality at under half the cost.
4. Answer caches need a semantic same-question check, not a similarity threshold.
5. Strict citation checking buys trust (every answer auditable, zero unanswerable
   answered) at the price of false refusals; report both, never one alone.
6. Report correctness, refusal and cost together; retrieval scores are not answer
   quality, and a dev-set answer gain needs a held-out check (ours did not hold).

## 11. What next? New questions (≈0.5 page)

- **Adapt the answer step, not only search:** route refused-with-gold-in-context
  questions to a larger generator or a constrained-decoding JSON format.
- **Learned gate:** predict "will a second search change the answer?" from
  retriever scores, instead of top-1 disagreement.
- **Cache in a live company:** document updates and partial invalidation;
  per-user access control; correctness gate stronger than the quote checker.
- **Semantic faithfulness:** calibrate an NLI check (DeBERTa-v3, implemented but
  uncalibrated) against human labels.
- **Multi-document questions:** completeness Recall@5 is 0.50; needs
  multi-hop retrieval.
- **Cost model:** translate local latency/tokens into hosted-API dollars and
  energy.
- New questions: Is retriever disagreement a good difficulty signal at all? At
  what repeat rate does a verified cache pay for its warm-up? Can a model learn to
  quote correctly rather than be filtered afterwards?

## 12. Changes since the midterm (🔲 fill from feedback)

- Benchmark: 100-question subset → John-Final 490 questions with held-out val/test.
- Chunks 120 → 240 words; corpus escaping fixed; dense search moved to FAISS.
- Metrics: dropped precision@k as an answer-quality metric; added correctness,
  refusal and cost reporting; stricter quote checker (v2).
- Midterm H2 gain not reproduced; reported as such. Final H2: search gain
  replicated on val, answer gain did not.
- 🔲 *List each midterm reviewer comment and the change made.*

## References (🔲 complete)

Asai et al. 2024 (Self-RAG); Jeong et al. 2024 (Adaptive-RAG); Lewis et al. 2020
(RAG); Shen et al. 2023 (LameR); Cormack et al. 2009 (RRF); Robertson & Zaragoza
2009 (BM25); Qwen3 Embedding / Qwen3-4B; Onyx EnterpriseRAG-Bench; He et al.
(DeBERTa-v3).

## Appendix (≤15 pages incl. references) — planned contents

- A. Full per-question-type tables for every arm.
- B. Refusal-reason breakdown and gold-in-prompt analysis.
- C. Quote-checker rules and adversarial fuzzing results (99.7% verbatim lines
  accepted, 0 false accepts).
- D. Chunk-size comparison (120 vs 240 words).
- E. Cache: threshold sweep, judge prompt, robustness probes, warm-up accounting.
- F. Example answers: correct, false refusal, cache near-miss rejected.
- G. Reproducibility: commands, commits, model revisions, hardware.
- H. Team contributions.

---

## Working notes (delete before submission): experiments to slot in

Priority order; P0 is needed for the report to answer its questions honestly.
Per-part ablation design (search, gate, citation checker):
[John-Final_ablation_plan.md](John-Final_ablation_plan.md).

- ✅ **H2 expander: Qwen** (2026-12-09, `main` @ 77b266c). Qwen-gated dev runs:
  `results/rag_eval_adaptive_dev_20261210-040426` (RAG + retry) and
  `results/retrieval_eval_adaptive_dev_20261210-060430` (retrieval, 8 repeats).
  Qwen beats hybrid (+10 answered, nDCG@5 +0.019); Llama nets 0, so Llama becomes
  an ablation row. 🔲 *Team sign-off.*
- ✅ **Always-expand (`hybrid_lamer`, Qwen) on dev and val** (retrieval 1 pass;
  dev answers). Filled §8.1/8.2.
- ✅ **Frozen 2026-12-10 → val once** (search and full answer runs for all 5
  systems; blinded grading for hybrid and adaptive). Filled §8.1 val table and §8.5.
  🔲 *Grade the dense, keyword and always-expand val answers (186) to complete
  the five-system table.*
  Files: `results/rag_eval_{adaptive,hybrid}_val_2026121*`,
  `results/answer_review_John-Final_*_val_*`,
  `results/answer_eval_John-Final_val_gated_vs_hybrid_20261211.json`.
- **P0 — Test once** for hybrid vs adaptive (same frozen settings); fill §8.5 test.
- **P0 — Grade the remaining dev answers** (371 distinct, across arms) for paired
  dev CIs; dev currently relies on inherited labels.
- **P1 — Human check of AI labels:** two teammates grade ~60 answers blind;
  report agreement with the Codex labels.
- **P1 — Cache on fresh, blind variants:** a teammate who hasn't seen the seeds
  writes new paraphrases/near-misses; grade the served answers; plot savings vs
  repeat rate (break-even).
- **P1 — Cost per correct answer** for each arm (latency and tokens per correct).
- **P2 — Per-type view** (semantic, completeness) to show where adaptive helps or not.
- **P2 — NLI faithfulness** on answered dev/test questions as a secondary diagnostic.
- **Need from team:** the midterm report and its feedback (not in the repo).
