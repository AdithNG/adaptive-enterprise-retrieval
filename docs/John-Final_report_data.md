# John-Final report data (dev, val and test, as of 2026-12-11)

Every number below is recomputed from the saved `results/` folders listed in §0.
🔲 = not run yet. Status: dev ✅ (correctness partly graded), val ✅ and test ✅ (search and full
answer runs for all 5 systems, all answers graded blind). Test was run once, 2026-12-11. Companion docs:
[John-Final_report_draft.md](John-Final_report_draft.md) (prose) and
[John-Final_ablation_plan.md](John-Final_ablation_plan.md) (experiment design).

## 0. Setup and provenance

**Benchmark (John-Final):** EnterpriseRAG-Bench, 490 questions → dev 310 / val 90 /
test 90; one corpus of 921 documents, 4,952 chunks (paragraph chunks ≤240 words,
40-word overlap). Dev = 292 answerable + 18 unanswerable (`info_not_found`).
Val = 89 answerable + 1 unanswerable. Tuning on dev only. Val: search runs (2026-12-10) and answer
runs for hybrid and Qwen-gated (2026-12-11, system frozen first) done and graded (§4); val dense/keyword/always-expand answer runs and grading added the same day. Test: run once 2026-12-11 (search + 5 answer runs), graded blind (§1.3, 2.6, 3.7, 4, 7).

**Frozen pipeline settings (all answer runs):** embedder Qwen3-Embedding-0.6B
(exact FAISS); BM25S; RRF k = 60 over 50 candidates each; generator
Qwen3-4B-Instruct-2507-4bit (MLX, temperature 0); top-k 5 passages; 4,096-token
prompt budget; 512 new tokens; prompt `midterm-v3-retry-format`; checker
`whole-token-quotes-v5`. Expander for the gate: LameR, 2 pseudo-answers from the
top-5 BM25 passages, temperature 0.3, seeds 42/43. Machine: M4 Pro.

| ID | What | Folder (`results/…`) | Code |
| --- | --- | --- | --- |
| R-dense | Search only, dense, 8 passes | `retrieval_eval_cosine_dev_20261210-062425` | main 77b266c + nDCG@7 |
| R-bm25 | Search only, keyword, 8 passes | `retrieval_eval_bm25_dev_20261210-062433` | same |
| R-hyb | Search only, hybrid, 8 passes | `retrieval_eval_hybrid_dev_20261210-062600` | same |
| R-qwen | Search only, Qwen-gated, 1 pass | `retrieval_eval_adaptive_dev_20261210-063721` | same |
| R-qwen8 | Same, 8 passes (identical rankings) | `retrieval_eval_adaptive_dev_20261210-060430` | main 77b266c |
| R-val | Search only, all 5 retrievers, **val** | `retrieval_eval_*_val_20261211-*` (see 1.2) | same |
| R-always | Search only, always expand (Qwen), 1 pass | `retrieval_eval_hybrid_lamer_dev_20261210-092749` | same |
| A-dense | Answers, dense, no retry | `rag_eval_cosine_dev_20261202-053218` | v5 checker (pre-merge) |
| A-hyb0 | Answers, hybrid, no retry | `rag_eval_hybrid_dev_20261202-013302` | same |
| A-hyb | Answers, hybrid + retry | `rag_eval_hybrid_dev_20261210-003341` | 849553b (= Dec 1 run, byte-identical) |
| A-llama | Answers, Llama-gated + retry | `rag_eval_adaptive_dev_20261129-003851` | v5 checker (pre-merge) |
| A-qwen | Answers, Qwen-gated + retry | `rag_eval_adaptive_dev_20261210-040426` | main 77b266c |
| A-always | Answers, always expand (Qwen) + retry | `rag_eval_hybrid_lamer_dev_20261210-092756` | same |
| A-val-qwen | Answers, Qwen-gated + retry, **val** | `rag_eval_adaptive_val_20261211-053845` | 77b266c (+ uncommitted nDCG@7 change, retrieval scoring only) |
| A-val-hyb | Answers, hybrid + retry, **val** | `rag_eval_hybrid_val_20261211-055121` | same |
| A-val-dense | Answers, dense + retry, **val** | `rag_eval_cosine_val_20261211-074149` | same |
| A-val-bm25 | Answers, keyword + retry, **val** | `rag_eval_bm25_val_20261211-075022` | same |
| A-val-always | Answers, always expand (Qwen) + retry, **val** | `rag_eval_hybrid_lamer_val_20261211-075954` | same |
| R-test | Search only, all 5 retrievers, **test** | `retrieval_eval_*_test_20261211-08*` (see 1.3) | same |
| A-test-* | Answers, all 5 systems + retry, **test** | `rag_eval_{cosine,bm25,hybrid,adaptive,hybrid_lamer}_test_20261211-*` (see 3.7) | same |
| G-llama | AI correctness labels for A-llama | `full_dev_abstention_20261129-013945/full_scored.jsonl` | Codex-graded |
| X-retry2 | Second attempt on refusals | `abstention_evidence_9025836_dev`, `full_dev_abstention_20261129-013945` | 9025836 |
| C-cache | Cache, generated warm-up | `cache_eval_adaptive_20261129-043925` | |
| C-gold | Cache, gold-answer warm-up | `cache_eval_adaptive_gold_20261202-004544` | |

Latency is only comparable between runs made close together (the hybrid + retry
rerun took 7.17 s mean vs 6.34 s for the identical Dec 1 run).

---

## 1. Search (H1: fusion beats either single retriever)

**Split sizes.** Dev 310 (292 answerable; basic 107, semantic 70, intra-document 32,
constrained 24, project 21, unanswerable 18, conflicting 14, completeness 14, misc 10).
Val 90 (89 answerable; basic 34, semantic 28, project 9, misc 5, intra-document 4,
constrained 3, conflicting 3, completeness 3, unanswerable 1). Test 90 (89 answerable;
basic 34, semantic 27, project 10, misc 5, intra-document 4, constrained 3,
conflicting 3, completeness 3, unanswerable 1).

Five retrievers, search only (no generation). Dense, keyword and hybrid: 8 shuffled
passes; the two expanding retrievers: 1 pass (8 passes gave identical rankings
for Qwen-gated). Metrics are document-level over questions with a correct
document; search time is over every request. Tables generated by
`search_tables.py` (same script for every split).

### 1.1 Dev

Split **dev**: 310 questions, 292 with a correct document. Passes: Dense 8, Keyword 8, Hybrid 8, Qwen-gated 1, Always expand 1.

##### Overall

| Retriever | nDCG@5 | nDCG@7 | Recall@5 | Hit@1 | Hit@5 | MRR | Mean search | p95 search | Gate fired | Expansion tokens / q |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dense | 0.789 | 0.790 | 0.846 | 0.726 | 0.894 | 0.799 | 31.4 ms | 37.6 ms | 0.0% | 0 |
| Keyword | 0.847 | 0.856 | 0.891 | 0.781 | 0.925 | 0.848 | 0.4 ms | 0.5 ms | 0.0% | 0 |
| Hybrid | 0.876 | 0.876 | 0.920 | 0.818 | 0.955 | 0.878 | 33.1 ms | 38.5 ms | 0.0% | 0 |
| Qwen-gated | 0.895 | 0.895 | 0.922 | 0.863 | 0.959 | 0.905 | 2,174.0 ms | 6,032.5 ms | 39.7% | 1,188 |
| Always expand | 0.897 | 0.896 | 0.924 | 0.863 | 0.959 | 0.905 | 4,663.9 ms | 5,639.8 ms | 100.0% | 3,016 |

##### Paired differences in nDCG@5 and Hit@1 (95% bootstrap CI over questions, 2,000 resamples)

| Comparison | Δ nDCG@5 [95% CI] | Δ Hit@1 [95% CI] | Questions better / worse (nDCG@5) |
| --- | --- | --- | --- |
| Hybrid − Dense | +0.086 [+0.060, +0.115] | +0.092 [+0.051, +0.134] | 73 / 11 |
| Hybrid − Keyword | +0.028 [+0.004, +0.053] | +0.038 [-0.003, +0.086] | 48 / 29 |
| Keyword − Dense | +0.058 [+0.022, +0.092] | +0.055 [+0.003, +0.106] | 71 / 35 |
| Qwen-gated − Hybrid | +0.019 [+0.005, +0.033] | +0.045 [+0.014, +0.075] | 26 / 11 |
| Always expand − Hybrid | +0.022 [+0.007, +0.036] | +0.045 [+0.014, +0.072] | 34 / 13 |
| Always expand − Qwen-gated | +0.003 [+0.001, +0.005] | +0.000 [+0.000, +0.000] | 8 / 2 |

##### Search time breakdown (mean ms per request)

| Retriever | Query embedding | Dense search | Keyword search | LameR expansion | Expanded keyword search | Fusion | Total (mean / p95) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Dense | 30.83 | 0.39 | 0.00 | 0.00 | 0.00 | 0.00 | 31.4 / 37.6 |
| Keyword | 0.00 | 0.00 | 0.35 | 0.00 | 0.00 | 0.00 | 0.4 / 0.5 |
| Hybrid | 31.98 | 0.42 | 0.42 | 0.00 | 0.00 | 0.03 | 33.1 / 38.5 |
| Qwen-gated | 42.59 | 0.44 | 0.45 | 2,128.72 | 0.37 | 0.04 | 2,174.0 / 6,032.5 |
| Always expand | 45.10 | 0.43 | 0.44 | 4,614.21 | 0.78 | 0.04 | 4,663.9 / 5,639.8 |

##### Expansion cost when it runs

| Retriever | Expansions | Mean expansion time | p95 expansion time | Input tokens / expansion | Output tokens / expansion |
| --- | --- | --- | --- | --- | --- |
| Qwen-gated | 123 | 5,365 ms | 6,444 ms | 2,925 | 70 |
| Always expand | 310 | 4,614 ms | 5,587 ms | 2,942 | 75 |

##### Rank of the first correct document

| Retriever | 1 | 2–5 | 6–7 | 8–50 | not in top 50 |
| --- | --- | --- | --- | --- | --- |
| Dense | 212 | 49 | 1 | 24 | 6 |
| Keyword | 228 | 42 | 7 | 11 | 4 |
| Hybrid | 239 | 40 | 2 | 8 | 3 |
| Qwen-gated | 252 | 28 | 1 | 8 | 3 |
| Always expand | 252 | 28 | 1 | 8 | 3 |

##### Split by whether dense and keyword agree on the top document

| Retriever | nDCG@5, agree (180) | Hit@1, agree | nDCG@5, disagree (112) | Hit@1, disagree |
| --- | --- | --- | --- | --- |
| Dense | 0.945 | 0.972 | 0.539 | 0.330 |
| Keyword | 0.969 | 0.972 | 0.651 | 0.473 |
| Hybrid | 0.964 | 0.972 | 0.734 | 0.571 |
| Qwen-gated | 0.964 | 0.972 | 0.783 | 0.688 |
| Always expand | 0.968 | 0.972 | 0.783 | 0.688 |

##### nDCG@5 by question type

| Type (n) | Dense | Keyword | Hybrid | Qwen-gated | Always expand |
| --- | --- | --- | --- | --- | --- |
| basic (107) | 0.867 | 0.890 | 0.924 | **0.940** | **0.940** |
| semantic (70) | 0.575 | 0.637 | 0.727 | **0.777** | **0.777** |
| intra_document_reasoning (32) | 0.908 | **0.977** | 0.958 | 0.959 | 0.959 |
| constrained (24) | 0.931 | 0.945 | 0.969 | 0.993 | **0.997** |
| project_related (21) | 0.840 | 0.909 | 0.915 | 0.915 | **0.924** |
| conflicting_info (14) | 0.841 | **0.989** | 0.953 | 0.921 | 0.920 |
| completeness (14) | 0.514 | **0.766** | 0.680 | 0.690 | 0.727 |
| miscellaneous (10) | 0.950 | **1.000** | **1.000** | **1.000** | **1.000** |

##### nDCG@7 by question type

| Type (n) | Dense | Keyword | Hybrid | Qwen-gated | Always expand |
| --- | --- | --- | --- | --- | --- |
| basic (107) | 0.867 | 0.893 | 0.924 | **0.940** | **0.940** |
| semantic (70) | 0.580 | 0.667 | 0.732 | **0.777** | **0.777** |
| intra_document_reasoning (32) | 0.908 | **0.977** | 0.958 | 0.959 | 0.959 |
| constrained (24) | 0.940 | 0.945 | 0.969 | 0.993 | **0.997** |
| project_related (21) | 0.848 | **0.932** | 0.922 | 0.921 | 0.922 |
| conflicting_info (14) | 0.841 | **0.989** | 0.953 | 0.936 | 0.934 |
| completeness (14) | 0.474 | **0.745** | 0.645 | 0.667 | 0.696 |
| miscellaneous (10) | 0.950 | **1.000** | **1.000** | **1.000** | **1.000** |

##### Recall@5 by question type

| Type (n) | Dense | Keyword | Hybrid | Qwen-gated | Always expand |
| --- | --- | --- | --- | --- | --- |
| basic (107) | 0.935 | 0.963 | 0.963 | **0.972** | **0.972** |
| semantic (70) | 0.714 | 0.743 | **0.886** | **0.886** | **0.886** |
| intra_document_reasoning (32) | 0.938 | **1.000** | **1.000** | **1.000** | **1.000** |
| constrained (24) | 0.958 | **1.000** | **1.000** | **1.000** | **1.000** |
| project_related (21) | 0.745 | 0.831 | 0.821 | 0.823 | **0.839** |
| conflicting_info (14) | 0.929 | **1.000** | 0.964 | 0.929 | 0.929 |
| completeness (14) | 0.380 | **0.560** | 0.499 | 0.499 | 0.523 |
| miscellaneous (10) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

##### Hit@1 by question type

| Type (n) | Dense | Keyword | Hybrid | Qwen-gated | Always expand |
| --- | --- | --- | --- | --- | --- |
| basic (107) | 0.785 | 0.794 | 0.869 | **0.888** | **0.888** |
| semantic (70) | 0.400 | 0.500 | 0.543 | **0.657** | **0.657** |
| intra_document_reasoning (32) | 0.875 | **0.938** | 0.906 | 0.906 | 0.906 |
| constrained (24) | 0.917 | 0.875 | 0.917 | **1.000** | **1.000** |
| project_related (21) | **1.000** | 0.952 | **1.000** | **1.000** | **1.000** |
| conflicting_info (14) | 0.714 | **1.000** | **1.000** | **1.000** | **1.000** |
| completeness (14) | 0.714 | **0.929** | 0.857 | **0.929** | **0.929** |
| miscellaneous (10) | 0.900 | **1.000** | **1.000** | **1.000** | **1.000** |

##### Hit@5 by question type

| Type (n) | Dense | Keyword | Hybrid | Qwen-gated | Always expand |
| --- | --- | --- | --- | --- | --- |
| basic (107) | 0.935 | 0.963 | 0.963 | **0.972** | **0.972** |
| semantic (70) | 0.714 | 0.743 | **0.886** | **0.886** | **0.886** |
| intra_document_reasoning (32) | 0.938 | **1.000** | **1.000** | **1.000** | **1.000** |
| constrained (24) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| project_related (21) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| conflicting_info (14) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| completeness (14) | 0.857 | **1.000** | 0.929 | 0.929 | 0.929 |
| miscellaneous (10) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

##### MRR by question type

| Type (n) | Dense | Keyword | Hybrid | Qwen-gated | Always expand |
| --- | --- | --- | --- | --- | --- |
| basic (107) | 0.849 | 0.868 | 0.913 | 0.930 | **0.930** |
| semantic (70) | 0.546 | 0.624 | 0.682 | **0.748** | **0.748** |
| intra_document_reasoning (32) | 0.904 | **0.969** | 0.944 | 0.945 | 0.945 |
| constrained (24) | 0.951 | 0.931 | 0.958 | **1.000** | **1.000** |
| project_related (21) | **1.000** | 0.976 | **1.000** | **1.000** | **1.000** |
| conflicting_info (14) | 0.824 | **1.000** | **1.000** | **1.000** | **1.000** |
| completeness (14) | 0.761 | **0.952** | 0.905 | 0.940 | 0.940 |
| miscellaneous (10) | 0.933 | **1.000** | **1.000** | **1.000** | **1.000** |

##### Gate firing rate by question type (all questions, including unanswerable)

| Type (n) | Qwen-gated | Always expand |
| --- | --- | --- |
| basic (107) | 29% | 100% |
| semantic (70) | 70% | 100% |
| intra_document_reasoning (32) | 12% | 100% |
| constrained (24) | 29% | 100% |
| project_related (21) | 29% | 100% |
| info_not_found (18) | 61% | 100% |
| conflicting_info (14) | 50% | 100% |
| completeness (14) | 50% | 100% |
| miscellaneous (10) | 10% | 100% |

### 1.2 Val (search only; run 2026-12-10, settings unchanged from dev)

Folders (8 passes): `retrieval_eval_cosine_val_20261211-015942`,
`retrieval_eval_bm25_val_20261211-015948`, `retrieval_eval_hybrid_val_20261211-020015`.
1 pass: `retrieval_eval_adaptive_val_20261211-020357`,
`retrieval_eval_hybrid_lamer_val_20261211-021232`. Val answers: see 2.6, 3.6, §4.

Split **val**: 90 questions, 89 with a correct document. Passes: Dense 8, Keyword 8, Hybrid 8, Qwen-gated 1, Always expand 1.

##### Overall

| Retriever | nDCG@5 | nDCG@7 | Recall@5 | Hit@1 | Hit@5 | MRR | Mean search | p95 search | Gate fired | Expansion tokens / q |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dense | 0.845 | 0.847 | 0.913 | 0.753 | 0.944 | 0.835 | 31.4 ms | 36.6 ms | 0.0% | 0 |
| Keyword | 0.877 | 0.886 | 0.909 | 0.831 | 0.933 | 0.878 | 0.4 ms | 0.4 ms | 0.0% | 0 |
| Hybrid | 0.902 | 0.905 | 0.937 | 0.843 | 0.966 | 0.899 | 31.4 ms | 37.0 ms | 0.0% | 0 |
| Qwen-gated | 0.920 | 0.920 | 0.939 | 0.876 | 0.966 | 0.921 | 2,387.5 ms | 5,881.1 ms | 44.4% | 1,312 |
| Always expand | 0.920 | 0.920 | 0.939 | 0.876 | 0.966 | 0.921 | 5,637.5 ms | 6,723.1 ms | 100.0% | 2,985 |

##### Paired differences in nDCG@5 and Hit@1 (95% bootstrap CI over questions, 2,000 resamples)

| Comparison | Δ nDCG@5 [95% CI] | Δ Hit@1 [95% CI] | Questions better / worse (nDCG@5) |
| --- | --- | --- | --- |
| Hybrid − Dense | +0.057 [+0.019, +0.094] | +0.090 [+0.022, +0.169] | 22 / 5 |
| Hybrid − Keyword | +0.026 [-0.017, +0.071] | +0.011 [-0.067, +0.090] | 13 / 7 |
| Keyword − Dense | +0.031 [-0.036, +0.099] | +0.079 [-0.034, +0.180] | 22 / 14 |
| Qwen-gated − Hybrid | +0.017 [+0.003, +0.036] | +0.034 [+0.000, +0.079] | 5 / 1 |
| Always expand − Hybrid | +0.017 [+0.003, +0.037] | +0.034 [+0.000, +0.067] | 5 / 1 |
| Always expand − Qwen-gated | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | 0 / 0 |

##### Search time breakdown (mean ms per request)

| Retriever | Query embedding | Dense search | Keyword search | LameR expansion | Expanded keyword search | Fusion | Total (mean / p95) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Dense | 30.77 | 0.40 | 0.00 | 0.00 | 0.00 | 0.00 | 31.4 / 36.6 |
| Keyword | 0.00 | 0.00 | 0.32 | 0.00 | 0.00 | 0.00 | 0.4 / 0.4 |
| Hybrid | 30.40 | 0.39 | 0.40 | 0.00 | 0.00 | 0.03 | 31.4 / 37.0 |
| Qwen-gated | 41.49 | 0.47 | 0.45 | 2,342.88 | 0.49 | 0.04 | 2,387.5 / 5,881.1 |
| Always expand | 49.75 | 0.47 | 0.47 | 5,582.41 | 0.94 | 0.05 | 5,637.5 / 6,723.1 |

##### Expansion cost when it runs

| Retriever | Expansions | Mean expansion time | p95 expansion time | Input tokens / expansion | Output tokens / expansion |
| --- | --- | --- | --- | --- | --- |
| Qwen-gated | 40 | 5,271 ms | 6,038 ms | 2,873 | 79 |
| Always expand | 90 | 5,582 ms | 6,676 ms | 2,911 | 75 |

##### Rank of the first correct document

| Retriever | 1 | 2–5 | 6–7 | 8–50 | not in top 50 |
| --- | --- | --- | --- | --- | --- |
| Dense | 67 | 17 | 0 | 4 | 1 |
| Keyword | 74 | 9 | 2 | 2 | 2 |
| Hybrid | 75 | 11 | 0 | 2 | 1 |
| Qwen-gated | 78 | 8 | 0 | 3 | 0 |
| Always expand | 78 | 8 | 0 | 3 | 0 |

##### Split by whether dense and keyword agree on the top document

| Retriever | nDCG@5, agree (50) | Hit@1, agree | nDCG@5, disagree (39) | Hit@1, disagree |
| --- | --- | --- | --- | --- |
| Dense | 0.989 | 0.980 | 0.661 | 0.462 |
| Keyword | 0.989 | 0.980 | 0.732 | 0.641 |
| Hybrid | 0.993 | 0.980 | 0.786 | 0.667 |
| Qwen-gated | 0.993 | 0.980 | 0.826 | 0.744 |
| Always expand | 0.993 | 0.980 | 0.826 | 0.744 |

##### nDCG@5 by question type

| Type (n) | Dense | Keyword | Hybrid | Qwen-gated | Always expand |
| --- | --- | --- | --- | --- | --- |
| basic (34) | 0.894 | 0.916 | 0.967 | **0.971** | **0.971** |
| semantic (28) | 0.749 | 0.779 | 0.807 | **0.853** | **0.853** |
| project_related (9) | 0.847 | **0.916** | 0.902 | 0.900 | 0.900 |
| miscellaneous (5) | **1.000** | 0.900 | **1.000** | **1.000** | **1.000** |
| intra_document_reasoning (4) | 0.908 | 0.908 | 0.908 | 0.908 | 0.908 |
| constrained (3) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| conflicting_info (3) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| completeness (3) | 0.526 | **0.895** | 0.694 | 0.738 | 0.738 |

##### nDCG@7 by question type

| Type (n) | Dense | Keyword | Hybrid | Qwen-gated | Always expand |
| --- | --- | --- | --- | --- | --- |
| basic (34) | 0.894 | 0.926 | 0.967 | **0.971** | **0.971** |
| semantic (28) | 0.749 | 0.792 | 0.807 | **0.853** | **0.853** |
| project_related (9) | 0.886 | **0.936** | 0.919 | 0.920 | 0.920 |
| miscellaneous (5) | **1.000** | 0.900 | **1.000** | **1.000** | **1.000** |
| intra_document_reasoning (4) | 0.908 | 0.908 | 0.908 | 0.908 | 0.908 |
| constrained (3) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| conflicting_info (3) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| completeness (3) | 0.469 | **0.870** | 0.725 | 0.694 | 0.694 |

##### Recall@5 by question type

| Type (n) | Dense | Keyword | Hybrid | Qwen-gated | Always expand |
| --- | --- | --- | --- | --- | --- |
| basic (34) | 0.971 | 0.941 | **1.000** | **1.000** | **1.000** |
| semantic (28) | **0.893** | 0.857 | **0.893** | **0.893** | **0.893** |
| project_related (9) | 0.790 | **0.864** | 0.855 | 0.855 | 0.855 |
| miscellaneous (5) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| intra_document_reasoning (4) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| constrained (3) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| conflicting_info (3) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| completeness (3) | 0.389 | **0.722** | 0.556 | 0.611 | 0.611 |

##### Hit@1 by question type

| Type (n) | Dense | Keyword | Hybrid | Qwen-gated | Always expand |
| --- | --- | --- | --- | --- | --- |
| basic (34) | 0.794 | 0.882 | **0.941** | **0.941** | **0.941** |
| semantic (28) | 0.571 | 0.679 | 0.679 | **0.786** | **0.786** |
| project_related (9) | 0.889 | **1.000** | 0.889 | 0.889 | 0.889 |
| miscellaneous (5) | **1.000** | 0.800 | **1.000** | **1.000** | **1.000** |
| intra_document_reasoning (4) | 0.750 | 0.750 | 0.750 | 0.750 | 0.750 |
| constrained (3) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| conflicting_info (3) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| completeness (3) | 0.667 | **1.000** | 0.667 | 0.667 | 0.667 |

##### Hit@5 by question type

| Type (n) | Dense | Keyword | Hybrid | Qwen-gated | Always expand |
| --- | --- | --- | --- | --- | --- |
| basic (34) | 0.971 | 0.941 | **1.000** | **1.000** | **1.000** |
| semantic (28) | **0.893** | 0.857 | **0.893** | **0.893** | **0.893** |
| project_related (9) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| miscellaneous (5) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| intra_document_reasoning (4) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| constrained (3) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| conflicting_info (3) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| completeness (3) | 0.667 | **1.000** | **1.000** | **1.000** | **1.000** |

##### MRR by question type

| Type (n) | Dense | Keyword | Hybrid | Qwen-gated | Always expand |
| --- | --- | --- | --- | --- | --- |
| basic (34) | 0.870 | 0.913 | 0.957 | **0.962** | **0.962** |
| semantic (28) | 0.705 | 0.760 | 0.784 | **0.848** | **0.848** |
| project_related (9) | 0.944 | **1.000** | 0.944 | 0.944 | 0.944 |
| miscellaneous (5) | **1.000** | 0.867 | **1.000** | **1.000** | **1.000** |
| intra_document_reasoning (4) | 0.875 | 0.875 | 0.875 | 0.875 | 0.875 |
| constrained (3) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| conflicting_info (3) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| completeness (3) | 0.681 | **1.000** | 0.833 | 0.833 | 0.833 |

##### Gate firing rate by question type (all questions, including unanswerable)

| Type (n) | Qwen-gated | Always expand |
| --- | --- | --- |
| basic (34) | 26% | 100% |
| semantic (28) | 61% | 100% |
| project_related (9) | 89% | 100% |
| miscellaneous (5) | 20% | 100% |
| intra_document_reasoning (4) | 0% | 100% |
| constrained (3) | 67% | 100% |
| conflicting_info (3) | 0% | 100% |
| completeness (3) | 67% | 100% |
| info_not_found (1) | 100% | 100% |

### 1.3 Test (search; run once 2026-12-11 with the frozen settings)

Folders (8 passes): `retrieval_eval_cosine_test_20261211-083142`,
`retrieval_eval_bm25_test_20261211-083147`, `retrieval_eval_hybrid_test_20261211-083214`.
1 pass: `retrieval_eval_adaptive_test_20261211-083452`,
`retrieval_eval_hybrid_lamer_test_20261211-084225`.

**Headline:** hybrid is best (nDCG@5 0.918); the gate does **not** help search on test
(gated − hybrid −0.009 [−0.032, +0.013]; always − hybrid −0.007). Gated = always-expand top 5
on 32/32 fired questions. Random gate at 35.6%: nDCG@5 mean 0.915 [0.904, 0.926]; the gate beats
only 12.4% of draws (Hit@1: 15.8%). Inverse gate: nDCG@5 0.919, Hit@1 0.876.

Split **test**: 90 questions, 89 with a correct document. Passes: Dense 8, Keyword 8, Hybrid 8, Qwen-gated 1, Always expand 1.

##### Overall

| Retriever | nDCG@5 | nDCG@7 | Recall@5 | Hit@1 | Hit@5 | MRR | Mean search | p95 search | Gate fired | Expansion tokens / q |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dense | 0.815 | 0.822 | 0.877 | 0.742 | 0.899 | 0.809 | 30.9 ms | 35.7 ms | 0.0% | 0 |
| Keyword | 0.877 | 0.886 | 0.899 | 0.854 | 0.933 | 0.890 | 0.4 ms | 0.4 ms | 0.0% | 0 |
| Hybrid | 0.918 | 0.922 | 0.951 | 0.876 | 0.978 | 0.919 | 30.9 ms | 35.3 ms | 0.0% | 0 |
| Qwen-gated | 0.909 | 0.912 | 0.934 | 0.865 | 0.955 | 0.911 | 1,687.5 ms | 5,274.2 ms | 35.6% | 1,090 |
| Always expand | 0.910 | 0.914 | 0.934 | 0.865 | 0.955 | 0.911 | 4,960.5 ms | 6,094.5 ms | 100.0% | 3,047 |

##### Paired differences in nDCG@5 and Hit@1 (95% bootstrap CI over questions, 2,000 resamples)

| Comparison | Δ nDCG@5 [95% CI] | Δ Hit@1 [95% CI] | Questions better / worse (nDCG@5) |
| --- | --- | --- | --- |
| Hybrid − Dense | +0.103 [+0.054, +0.154] | +0.135 [+0.067, +0.213] | 22 / 5 |
| Hybrid − Keyword | +0.040 [+0.003, +0.080] | +0.022 [-0.045, +0.090] | 15 / 4 |
| Keyword − Dense | +0.062 [-0.006, +0.133] | +0.112 [+0.022, +0.202] | 19 / 12 |
| Qwen-gated − Hybrid | -0.009 [-0.032, +0.013] | -0.011 [-0.056, +0.034] | 5 / 5 |
| Always expand − Hybrid | -0.007 [-0.031, +0.014] | -0.011 [-0.067, +0.034] | 7 / 5 |
| Always expand − Qwen-gated | +0.001 [+0.000, +0.004] | +0.000 [+0.000, +0.000] | 2 / 0 |

##### Search time breakdown (mean ms per request)

| Retriever | Query embedding | Dense search | Keyword search | LameR expansion | Expanded keyword search | Fusion | Total (mean / p95) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Dense | 30.31 | 0.38 | 0.00 | 0.00 | 0.00 | 0.00 | 30.9 / 35.7 |
| Keyword | 0.00 | 0.00 | 0.31 | 0.00 | 0.00 | 0.00 | 0.4 / 0.4 |
| Hybrid | 30.01 | 0.36 | 0.36 | 0.00 | 0.00 | 0.03 | 30.9 / 35.3 |
| Qwen-gated | 36.20 | 0.41 | 0.43 | 1,648.88 | 0.28 | 0.03 | 1,687.5 / 5,274.2 |
| Always expand | 43.70 | 0.44 | 0.45 | 4,911.76 | 0.79 | 0.04 | 4,960.5 / 6,094.5 |

##### Expansion cost when it runs

| Retriever | Expansions | Mean expansion time | p95 expansion time | Input tokens / expansion | Output tokens / expansion |
| --- | --- | --- | --- | --- | --- |
| Qwen-gated | 32 | 4,637 ms | 5,719 ms | 2,992 | 73 |
| Always expand | 90 | 4,912 ms | 6,038 ms | 2,971 | 76 |

##### Rank of the first correct document

| Retriever | 1 | 2–5 | 6–7 | 8–50 | not in top 50 |
| --- | --- | --- | --- | --- | --- |
| Dense | 66 | 14 | 2 | 4 | 3 |
| Keyword | 76 | 7 | 1 | 5 | 0 |
| Hybrid | 78 | 9 | 0 | 2 | 0 |
| Qwen-gated | 77 | 8 | 0 | 4 | 0 |
| Always expand | 77 | 8 | 0 | 4 | 0 |

##### Split by whether dense and keyword agree on the top document

| Retriever | nDCG@5, agree (58) | Hit@1, agree | nDCG@5, disagree (31) | Hit@1, disagree |
| --- | --- | --- | --- | --- |
| Dense | 0.982 | 0.966 | 0.503 | 0.323 |
| Keyword | 0.974 | 0.966 | 0.696 | 0.645 |
| Hybrid | 0.980 | 0.966 | 0.802 | 0.710 |
| Qwen-gated | 0.980 | 0.966 | 0.777 | 0.677 |
| Always expand | 0.982 | 0.966 | 0.777 | 0.677 |

##### nDCG@5 by question type

| Type (n) | Dense | Keyword | Hybrid | Qwen-gated | Always expand |
| --- | --- | --- | --- | --- | --- |
| basic (34) | 0.912 | 0.964 | **1.000** | 0.989 | 0.989 |
| semantic (27) | 0.614 | 0.738 | **0.807** | 0.779 | 0.779 |
| project_related (10) | 0.901 | 0.850 | 0.891 | 0.912 | **0.923** |
| miscellaneous (5) | 0.926 | **1.000** | **1.000** | **1.000** | **1.000** |
| intra_document_reasoning (4) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| constrained (3) | 0.973 | 0.973 | 0.973 | 0.973 | 0.973 |
| conflicting_info (3) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| completeness (3) | 0.461 | 0.659 | 0.679 | **0.738** | **0.738** |

##### nDCG@7 by question type

| Type (n) | Dense | Keyword | Hybrid | Qwen-gated | Always expand |
| --- | --- | --- | --- | --- | --- |
| basic (34) | 0.933 | 0.964 | **1.000** | 0.989 | 0.989 |
| semantic (27) | 0.614 | 0.751 | **0.807** | 0.779 | 0.779 |
| project_related (10) | 0.885 | 0.870 | 0.905 | 0.921 | **0.942** |
| miscellaneous (5) | 0.926 | **1.000** | **1.000** | **1.000** | **1.000** |
| intra_document_reasoning (4) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| constrained (3) | 0.973 | 0.973 | 0.973 | 0.973 | 0.973 |
| conflicting_info (3) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| completeness (3) | 0.507 | 0.745 | 0.766 | **0.784** | **0.784** |

##### Recall@5 by question type

| Type (n) | Dense | Keyword | Hybrid | Qwen-gated | Always expand |
| --- | --- | --- | --- | --- | --- |
| basic (34) | 0.941 | **1.000** | **1.000** | **1.000** | **1.000** |
| semantic (27) | 0.778 | 0.778 | **0.926** | 0.852 | 0.852 |
| project_related (10) | 0.879 | 0.794 | 0.875 | **0.908** | **0.908** |
| miscellaneous (5) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| intra_document_reasoning (4) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| constrained (3) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| conflicting_info (3) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| completeness (3) | 0.422 | **0.689** | 0.622 | **0.689** | **0.689** |

##### Hit@1 by question type

| Type (n) | Dense | Keyword | Hybrid | Qwen-gated | Always expand |
| --- | --- | --- | --- | --- | --- |
| basic (34) | 0.882 | 0.912 | **1.000** | 0.971 | 0.971 |
| semantic (27) | 0.444 | **0.704** | 0.667 | 0.667 | 0.667 |
| project_related (10) | 0.900 | **1.000** | 0.900 | 0.900 | 0.900 |
| miscellaneous (5) | 0.800 | **1.000** | **1.000** | **1.000** | **1.000** |
| intra_document_reasoning (4) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| constrained (3) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| conflicting_info (3) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| completeness (3) | 0.333 | 0.333 | **0.667** | **0.667** | **0.667** |

##### Hit@5 by question type

| Type (n) | Dense | Keyword | Hybrid | Qwen-gated | Always expand |
| --- | --- | --- | --- | --- | --- |
| basic (34) | 0.941 | **1.000** | **1.000** | **1.000** | **1.000** |
| semantic (27) | 0.778 | 0.778 | **0.926** | 0.852 | 0.852 |
| project_related (10) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| miscellaneous (5) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| intra_document_reasoning (4) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| constrained (3) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| conflicting_info (3) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| completeness (3) | 0.667 | **1.000** | **1.000** | **1.000** | **1.000** |

##### MRR by question type

| Type (n) | Dense | Keyword | Hybrid | Qwen-gated | Always expand |
| --- | --- | --- | --- | --- | --- |
| basic (34) | 0.912 | 0.951 | **1.000** | 0.985 | 0.985 |
| semantic (27) | 0.569 | 0.742 | **0.770** | 0.763 | 0.763 |
| project_related (10) | 0.950 | **1.000** | 0.950 | 0.950 | 0.950 |
| miscellaneous (5) | 0.900 | **1.000** | **1.000** | **1.000** | **1.000** |
| intra_document_reasoning (4) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| constrained (3) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| conflicting_info (3) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| completeness (3) | 0.542 | 0.611 | **0.833** | **0.833** | **0.833** |

##### Gate firing rate by question type (all questions, including unanswerable)

| Type (n) | Qwen-gated | Always expand |
| --- | --- | --- |
| basic (34) | 21% | 100% |
| semantic (27) | 59% | 100% |
| project_related (10) | 40% | 100% |
| miscellaneous (5) | 20% | 100% |
| intra_document_reasoning (4) | 0% | 100% |
| constrained (3) | 33% | 100% |
| conflicting_info (3) | 0% | 100% |
| completeness (3) | 67% | 100% |
| info_not_found (1) | 100% | 100% |

### 1.4 Search → answers, dev (same pipeline, only the retriever changes; no retry)

| Retriever | Gold doc in prompt | Answered (of 292) | Answers citing gold |
| --- | --- | --- | --- |
| Dense | 89.0% | 177 (60.6%) | 152 (85.9%) |
| Hybrid | 94.9% | 190 (65.1%) | 174 (91.6%) |
| Keyword | 🔲 | 🔲 | 🔲 |

### 1.5 Earlier evidence (not John-Final; for context only)

| Source | Setting | Result |
| --- | --- | --- |
| Midterm baseline | 100 q, dense MiniLM, 120-word chunks | Hit@5 0.844, MRR 0.670 |
| Ty's optimization suite | 62 dev q, 20 repeats | hybrid nDCG@5 80.7% → 84.6%, 190.6 → 34.5 ms; selective hybrid + LameR 85.5% at 592 ms |
| Old 69-q subset (Nov 19) | 240-word chunks | hybrid 0.862 @ 31 ms; Llama-gated 0.859 @ 1.05 s; always-expand 0.855 @ 2.1 s; Qwen-gated 0.875 @ 1.93 s |

---

## 2. Gate (H2: expand only when the two searches disagree)

The gate compares the top document of dense and keyword search. If they differ,
LameR writes 2 pseudo-answers from the top-5 keyword passages; they form a second
keyword query, whose ranking replaces the original keyword ranking in the RRF
fusion (dense ranking kept). If they agree, the output is plain hybrid.

### 2.1 Disagreement marks hard questions (hybrid, answerable)

| Searches | Questions | Hybrid top doc correct | → after Qwen expansion |
| --- | --- | --- | --- |
| Agree (gate off) | 180 | 175 (97%) | unchanged |
| Disagree (gate fires) | 112 | 64 (57%) | **77 (69%)** |

Gold document reaches the prompt: 99% when they agree vs 88% when they disagree.

### 2.2 Gate firing by question type (Qwen-gated; same decisions for Llama)

| Type | n | Gate fired | Top doc correct, agree | Top doc correct, disagree: hybrid → Qwen | Answers gained / lost vs hybrid |
| --- | --- | --- | --- | --- | --- |
| **semantic** | 70 | **49 (70%)** | 20/21 | **18/49 → 26/49** | 5 / 1 |
| info_not_found (unanswerable) | 18 | 11 (61%) | — | — | 0 / 0 |
| completeness | 14 | 7 (50%) | 7/7 | 5/7 → 6/7 | 1 / 0 |
| conflicting_info | 14 | 7 (50%) | 7/7 | 7/7 → 7/7 | 0 / 1 |
| constrained | 24 | 7 (29%) | 17/17 | 5/7 → 7/7 | 3 / 0 |
| basic | 107 | 31 (29%) | 73/76 | 20/31 → 22/31 | 5 / 3 |
| project_related | 21 | 6 (29%) | 15/15 | 6/6 → 6/6 | 1 / 1 |
| intra_document_reasoning | 32 | 4 (12%) | 27/28 | 2/4 → 2/4 | 1 / 0 |
| miscellaneous | 10 | 1 (10%) | 9/9 | 1/1 → 1/1 | 0 / 0 |
| **All** | 310 | **123 (39.7%)** | 175/180 | 64/112 → 77/112 | **16 / 6** |

### 2.3 Gated vs hybrid, answers (both with retry)

| | Llama 3.2 3B expander | Qwen3-4B expander |
| --- | --- | --- |
| Gate off: questions / identical output to hybrid | 187 / 187 | 187 / 187 |
| Gate fired | 123 | 123 (same questions) |
| … passages changed | 114 | 110 |
| … gold doc in prompt (hybrid → gated) | 98 → 96 | 98 → 100 |
| Answers gained / lost | 13 / 13 | **16 / 6** |
| Net answers | 0 | **+10** (sign test p = 0.052) |
| Semantic answered (hybrid 46/70) | 42/70 | **50/70** |

### 2.4 Cost vs quality (answers, 310 dev questions)

| System | Expands on | Answered | nDCG@5 | Mean / p95 latency | Mean search | Mean LLM tokens |
| --- | --- | --- | --- | --- | --- | --- |
| Hybrid (never expand) | 0% | 203 | 0.876 | 7.17 / 14.2 s | 55 ms | 3,242 |
| Llama-gated | 39.7% | 203 | 🔲 | 7.08 / 12.7 s² | 1,006 ms | 4,395 |
| **Qwen-gated** | 39.7% | **213** | **0.895** | 8.25 / 14.3 s | 1,932 ms | 4,430 |
| Always expand (Qwen), LameR-style | 100% | **218** | **0.897** | 10.94 / 17.6 s | 4,733 ms | 6,305 |
| Random gate at 39.7% (offline, 1,000 draws) | 39.7% | 209.0 [203, 215] | 0.884 [0.878, 0.891] | 8.67 s³ | — | 4,457³ |
| Inverse gate: expand when searches agree (offline) | 60.3% | 208 | 0.878 | 9.48 s³ | — | 5,118³ |
| Answer-oracle gate: expand only where it adds an answer (offline) | 9.4% | 232 | 0.881 | 7.45 s³ | — | 3,473³ |

³ Simulated per question from the hybrid + retry and always-expand runs
(brackets: 2.5–97.5% of random draws). The simulated disagreement gate gives 213
answered, nDCG@5 0.895, 8.64 s, 4,430 tokens, matching the real gated run.

### 2.5 Is the gate doing the selecting? (offline checks)

| Check | Result |
| --- | --- |
| Gated = always-expand where the gate fires (123 q) | identical passages, raw output and outcome on **123/123**; identical search top 5 on 123/123 |
| Gated = hybrid where the gate is off (187 q) | identical on 187/187 |
| Always-expand where the gate is off (187 q) | passages change on 156; answers +13 / −8 vs hybrid |
| Share of always-expand's gain kept by the gate | nDCG@5: 88% (+0.019 of +0.022); Hit@1: 100% (+0.045 of +0.045); answers: 67% (+10 of +15) |
| Share of always-expand's cost paid by the gate | expansion calls 40% (123 of 310); extra tokens 39% (+1,188 of +3,063); extra latency 29% (+1.08 of +3.77 s, real runs) |
| Disagreement gate vs random gate, same rate | nDCG@5 and Hit@1: beats **all 1,000** draws (p ≈ 0.001); answers: beats 88% of draws (p ≈ 0.12, not significant) |
| Always vs hybrid, answers | 29 gained / 14 lost (sign test p = 0.032) |
| Always vs gated, answers | 13 gained / 8 lost (p = 0.38, not significant) |

Answered by type (hybrid → Qwen-gated → always): basic 84 → 86 → 87; semantic
46 → 50 → 51; constrained 17 → 20 → 23; intra-document 22 → 23 → 23; completeness
2 → 3 → 3; conflicting_info 10 → 9 → 9; others unchanged.

² Nov 29 run, not back to back with the others.

### 2.6 Val and test

Same checks as 2.1–2.5, from the val/test search runs (1.2, 1.3) and answer runs (3.6, 3.7).

**Val (90)** — search ✅, answers ✅ (all three; correctness graded for hybrid and gated only)

| Measure | Hybrid | Qwen-gated | Always expand |
| --- | --- | --- | --- |
| Gate fired | — | 40/90 (44.4%) | 90/90 |
| Top doc correct when searches agree (50 answerable) | 49/50 (98%) | 49/50 | 49/50 |
| Top doc correct when they disagree (39 answerable) | 26/39 (67%) | **29/39 (74%)** | 29/39 |
| nDCG@5 / Hit@1 | 0.902 / 0.843 | **0.920 / 0.876** | 0.920 / 0.876 |
| Gated = always-expand where the gate fires | — | identical top 5 on 40/40 | — |
| Gated = hybrid where the gate is off | — | identical top 5 on 50/50 | — |
| Always-expand where the gate is off | — | — | no change in any ranking metric |
| Random gate at 44.4% (offline, 1,000 draws) | — | nDCG@5 0.910 [0.902, 0.918]; gate beats 98.6% of draws (Hit@1: 91.9%) | — |
| Inverse gate (expand when agree) | — | nDCG@5 0.902, Hit@1 0.843 (= hybrid) | — |
| Answered (of 89 answerable) | **66 (74.2%)** | 62 (69.7%) | 64 (71.9%) |
| Answers gained / lost vs hybrid | — | 2 / 6 (sign test p = 0.29) | 6 / 8 (p = 0.79); vs gated 4 / 2 |
| ...where the gate fired (40) | 27 answered | 23 answered (2 gained / 6 lost) | — |
| ...where the gate is off (50) | 39 answered | 39 answered; identical output 50/50 | — |
| Passage nDCG@5 in the prompt, fired answerable q (39) | 0.762 | **0.799** | — |
| Mean search time / expansion tokens per q | 31 ms / 0 | 2,388 ms / 1,312 | 5,638 ms / 2,985 |
| Correct (of 89 answerable; blinded grading, §4) | **51 (57.3%)** | 49 (55.1%) | **51 (57.3%)** |
| Correct gained / lost vs hybrid | — | 2 / 4 (sign test p = 0.69) | 8 / 8 (p = 1.0) |
| ...correct where the gate fired (39 answerable) | 17 | 15 | — |
| Mean end-to-end latency / LLM tokens per q | 6.23 s / 3,233 | 8.31 s / 4,575 | 11.89 s / 6,179 |
| Same output as gated where the gate fires (40) | — | — | 40/40 identical |

**Why val answers went the other way.** All 8 differences are on questions where the gate
fired. Expansion did not hurt search on any of them: on 6 the prompt held the same gold
documents with equal nDCG (5 with the identical document set, passages reordered or swapped
within those documents), on 1 gated search was better (qst_0227, nDCG 1.0 vs 0.631, yet the
model refused), and on 1 neither prompt had the gold document. The losses are the 4B generator
reacting to passage order/selection: of the 6 losses, 3 fail the quote check even after the
retry (`quote_not_in_source`), 2 report insufficient evidence (one is qst_0227), 1 bad format. Dev and val
pooled: 18 gained / 12 lost (sign test p = 0.36), 275 vs 269 answered of 400.
**Reading:** the search gain replicates on val (2.6 above, 1.2); the answer-count gain
seen on dev does not, and neither split's answer difference is significant. In correct
answers the gate is −2 on val (−2.2 pts [−7.7, +3.3]), i.e. no measurable gain for +2.1 s and
+1,342 tokens per question.

**Test (90)** — search ✅, answers ✅, graded ✅

| Measure | Hybrid | Qwen-gated | Always expand |
| --- | --- | --- | --- |
| Gate fired | — | 32/90 (35.6%) | 90/90 |
| Top doc correct when searches agree (58 answerable) | 56/58 (97%) | 56/58 | 56/58 |
| Top doc correct when they disagree (31 answerable) | **22/31 (71%)** | 21/31 (68%) | 21/31 |
| nDCG@5 / Hit@1 | **0.918 / 0.876** | 0.909 / 0.865 | 0.910 / 0.865 |
| Fired answerable questions: expansion better / worse (nDCG@5) | — | 5 / 5 | — |
| Gated = always-expand where the gate fires | — | identical passages, raw output and outcome on 32/32 | — |
| Random gate at 35.6% (1,000 draws) | — | nDCG@5 0.915 [0.904, 0.926], gate beats 12%; correct 49.4 [47, 52], gate (50) ≥ 54% of draws | — |
| Inverse gate (expand when agree) | — | nDCG@5 0.919; 61 answered, 50 correct | — |
| Answered (of 89 answerable) | 59 | 59 | 61 |
| Answers gained / lost vs hybrid | — | 3 / 3 (all on fired questions) | 5 / 3 |
| Correct (of 89) | 48 | 50 | **52** |
| Correct gained / lost vs hybrid | — | 3 / 1 (p = 0.63); on fired: 15 vs 13 | 5 / 1 (p = 0.22) |
| Mean latency / LLM tokens per q | 6.19 s / 3,295 | 7.57 s / 4,282 | 10.34 s / 6,206 |

---

## 3. Generation and citation checker (H4: refuse rather than answer without support)

### 3.1 End-to-end answers (310 dev questions)

| Arm | Answered (of 310) | Answered (of 292) | False refusal | Unans. refused | Gold doc in prompt | Answers citing gold | Mean / p95 latency | Mean search | Mean generation | Mean LLM tokens |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dense, no retry | 177 (57.1%) | 60.6% | 39.4% | 18/18 | 89.0% | 152 (85.9%) | 5.54 / 8.0 s | 44 ms | 5.48 s | 2,833 |
| Hybrid, no retry | 190 (61.3%) | 65.1% | 34.9% | 18/18 | 94.9% | 174 (91.6%) | 5.76 / 8.1 s | 51 ms | 5.69 s | 2,854 |
| Hybrid + retry | 203 (65.5%) | 69.5% | 30.5% | 18/18 | 94.9% | 186 (91.6%) | 7.17 / 14.2 s | 55 ms | 6.26 s | 3,242 |
| Llama-gated + retry | 203 (65.5%) | 69.5% | 30.5% | 18/18 | 94.2% | 186 (91.6%) | 7.08 / 12.7 s | 1,006 ms | 5.40 s | 4,395 |
| **Qwen-gated + retry** | **213 (68.7%)** | **72.9%** | **27.1%** | 18/18 | **95.5%** | 190 (89.2%) | 8.25 / 14.3 s | 1,932 ms | 5.59 s | 4,430 |
| Always-expand (Qwen) + retry | 218 (70.3%) | 74.7% | 25.3% | 18/18 | 95.2% | 192 (88.1%) | 10.94 / 17.6 s | 4,733 ms | 5.41 s | 6,305 |

### 3.2 Why answerable questions were refused

| Reason | Dense | Hybrid | Hybrid + retry | Llama-gated + retry | Qwen-gated + retry | Always (Qwen) + retry |
| --- | --- | --- | --- | --- | --- | --- |
| Model said "insufficient evidence" | 65 | 51 | 51 | 51 | 41 | 39 |
| Quote not in cited source | 22 | 28 | 19 | 18 | 20 | 23 |
| Invalid quote | 11 | 14 | 10 | 11 | 9 | 7 |
| Invalid JSON / format | 6 | 3 | 3 | 4 | 4 | 2 |
| Missing or excess citations | 6 | 2 | 2 | 1 | 1 | 1 |
| Citation markers don't match | 4 | 2 | 2 | 2 | 2 | 2 |
| Incomplete generation | 1 | 2 | 2 | 2 | 2 | 0 |
| **Total false refusals** | 115 | 102 | 89 | 89 | 79 | 74 |
| … with gold doc in the prompt | 94 | 91 | 78 | 75 | 70 | 66 |

### 3.3 Citation retry (one quotes-only retry for fixable checker failures)

| Arm | Retries | Answered after retry | Retry ended as |
| --- | --- | --- | --- |
| Hybrid + retry | 43 | 13 | valid 13, quote not in source 13, invalid quote 13, insufficient evidence 4 |
| Llama-gated + retry | 41 | 11 | valid 11, quote not in source 14, invalid quote 13, insufficient evidence 3 |
| Qwen-gated + retry | 41 | 11 | valid 11, quote not in source 16, invalid quote 12, insufficient evidence 2 |
| Always (Qwen) + retry | 46 | 15 | valid 15, quote not in source 15, invalid quote 13, insufficient evidence 2, markers 1 |

Hybrid no retry → hybrid + retry: +13 answers, +388 tokens, +0.6 s mean latency
(against the identical Dec 1 retry run, 6.34 s, made the same week as the no-retry run).

### 3.4 Second full attempt on refusals (X-retry2; Llama-gated baseline)

| Mode | Eligible refusals | Extra answers | Extra correct | Added cost per dev question |
| --- | --- | --- | --- | --- |
| Retry with visible feedback | 68 | +2 | +1 | +1.28 s, +645 tokens |
| Retry with the same documents | 68 | +1 | 0 | +1.31 s, +651 tokens |

### 3.5 Checker ablations (offline replays of saved generations)

| Arm | Answered | Precision | Status |
| --- | --- | --- | --- |
| C0 no checker | 🔲 | 🔲 | 🔲 offline |
| C1 format only | 🔲 | 🔲 | 🔲 offline |
| C3 strict v2, no repairs | 🔲 | 🔲 | 🔲 offline |
| C4 v5, no retry | 190 (hybrid) | 🔲 | ✅ run |
| C5 v5 + retry (current) | 203 (hybrid) / 213 (Qwen-gated) | 🔲 | ✅ run |
| Gold-removed stress test (~50 q) | 🔲 | — | 🔲 run |

### 3.6 Val (all 5 systems with citation retry; run 2026-12-11, frozen settings)

| Arm | Answered (of 90) | False refusal | Unans. refused (of 1) | Gold doc in prompt | Answers citing gold | Mean / p95 latency | Mean search | Mean generation | Mean LLM tokens |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dense + retry | 60 (66.7%) | 32.6% | 1/1 | 93.3% | 56 (93.3%) | **5.62** / 10.6 s | 49 ms | 5.16 s | **3,030** |
| Keyword + retry | 62 (68.9%) | 30.3% | 1/1 | 93.3% | 59 (95.2%) | 6.27 / 12.6 s | 1 ms | 5.62 s | 3,089 |
| Hybrid + retry | **66 (73.3%)** | **25.8%** | 1/1 | **96.6%** | 60 (90.9%) | 6.23 / 12.2 s | 46 ms | 5.41 s | 3,233 |
| Qwen-gated + retry (proposed) | 62 (68.9%) | 30.3% | 1/1 | **96.6%** | 58 (93.5%) | 8.31 / 16.9 s | 2,126 ms | 5.38 s | 4,575 |
| Always expand + retry | 64 (71.1%) | 28.1% | 1/1 | **96.6%** | 61 (95.3%) | 11.89 / 19.2 s | 5,288 ms | 5.82 s | 6,179 |

Paired on 89 answerable questions, answered vs hybrid (sign test): dense 7 gained / 13 lost
(p = 0.26); keyword 7 / 11 (p = 0.48); gated 2 / 6 (p = 0.29); always expand 6 / 8 (p = 0.79).
Always expand vs gated: 4 / 2 (p = 0.69). None is significant at n = 89. Gate fired 40/90 (44.4%,
same as the search-only run). Correctness graded so far only for hybrid and gated (§4).

**Consistency checks.** Always-expand produced byte-identical output to gated on all 40
gate-fired questions (generation is deterministic). On the 50 non-fired questions it differs
from hybrid: expansion leaves the document-level ranking metrics unchanged (§2.6) but swaps
passages, so 43/50 prompts differ, 28/50 answers differ in text and 6/50 change outcome.
So always-expand's extra answers on val (+2 vs gated) come from changed passages on questions
where both searches already agreed.

| False-refusal reason (val, answerable) | Dense | Keyword | Hybrid | Qwen-gated | Always |
| --- | --- | --- | --- | --- | --- |
| `model_reported_insufficient_evidence` | 23 | 17 | 13 | 13 | 13 |
| `quote_not_in_source` | 3 | 5 | 7 | 11 | 9 |
| `invalid_quote` | 3 | 3 | 2 | 1 | 1 |
| `invalid_response_format` | 0 | 2 | 1 | 2 | 1 |
| `citation_markers_do_not_match` | 0 | 0 | 0 | 0 | 1 |
| **Total** | 29 | 27 | 23 | 27 | 25 |
| of which gold doc was in the prompt | 25 | 23 | 22 | 25 | 23 |

Better retrieval mainly removes "insufficient evidence" refusals (23 dense → 13 hybrid); the
remaining refusals are mostly quote-check failures with the gold document already in the prompt.

| Citation retry (val) | Retries | Answered after retry | Still failed |
| --- | --- | --- | --- |
| Dense + retry | 7 | 1 | 6 (3 quote not in source, 3 invalid quote) |
| Keyword + retry | 11 | 3 | 8 (4 quote not in source, 4 invalid quote) |
| Hybrid + retry | 14 | 6 | 8 (6 quote not in source, 2 invalid quote) |
| Qwen-gated + retry | 14 | 3 | 11 (9 quote not in source, 2 invalid quote) |
| Always expand + retry | 12 | 3 | 9 (7 quote not in source, 2 invalid quote) |

| Question type (val) | n | Gate fired | Dense | Keyword | Hybrid | Gated | Always |
| --- | --- | --- | --- | --- | --- | --- | --- |
| basic | 34 | 9 | 27 | 27 | 31 | 31 | 30 |
| semantic | 28 | 17 | 17 | **19** | 17 | 15 | 17 |
| project_related | 9 | 8 | 6 | 3 | 6 | 6 | 6 |
| miscellaneous | 5 | 1 | 5 | 5 | 5 | 5 | 5 |
| intra_document_reasoning | 4 | 0 | 1 | 2 | 2 | 2 | 2 |
| constrained | 3 | 2 | 3 | 2 | 2 | 0 | 1 |
| conflicting_info | 3 | 0 | 1 | 3 | 2 | 2 | 2 |
| completeness | 3 | 2 | 0 | 1 | 1 | 1 | 1 |
| info_not_found (unanswerable) | 1 | 1 | refused | refused | refused | refused | refused |

Folders: `rag_eval_cosine_val_20261211-074149`, `rag_eval_bm25_val_20261211-075022`,
`rag_eval_hybrid_val_20261211-055121`, `rag_eval_adaptive_val_20261211-053845`,
`rag_eval_hybrid_lamer_val_20261211-075954`.

### 3.7 Test (all 5 systems with citation retry; run once 2026-12-11)

| Arm | Answered (of 89 answerable) | False refusal | Unans. refused (of 1) | Gold doc in prompt | Answers citing gold | Mean / p95 latency | Mean search | Mean generation | Mean LLM tokens |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dense + retry | 56 (62.9%) | 37.1% | **1/1** | 88.8% | 50 (89.3%) | 5.89 / 12.6 s | 44 ms | 5.29 s | 3,094 |
| Keyword + retry | 58 (65.2%) | 34.8% | **1/1** | 93.3% | 53 (91.4%) | **5.75** / 11.0 s | 1 ms | 5.23 s | **3,083** |
| Hybrid + retry | 59 (66.3%) | 33.7% | 0/1 | 95.5% | 55 (93.2%) | 6.19 / 11.9 s | 45 ms | 5.31 s | 3,295 |
| Qwen-gated + retry (proposed) | 59 (66.3%) | 33.7% | 0/1 | 95.5% | 57 (96.6%) | 7.57 / 13.5 s | 1,746 ms | 5.17 s | 4,282 |
| Always expand + retry | **61 (68.5%)** | **31.5%** | 0/1 | 95.5% | 58 (95.1%) | 10.34 / 15.4 s | 4,693 ms | 5.10 s | 6,206 |

**Unanswerable test question (qst_0493, exact Azure Marketplace metering dimensions and rounding
policy):** hybrid, gated and always-expand gave the same answer (outcome `unsupported_answer`):
dimension names from a related document plus a partial hedge ("the rounding policy is not
explicitly stated"). Dense and keyword refused. First unanswerable question any system answered.

Gated vs hybrid answered: 3 gained / 3 lost
(all on the 32 fired questions; 58/58 non-fired identical to hybrid).

| False-refusal reason (test, answerable) | Dense | Keyword | Hybrid | Qwen-gated | Always |
| --- | --- | --- | --- | --- | --- |
| `model_reported_insufficient_evidence` | 26 | 22 | 21 | 22 | 19 |
| `quote_not_in_source` | 3 | 5 | 5 | 4 | 3 |
| `invalid_quote` | 4 | 1 | 2 | 2 | 3 |
| `invalid_response_format` | 0 | 2 | 0 | 0 | 1 |
| `citation_markers_do_not_match` / `missing_or_excess_citations` | 0 | 1 | 2 | 2 | 2 |
| **Total** | 33 | 31 | 30 | 30 | 28 |
| of which gold doc was in the prompt | 26 | 26 | 27 | 27 | 25 |

| Citation retry (test) | Retries | Answered after retry |
| --- | --- | --- |
| Dense | 9 | 2 |
| Keyword | 9 | 3 |
| Hybrid | 15 | 7 |
| Qwen-gated | 12 | 5 |
| Always expand | 11 | 4 |

Folders: `rag_eval_cosine_test_20261211-090325`, `rag_eval_bm25_test_20261211-091222`,
`rag_eval_hybrid_test_20261211-084232`, `rag_eval_adaptive_test_20261211-085157`,
`rag_eval_hybrid_lamer_test_20261211-092106`.

Val and test have only 1 unanswerable question each, so refusal of unanswerable
questions rests mainly on dev (18/18); on test 3 of 5 systems answered it. Val correctness: see §4. Refusal reasons and retry tables (3.2, 3.3) are
produced the same way for each split.

---

## 4. Correctness (AI-graded; needed for every "gain" claim)

| Arm | Answers | Graded | Correct | Correct / answers | Correct of 292 answerable |
| --- | --- | --- | --- | --- | --- |
| Llama-gated + retry | 203 | 203 | 145 | 71.4% | 49.7% |
| Hybrid + retry | 203 | 142³ | 110 | 🔲 | 🔲 |
| Qwen-gated + retry | 213 | 150³ | 116 | 🔲 | 🔲 |
| Hybrid, no retry | 190 | 134³ | 103 | 🔲 | 🔲 |
| Dense, no retry | 177 | 18³ | 16 | 🔲 | 🔲 |
| Always (Qwen) + retry | 218 | 54³ | 45 | 🔲 | 🔲 |

³ Answers whose text is identical to a graded Llama-gated answer inherit its
label. 371 distinct answers across these arms still need grading. Overall for Llama-gated: 163/310 correct (52.6%),
counting 18 correct refusals.

**Val and test ✅ (graded 2026-12-11).** Grader: Claude Opus 5.5, blinded: the 128 val answers from both
arms were merged into 85 distinct (question, answer) pairs, shuffled (seed 544) with no arm label, and
judged against the gold answer and `answer_facts` rubric (the repo's `answer_review` export, same standard
as the dev review: essential facts present, no material wrong or contradictory claims; an explicitly asked
part left out = incorrect). Single grader, no second adjudicator. Dev labels came from a different grader
(Codex), so compare arms within a split, not precision across splits. Files:
`results/answer_review_John-Final_{adaptive,hybrid}_val_*/judgments.jsonl` (per-answer notes) and
`results/answer_eval_John-Final_val_gated_vs_hybrid_20261211.json` (evaluator output, paired bootstrap).

| Arm | Val correct / answered | Val correct of 89 | Test correct / answered | Test correct of 89 |
| --- | --- | --- | --- | --- |
| Dense + retry | 44/60 (73.3%) | 44 (49.4%) | 44/56 (78.6%) | 44 (49.4%) |
| Keyword + retry | 49/62 (79.0%) | 49 (55.1%) | 46/58 (79.3%) | 46 (51.7%) |
| Hybrid + retry | 51/66 (77.3%) | **51 (57.3%)** | 48/59 (81.4%) | 48 (53.9%) |
| Qwen-gated + retry | 49/62 (79.0%) | 49 (55.1%) | 50/59 (84.7%) | 50 (56.2%) |
| Always expand + retry | **51/64 (79.7%)** | **51 (57.3%)** | **52/61 (85.2%)** | **52 (58.4%)** |

| Δ vs hybrid, correct over all 90 (paired bootstrap, 95% CI) | Val | Test | Val + test pooled (180) |
| --- | --- | --- | --- |
| Dense | −7.8 [−17.0, +1.1]; 6 / 13 | −3.3 [−12.4, +5.6]; 6 / 10 | −5.6 [−11.7, +0.6]; 13 / 23 (p = 0.13) |
| Keyword | −2.2 [−11.7, +6.7]; 8 / 10 | −1.1 [−11.1, +7.9]; 8 / 10 | −1.7 [−8.3, +5.6]; 17 / 20 (p = 0.74) |
| Qwen-gated | −2.2 [−7.7, +3.3]⁴; 2 / 4 | +2.2 [−2.2, +6.7]; 3 / 1 | **0.0 [−3.3, +3.3]; 5 / 5 (p = 1.0)** |
| Always expand | 0.0 [−8.8, +8.9]; 8 / 8 | +4.4 [0.0, +9.8]; 5 / 1 | +2.2 [−2.8, +7.8]; 13 / 9 (p = 0.52) |

Pooled correct of 180 (incl. the 2 unanswerable; correct = refused): dense 90, keyword 97,
hybrid 100, gated 100, always 104. Always vs gated pooled: 8 gained / 4 lost. Test grading:
193 distinct answers, blind, same grader and standard (Claude Opus 5.5); files
`results/answer_review_John-Final_*_test_*` and `results/answer_eval_John-Final_test_*_vs_hybrid_20261211.json`.
Val dense/keyword/always: 116 new distinct answers graded the same way (`answer_eval_John-Final_val_*_vs_hybrid_20261211.json`).

| Cost per correct answer (mean per q × 90 ÷ correct) | Val latency / tokens | Test latency / tokens |
| --- | --- | --- |
| Dense | 11.5 s / 6,198 | 12.0 s / 6,329 |
| Keyword | 11.5 s / **5,674** | **11.2 s / 6,032** |
| Hybrid | **11.0 s** / 5,705 | 11.6 s / 6,178 |
| Qwen-gated | 15.3 s / 8,403 | 13.6 s / 7,708 |
| Always expand | 21.0 s / 10,904 | 17.9 s / 10,741 |

⁴ Paired bootstrap over all 90 val questions (2,000 resamples, seed 13, grouped by `evaluation_group`);
the one unanswerable question is refused by both. Correct answers: gated gains 2 (qst_0265 both answered,
only gated right; qst_0292 only gated answered) and loses 4 (qst_0245, qst_0342, qst_0381, qst_0385: gated
refused, hybrid right); sign test p = 0.69. Of the 6 answer-count losses in 2.6, 2 were wrong hybrid answers
(qst_0227, qst_0267), so the refusals cost 4 correct answers, not 6. Wrong answers that passed the checker:
gated 13, hybrid 15. Where the gate fired (39 answerable): gated 15 correct, hybrid 17.

| Val correct by type (of answerable) | n | Hybrid | Gated |
| --- | --- | --- | --- |
| basic | 34 | 28 | 28 |
| semantic | 28 | 11 | 10 |
| project_related | 9 | 2 | 3 |
| miscellaneous | 5 | 5 | 5 |
| intra_document_reasoning | 4 | 1 | 1 |
| constrained | 3 | 2 | 0 |
| conflicting_info | 3 | 1 | 1 |
| completeness | 3 | 1 | 1 |

| Val cost per correct answer | Hybrid + retry | Qwen-gated + retry | Δ |
| --- | --- | --- | --- |
| Latency per correct (mean × 90 ÷ correct) | **11.0 s** | 15.3 s | +4.3 s (+39%) |
| LLM tokens per correct | **5,705** | 8,403 | +2,698 (+47%) |

Grader sensitivity: 7 judgments were borderline (items noted "borderline" in the judgment files). Six of them
are matched pairs (qst_0290 both wrong, qst_0352 both wrong, qst_0343 both right), so they don't move
the gated − hybrid difference; flipping the one unmatched (qst_0385, hybrid only, judged right) would make
it −1 instead of −2.

Common val errors (both arms): wrong document for the right topic ("18 months" vs 90-day log retention;
Finance vs Hiring Manager + HRBP approval; wrong endpoint), and multi-part questions answered only in part.

---

## 5. Verified-answer cache (H3)

50 dev seeds (47 passed the checker and were cached); 23 paraphrases and 24
near-misses.

| Configuration | Paraphrase hits | Near-miss wrongly reused |
| --- | --- | --- |
| Similarity ≥ 0.80 only | 23/23 | **15/24** |
| + source and key-term checks, no judge | 22/23 | 12/24 |
| **+ Qwen same-question judge (default)** | **22/23** | **0/24** |
| Qwen judge, no key-term veto | 23/23 | 0/24 |
| Llama 3.2 3B judge | 0/23 | 0/24 |
| Gold-answer warm-up (C-gold) | 24/25 right answer served | 0/25 |

| Path | Latency | Tokens |
| --- | --- | --- |
| Judge per lookup | ≈ 0.36 s | — |
| Full pipeline (cache run) | ≈ 6.2 s | 4,062 |
| Earlier live audit: hit vs miss (old subset) | 431 ms vs 6.48 s | 287 vs 3,861 |

Caveat: a hit repeats what was stored. On the old subset, 3 of 14 hits served
a wrong stored answer. ✅ The 22 served answers on John-Final are all word-for-word identical to graded dev answers: 15/22 correct (68%), vs 71% for fresh Llama-gated answers. Break-even (val gated costs, worst case judge on every lookup): ~5% repeats for latency, ~6% for tokens; at 30% repeats −24% latency / −23% tokens (curve: Figure 2 of `John-Final_report.tex`).

**Val and test 🔲:** cache seeds stay dev-only; the held-out run replays a repeat
workload of val/test paraphrases against the dev-warmed cache.

| Measure | Val | Test |
| --- | --- | --- |
| Paraphrase hits | 🔲 | 🔲 |
| Near-miss wrongly reused | 🔲 | 🔲 |
| Served answers correct | 🔲 | 🔲 |
| Mean latency / tokens with cache | 🔲 | 🔲 |

---

## 6. Completeness questions (multi-document; limitation)

14 dev questions (val 3, test 3) need 2–10 gold documents each (12 of 14 need
≥5). Prompt = 5 passages ≈ 3.2 distinct documents on average.

| | Dense | Keyword | Hybrid | Qwen-gated |
| --- | --- | --- | --- | --- |
| Recall@5 (ceiling 0.741) | 0.380 | 0.560 | 0.499 | 0.499 |
| All gold docs in top 5 | 2/14 | 2/14 | 2/14 | 2/14 |
| Gate fired | — | — | — | 7/14 |
| Answered (with retry) | — | — | 2/14 | 3/14 |

The 3 Qwen-gated answers were all incomplete (passed the checker, wrong):

| Question | Gold | Ours | Gold docs in prompt |
| --- | --- | --- | --- |
| Orion "At Risk" weekly updates | 3 | 2 | 5 of 6 |
| Log-retention exceptions | 3 customers | 2 | 4 of 7 |
| Data-residency transcripts | 8 | 2 | 1 of 8 |

🔲 Top-k 7 / 10 on these 14 (with 6,144 / 8,192-token budgets).

**Val and test ✅ (3 completeness questions each, graded):**

| Measure | Val (3) | Test (3) |
| --- | --- | --- |
| Recall@5, hybrid / Qwen-gated | 0.556 / 0.611 | 0.622 / 0.689 |
| Answered (hybrid / gated) | 1 / 1 | 0 / 1 |
| Answers complete and correct (hybrid / gated) | 1 / 1 (qst_0449) | 0 / 0 (gated's qst_0443 list was incomplete) |

---

## 7. Headline summary across splits

| Split | System | Answered | False refusal | Unans. refused | Correct | Mean latency | Mean LLM tokens |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Dev (310) | Dense, no retry | 177 (57.1%) | 39.4% | 18/18 | 🔲 | 5.54 s | 2,833 |
| Dev (310) | Hybrid + retry | 203 (65.5%) | 30.5% | 18/18 | 🔲 | 7.17 s | 3,242 |
| Dev (310) | **Qwen-gated + retry (proposed)** | 213 (68.7%) | 27.1% | 18/18 | 🔲 | 8.25 s | 4,430 |
| Dev (310) | Always expand + retry | 218 (70.3%) | 25.3% | 18/18 | 🔲 | 10.94 s | 6,305 |
| Val (90) | *search only:* nDCG@5 dense 0.845 / keyword 0.877 / hybrid 0.902 / gated 0.920 / always 0.920 | | | | | | |
| Val (90) | Dense + retry | 60 (66.7%) | 32.6% | 1/1 | 44 (49.4%) | 5.62 s | 3,030 |
| Val (90) | Keyword + retry | 62 (68.9%) | 30.3% | 1/1 | 49 (55.1%) | 6.27 s | 3,089 |
| Val (90) | Hybrid + retry | **66 (73.3%)** | **25.8%** | 1/1 | **51 (57.3%)**; 77.3% of answers | 6.23 s | 3,233 |
| Val (90) | Qwen-gated + retry (proposed) | 62 (68.9%) | 30.3% | 1/1 | 49 (55.1%); **79.0% of answers** | 8.31 s | 4,575 |
| Val (90) | Always expand + retry | 64 (71.1%) | 28.1% | 1/1 | 51 (57.3%) | 11.89 s | 6,179 |
| Val (90) | Gated − hybrid (paired, answerable) | 2 gained / 6 lost (p = 0.29) | +4.5 pts | — | −2 [−7.7, +3.3 pts]; 2 gained / 4 lost | +2.08 s | +1,342 |
| Val (90) | Per correct answer: hybrid / gated | | | | | 11.0 / 15.3 s | 5,705 / 8,403 |
| Test (90) | *search only:* nDCG@5 dense 0.815 / keyword 0.877 / hybrid 0.918 / gated 0.909 / always 0.910 | | | | | | |
| Test (90) | Dense + retry | 56 (62.2%) | 37.1% | 1/1 | 44 (49.4%) | 5.89 s | 3,094 |
| Test (90) | Keyword + retry | 58 (64.4%) | 34.8% | 1/1 | 46 (51.7%) | 5.75 s | 3,083 |
| Test (90) | Hybrid + retry | 59 (65.6%) | 33.7% | 0/1 | 48 (53.9%) | 6.19 s | 3,295 |
| Test (90) | Qwen-gated + retry (proposed) | 59 (65.6%) | 33.7% | 0/1 | 50 (56.2%) | 7.57 s | 4,282 |
| Test (90) | Always expand + retry | **61 (67.8%)** | **31.5%** | 0/1 | **52 (58.4%)** | 10.34 s | 6,206 |
| Test (90) | Δ gated − hybrid (95% CI) | 3 gained / 3 lost | 0.0 | — | +2.2 [−2.2, +6.7] pts | +1.37 s | +987 |
| Val + test (180) | Correct, pooled: dense 90 / keyword 97 / **hybrid 100 / gated 100** / always 104 | | | | gated − hybrid 0.0 [−3.3, +3.3] | | |

Dev "Correct" stays 🔲 until the remaining dev answers are graded (§4 has partial, inherited labels).

**Hypotheses across splits (dev → val):**

| Hypothesis | Dev | Val | Status |
| --- | --- | --- | --- |
| H1 hybrid beats dense | +0.086 nDCG@5, significant | +0.057, significant (test +0.103, significant) | supported |
| H1 hybrid beats keyword | +0.028, significant | +0.026, not significant (test +0.040, significant) | supported on dev and test |
| H2 gate improves search | +0.019 nDCG@5, +0.045 Hit@1, significant | +0.017, significant; **test −0.009 [−0.032, +0.013]** | supported on dev and val, not test |
| H2 gate ≈ always-expand at lower cost | 88% of nDCG gain, 40% of expansion calls | 100% of gain, 44% of calls; test: identical on 32/32 fired, neither gains | supported |
| H2 gate improves answers | +10 answered (p = 0.052); correctness 🔲 | val −2 correct, test +2; pooled 100 vs 100 [−3.3, +3.3 pts] | not supported |
| H4 refuse unanswerable | 18/18 | val 1/1 all systems; test only dense and keyword refused | mostly (dev) |
| H4 false refusals low | 27–31% | val 26–33%, test 32–37% | not supported |
| H3 cache | see §5 (dev seeds only) | 🔲 | partly supported |
