# John-Final benchmark

`questions.jsonl` freezes 490 EnterpriseRAG-Bench questions (all 500 minus 10
`high_level` questions with no gold documents) split dev 310 / val 90 / test 90.
`manifest.json` records input, document, question and corpus hashes. The
archive and generated corpus stay local in ignored data paths.

- dev: the old 100-question subset and final300 dev, all already seen.
- val / test: final300 val / test (45 each, unchanged) plus 45 new questions each.
- No gold document crosses splits. One shared 921-document corpus.

Reproduce with `python -m adaptive_retrieval.john_final_benchmark --archive <zip>`,
then `--verify`. See [the experiment runbook](../../docs/FINAL_EXPERIMENT.md).
This snapshot contains frozen inputs, not results.
