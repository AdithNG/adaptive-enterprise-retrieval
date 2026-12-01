"""Freeze John-Final: every EnterpriseRAG-Bench question, split dev 310 / val 90 / test 90.

* Questions already seen (the old 100-question subset and final300 dev) and any
  question sharing a gold document with them are dev only.
* final300 val and test keep their split, so final300 results stay comparable
  as a subset. The remaining questions are split between val and test in
  connected gold-document groups, so no gold document crosses splits.
* ``high_level`` questions have no gold documents and are excluded, as in
  final300.
* The corpus is every selected question's gold documents plus the old subset's
  hard negatives, read from the archive with the same rules as final300. Hard
  negatives kept from earlier builds; new questions get two lexical
  distractors within this corpus.

The output is consumed by ``verify_benchmark`` and ``final_experiment`` with
``--benchmark data/processed/John-Final``.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path, PurePosixPath
import zipfile

from .answer_evaluation import keyed, read_records
from .build_subset import tokenize
from .data import clean_document_text
from .final_benchmark import canonical_hash, verify_benchmark
from .vector_index import file_sha256

NAME = "John-Final"
TARGETS = {"val": 90, "test": 90}
EXCLUDED_TYPES = {"high_level"}


def groups_of(questions):
    """Connected groups of questions sharing a gold document or identical text."""
    parent = {q["question_id"]: q["question_id"] for q in questions}

    def root(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    owners = {}
    for question in questions:
        key = question["question_id"]
        tokens = ["doc:" + doc for doc in question["expected_doc_ids"]]
        tokens.append("text:" + question["question"].strip().casefold())
        for token in tokens:
            if token in owners:
                parent[root(key)] = root(owners[token])
            owners[token] = key
    groups = {}
    for question in questions:
        groups.setdefault(root(question["question_id"]), []).append(question)
    return sorted(groups.values(), key=lambda g: (-len(g), min(q["question_id"] for q in g)))


def assign_splits(questions, legacy, final300):
    """Seen questions go to dev; final300 val/test are kept; the rest fill val/test."""
    seen = set(keyed(legacy)) | {q["question_id"] for q in final300 if q["split"] == "dev"}
    fixed = {q["question_id"]: q["split"] for q in final300 if q["split"] != "dev"}
    counts = Counter()
    open_groups = []
    for group in groups_of(questions):
        ids = {q["question_id"] for q in group}
        kept = {fixed[i] for i in ids if i in fixed}
        if ids & seen and kept:
            raise ValueError(f"Group {sorted(ids)} links seen questions to final300 val/test")
        if ids & seen:
            split, exposed = "dev", True
        elif len(kept) > 1:
            raise ValueError(f"Group {sorted(ids)} links final300 val and test")
        elif kept:
            split, exposed = kept.pop(), False
        else:
            open_groups.append(group)
            continue
        for question in group:
            question.update(split=split, legacy_document_exposure=exposed)
        counts[split] += len(group)
    for group in open_groups:
        split = min(TARGETS, key=lambda s: (counts[s] / TARGETS[s], s))
        for question in group:
            question.update(split=split, legacy_document_exposure=False)
        counts[split] += len(group)
    for group in groups_of(questions):
        group_id = min(q["question_id"] for q in group)
        for question in group:
            question["evaluation_group"] = group_id
    return counts


def read_documents(archive: Path, needed: set[str]) -> dict[str, dict]:
    """Same member rules as final_benchmark: no extraction, duplicate IDs combined."""
    documents, members = {}, {}
    with zipfile.ZipFile(archive) as stream:
        for entry in stream.infolist():
            path = PurePosixPath(entry.filename)
            if path.suffix != ".txt" or path.name.startswith("._"):
                continue
            doc_id = path.name.split("__", 1)[0]
            if doc_id in needed:
                members.setdefault(doc_id, []).append(entry)
        if needed - members.keys():
            raise ValueError(f"Missing documents in archive: {sorted(needed - members.keys())[:5]}")
        for doc_id in sorted(needed):
            entries = sorted(members[doc_id], key=lambda entry: entry.filename)
            # Some bodies store line breaks as a literal backslash + n; decode them as
            # the old subset builders do, so chunks and quotes see real whitespace.
            variants = [{"path": entry.filename,
                         "text": clean_document_text(stream.read(entry).decode("utf-8"))}
                        for entry in entries]
            text = variants[0]["text"] if len(variants) == 1 else "\n\n".join(
                f"SOURCE VARIANT: {v['path']}\n{v['text']}" for v in variants)
            provenance = entries[0].filename if len(entries) == 1 else f"combined-source-variants/{doc_id}"
            documents[doc_id] = {"doc_id": doc_id, "path": provenance,
                                 "source": entries[0].filename.split("/")[0],
                                 "source_paths": [v["path"] for v in variants], "text": text}
    return documents


def build(source: Path, legacy_path: Path, final300_path: Path, archive: Path, out: Path) -> dict:
    questions = [dict(q) for q in read_records(source)]
    legacy, final300 = read_records(legacy_path), read_records(final300_path)
    keyed(questions)
    selected = [q for q in questions if q["question_type"] not in EXCLUDED_TYPES]
    for question in selected:
        if not question["expected_doc_ids"] and question["question_type"] != "info_not_found":
            raise ValueError(f"{question['question_id']}: no gold documents")
    counts = assign_splits(selected, legacy, final300)

    earlier = {q["question_id"]: q.get("hard_negative_ids", []) for q in legacy + final300}
    needed = {d for q in selected for d in q["expected_doc_ids"]}
    needed |= {d for q in legacy for d in q.get("hard_negative_ids", [])}
    documents = read_documents(archive, needed)
    terms = {key: Counter(tokenize(doc["text"])) for key, doc in documents.items()}
    for question in selected:
        if question["question_id"] in earlier:
            question["hard_negative_ids"] = earlier[question["question_id"]]
            continue
        words = set(tokenize(question["question"]))
        candidates = [key for key in documents if key not in question["expected_doc_ids"]]
        candidates.sort(key=lambda key: (-sum(min(terms[key][word], 3) for word in words), key))
        question["hard_negative_ids"] = candidates[:2]

    selected.sort(key=lambda q: q["question_id"])
    manifest = {
        "name": NAME, "version": 1,
        "source": "https://github.com/onyx-dot-app/EnterpriseRAG-Bench/releases/tag/v1.0.0",
        "inputs": {"source_questions_canonical_sha256": canonical_hash(questions),
                   "legacy_questions_canonical_sha256": canonical_hash(legacy),
                   "final300_questions_sha256": file_sha256(final300_path),
                   "archive_sha256": file_sha256(archive)},
        "questions": len(selected), "documents": len(documents),
        "excluded": dict(Counter(q["question_type"] for q in questions if q["question_type"] in EXCLUDED_TYPES)),
        "multi_document_questions": sum(len(set(q["expected_doc_ids"])) > 1 for q in selected),
        "duplicate_id_documents": {key: doc["source_paths"] for key, doc in documents.items()
                                   if len(doc["source_paths"]) > 1},
        "by_split": dict(sorted(counts.items())),
        "by_type": dict(Counter(q["question_type"] for q in selected)),
        "by_split_origin": {split: dict(Counter(
            "old100" if q["question_id"] in keyed(legacy) else
            "final300" if q["question_id"] in keyed(final300) else "new"
            for q in selected if q["split"] == split)) for split in ("dev", "val", "test")},
        "split_policy": "seen questions (old subset, final300 dev) and their gold-document groups "
                        "dev only; final300 val/test kept; remaining groups fill val/test to 90/90",
        "corpus_policy": "all selected gold documents plus old-subset hard negatives",
        "text_policy": "each archive file decoded with data.clean_document_text (escaped line breaks "
                       "and quotes) before variants are combined",
        "negative_policy": "earlier hard negatives kept; new questions get the top two capped "
                           "term-frequency overlap documents in this corpus",
        "documents_sha256": {key: hashlib.sha256(doc["text"].encode()).hexdigest()
                             for key, doc in documents.items()},
    }
    out.mkdir(parents=True, exist_ok=False)
    for name, records in (("questions.jsonl", selected), ("corpus.jsonl", list(documents.values()))):
        (out / name).write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records),
                                encoding="utf-8", newline="\n")
    manifest["questions_sha256"] = file_sha256(out / "questions.jsonl")
    manifest["corpus_sha256"] = file_sha256(out / "corpus.jsonl")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, default=Path("data/subset_documents/questions.jsonl"))
    parser.add_argument("--legacy", type=Path, default=Path("data/subset_documents/questions_100.jsonl"))
    parser.add_argument("--final300", type=Path, default=Path("benchmarks/final300/questions.jsonl"))
    parser.add_argument("--archive", type=Path, default=Path("data/all_documents.zip"))
    parser.add_argument("--out", type=Path, default=Path(f"data/processed/{NAME}"))
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)
    try:
        result = verify_benchmark(args.out) if args.verify else build(
            args.source, args.legacy, args.final300, args.archive, args.out)
        print(json.dumps({key: result[key] for key in ("questions", "documents", "by_split")}, indent=2))
    except (ValueError, OSError, KeyError, zipfile.BadZipFile) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
