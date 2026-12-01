from pathlib import Path
import tempfile
import unittest
import zipfile

from adaptive_retrieval.john_final_benchmark import assign_splits, read_documents


def question(key, docs, text=None):
    return {"question_id": key, "question": text or f"question {key}", "expected_doc_ids": docs}


class AssignSplitTests(unittest.TestCase):
    def setUp(self):
        self.legacy = [question("q1", ["A"])]
        self.final300 = [{**question("q2", ["B"]), "split": "dev"},
                         {**question("q3", ["C"]), "split": "val"},
                         {**question("q4", ["D"]), "split": "test"}]

    def split(self, extra):
        questions = [question("q1", ["A"]), question("q2", ["B"]), question("q3", ["C"]),
                     question("q4", ["D"]), *extra]
        assign_splits(questions, self.legacy, self.final300)
        return {q["question_id"]: q for q in questions}

    def test_seen_questions_and_their_documents_stay_in_dev(self):
        result = self.split([question("q5", ["A"]), question("q6", ["E"], text="question q2")])
        self.assertEqual({k: result[k]["split"] for k in ("q1", "q2", "q5", "q6")},
                         dict.fromkeys(("q1", "q2", "q5", "q6"), "dev"))
        self.assertTrue(all(result[k]["legacy_document_exposure"] for k in ("q1", "q2", "q5", "q6")))

    def test_final300_held_out_splits_are_kept_with_their_groups(self):
        result = self.split([question("q7", ["C"]), question("q8", ["D"])])
        self.assertEqual([result[k]["split"] for k in ("q3", "q7", "q4", "q8")],
                         ["val", "val", "test", "test"])
        self.assertEqual(result["q7"]["evaluation_group"], "q3")

    def test_new_groups_fill_val_and_test_without_crossing(self):
        result = self.split([question("q9", ["E"]), question("q10", ["F"]),
                             question("q11", ["F", "G"]), question("q12", ["H"])])
        splits = {k: result[k]["split"] for k in ("q9", "q10", "q11", "q12")}
        self.assertEqual(splits["q10"], splits["q11"])
        self.assertTrue(set(splits.values()) <= {"val", "test"})
        self.assertEqual(len(set(splits.values())), 2)

    def test_a_group_linking_val_and_test_is_rejected(self):
        with self.assertRaises(ValueError):
            self.split([question("q13", ["C", "D"])])

    def test_a_group_linking_seen_and_held_out_is_rejected(self):
        with self.assertRaises(ValueError):
            self.split([question("q14", ["A", "C"])])


class ReadDocumentTests(unittest.TestCase):
    def test_escaped_bodies_are_decoded_and_escape_mentions_kept(self):
        with tempfile.TemporaryDirectory() as folder:
            archive = Path(folder) / "docs.zip"
            with zipfile.ZipFile(archive, "w") as stream:
                stream.writestr("src/A__one.txt", "Title\n\nSummary:\\n\\nStep one.\\n- Step two.\\nDone.")
                stream.writestr("src/B__two.txt", 'Ping\n\nSend ":\\n\\n" as the SSE ping.\nNext line.')
            docs = read_documents(archive, {"A", "B"})
        self.assertEqual(docs["A"]["text"], "Title\n\nSummary:\n\nStep one.\n- Step two.\nDone.")
        self.assertEqual(docs["B"]["text"], 'Ping\n\nSend ":\\n\\n" as the SSE ping.\nNext line.')


if __name__ == "__main__":
    unittest.main()
