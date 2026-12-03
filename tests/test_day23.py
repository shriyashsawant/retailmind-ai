import json
import tempfile
import unittest
from pathlib import Path

from src.assistant.lora import (
    _split_by_source,
    build_lora_dataset,
    build_lora_examples,
)


class Day23DataTests(unittest.TestCase):
    def test_examples_have_reference_context_and_answer(self):
        examples = build_lora_examples()
        self.assertEqual(len(examples), 22)
        self.assertTrue(all(row["context"] for row in examples))
        self.assertTrue(all(row["question"] for row in examples))
        self.assertTrue(all(row["answer"] for row in examples))

    def test_examples_include_abstention_questions(self):
        examples = build_lora_examples()
        refusals = [row for row in examples if row["kind"] == "refusal"]
        self.assertEqual(len(refusals), 2)
        self.assertTrue(all(row["source_id"] == "no-context" for row in refusals))

    def test_validation_holds_out_whole_sources(self):
        training, validation, held_out = _split_by_source(build_lora_examples())
        training_sources = {(row["kind"], row["source_id"]) for row in training}
        validation_sources = {(row["kind"], row["source_id"]) for row in validation}
        self.assertTrue(validation)
        self.assertTrue(set(held_out))
        self.assertTrue(training_sources.isdisjoint(validation_sources))

    def test_dataset_writer_creates_readable_jsonl(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "examples.jsonl"
            report = build_lora_dataset(output_path=output)
            rows = [json.loads(line) for line in output.read_text().splitlines()]
            self.assertEqual(report["example_count"], 22)
            self.assertEqual(len(rows), 22)
            self.assertEqual(report["counts_by_kind"]["refusal"], 2)


if __name__ == "__main__":
    unittest.main()
