import unittest

from check import ROOT, summarize


class EvidenceTest(unittest.TestCase):
    def test_table(self):
        table = summarize((ROOT / "evidence.jsonl").read_text(encoding="utf8"))
        self.assertIn(table, (ROOT / "README.md").read_text(encoding="utf8"))

    def test_missing_and_duplicate(self):
        rows = (ROOT / "evidence.jsonl").read_text().splitlines()
        for i in (0, 60):
            for data in (rows[:i] + rows[i + 1 :], rows[:i] + [rows[i + 1]] + rows[i + 1 :]):
                with self.assertRaises(ValueError):
                    summarize("\n".join(data))
