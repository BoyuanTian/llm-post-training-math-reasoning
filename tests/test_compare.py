import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from evaluation.compare import compare, exact_p, historical, load_rows


class PairedTests(unittest.TestCase):
    def test_exact_two_sided_binomial(self):
        self.assertEqual(exact_p(0, 0), 1.0)
        self.assertEqual(exact_p(4, 4), 1.0)
        self.assertEqual(exact_p(6, 0), 2 / 64)
        self.assertEqual(exact_p(1, 5), 14 / 64)
        self.assertEqual(exact_p(1, 5), exact_p(5, 1))

    def test_historical_results_and_consistency(self):
        data = Path(__file__).resolve().parents[1] / "evaluation" / "results.json"
        totals = json.loads(data.read_text(encoding="utf-8"))
        report = historical(totals)
        for result in ("-0.38 pp", "p = 0.7269", "p = 0.08168", "-6.49%"):
            self.assertIn(result, report)
        for counts, key in (
            (totals["gsm8k_test"]["paired_correct"], "both"),
            (totals["judge_pool"]["models"]["simpo"], "correct"),
            (totals["judge_pool"]["by_correctness"]["neither"], "tie"),
            (totals["judge_pool"]["verdicts"], "simpo"),
        ):
            counts[key] += 1
            with self.assertRaises(ValueError):
                historical(totals)
            counts[key] -= 1


class FileTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.row = dict(id="x", correct=True, valid=True, words=2, tokens=5)

    def write(self, name, *rows):
        path = self.root / name
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        return path

    def test_matching_uses_ids_and_first_minus_second(self):
        y = dict(self.row, id="y", correct=False, words=0, tokens=0)
        a = self.write("a", self.row, y)
        b = self.write("b", y, dict(self.row, tokens=3))
        report = compare(a, b)
        self.assertIn("0 first only, 0 second only", report)
        self.assertIn("+1.00 (+66.67%)", report)

    def test_unpaired_files_rejected(self):
        a = self.write("a", self.row)
        b = self.write("b", dict(self.row, id="y"))
        with self.assertRaisesRegex(ValueError, "question IDs"):
            compare(a, b)

    def test_empty_duplicate_or_malformed_rows_rejected(self):
        for rows in [
            [],
            [self.row, self.row],
            [{}],
            [dict(self.row, words=-2)],
            [dict(self.row, tokens=True)],
            [dict(self.row, correct=1)],
            [dict(self.row, valid=False)],
        ]:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                load_rows(self.write("bad", *rows))
