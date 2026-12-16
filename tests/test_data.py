import unittest
from unittest.mock import Mock, patch

from src.data import Problem, parse_answer, problems, prompt


class DataTests(unittest.TestCase):
    def test_partition_is_stable_across_seeds_and_operand_order(self):
        train = problems("arithmetic", "train", 160, seed=11)
        test = problems("arithmetic", "test", 40, seed=7)
        self.assertEqual(len({p.question for p in train + test}), 200)
        self.assertEqual(test, problems("arithmetic", "test", 40, seed=11))
        self.assertEqual(train[:32], problems("arithmetic", "train", 32, seed=11))
        self.assertNotEqual(train[:32], problems("arithmetic", "train", 32, seed=7))

        def operands(p):
            a, op, b, _, result = p.work.rstrip(".").split()
            expected = int(a) + int(b) if op == "+" else int(a) - int(b)
            self.assertEqual(int(result), expected)
            self.assertEqual(result, p.answer)
            return tuple(sorted((a, b)))

        self.assertTrue(set(map(operands, train)).isdisjoint(map(operands, test)))

    def test_verbose_control_preserves_solution(self):
        for p in problems("arithmetic", "train", 32):
            self.assertTrue(prompt(p.question).endswith("\n"))
            self.assertTrue(p.rejected.endswith(p.preferred))
            self.assertGreater(len(p.rejected), len(p.preferred))
            self.assertEqual(parse_answer(p.preferred), p.answer)
            self.assertEqual(parse_answer(p.rejected), p.answer)

    def test_only_one_well_formed_final_answer_counts(self):
        self.assertEqual(parse_answer("Work.\r\nAnswer: -1,234.5\r\n"), "-1234.5")
        self.assertEqual(parse_answer("Answer: 0"), "0")
        for text in (
            "",
            "42",
            "Answer: 1,23",
            "Answer: 2 more",
            "My Answer: 7",
            "Answer: 2\nAnswer: 3",
            "Answer: 2\nDone",
            "Answer: 2\n\n",
        ):
            with self.subTest(text=text):
                self.assertIsNone(parse_answer(text))

    def test_gsm8k_uses_requested_split_and_parses_delimiter(self):
        rows = [{"question": "Net?", "answer": "A loss.\n#### -2,000"}]
        datasets = Mock()
        datasets.load_dataset.return_value = rows
        with patch.dict("sys.modules", {"datasets": datasets}):
            result = problems("gsm8k", "test", 1)
            datasets.load_dataset.assert_called_once_with("openai/gsm8k", "main", split="test")
            self.assertEqual(result, [Problem("Net?", "A loss.", "-2000")])
            rows[0]["answer"] = "Some text ending in 42"
            with self.assertRaises(ValueError):
                problems("gsm8k", "train", 1)

    def test_invalid_selection(self):
        for args in (
            ("bad", "train", 1),
            ("arithmetic", "dev", 1),
            ("arithmetic", "train", 0),
            ("arithmetic", "train", 161),
            ("arithmetic", "test", 41),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                problems(*args)
