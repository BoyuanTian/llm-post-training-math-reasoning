import json
import math
import unittest
from pathlib import Path

import torch

from experiments.demo import demo
from src.data import problems
from src.models import ArithmeticTokenizer, TinyLM, generate
from src.training import fit


def small_config():
    path = Path(__file__).resolve().parents[1] / "configs" / "demo.json"
    cfg = json.loads(path.read_text())
    cfg.update(train_size=16, test_size=2, max_tokens=4)
    for stage in ("sft", "lora", "grpo", "dpo", "simpo"):
        cfg[stage]["steps"] = 2
    return cfg


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_all_five_methods_from_scratch(self):
        results = demo(small_config())
        self.assertEqual(set(results), {"sft", "lora", "grpo", "dpo", "simpo"})
        self.assertLess(results["lora"]["trainable"], results["sft"]["trainable"])
        self.assertEqual(results["grpo"]["updates"], 4)
        self.assertAlmostEqual(results["dpo"]["loss_first"], math.log(2), places=5)
        for run in results.values():
            self.assertTrue(math.isfinite(run["loss_last"]))
            self.assertLessEqual(run["correct"], run["valid"])
            self.assertLessEqual(run["valid"], run["n"])

    def test_optimizer_updates_preference_policies(self):
        examples = problems("arithmetic", "train", 16)
        for stage in ("simpo", "dpo"):
            model = TinyLM()
            before = model.head.weight.detach().clone()
            fit(model, ArithmeticTokenizer(), examples, stage, small_config())
            self.assertFalse(torch.equal(before, model.head.weight))
            self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_generation_stops_at_eos_or_budget(self):
        model = TinyLM()
        with torch.no_grad():
            model.head.weight.zero_()
            model.head.bias.zero_()
            model.head.bias[1] = 10
        self.assertEqual(generate(model, [4], 1, 3, samples=2, greedy=True), [[1], [1]])
        self.assertEqual(generate(model, [4], 2, 3, greedy=True), [[1, 1, 1]])

    def test_incremental_decoding_matches_causal_pass(self):
        model = TinyLM()
        ids = torch.tensor([[2, 1, 4, 3, 7]])
        full, _ = model(ids)
        _, state = model(ids[:, :-1], cache=True)
        final, _ = model(ids[:, -1:], state, cache=True)
        torch.testing.assert_close(full[:, -1:], final)
