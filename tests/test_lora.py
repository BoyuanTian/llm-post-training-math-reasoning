import unittest

import torch
from torch import nn

from src.lora import LoRALinear, inject_lora, merge_lora


class LoRATests(unittest.TestCase):
    def test_only_matching_projections_are_trainable(self):
        block = nn.Sequential(nn.Linear(3, 4), nn.Linear(4, 3))
        model = nn.Sequential(block, nn.Linear(3, 3))
        model.eval()
        x = torch.randn(2, 5, 3)
        initial = model(x).detach()
        self.assertIs(inject_lora(model, ["0"], rank=2, alpha=4), model)
        torch.testing.assert_close(model(x), initial)
        self.assertFalse(model[0][0].training)
        trainable = {name for name, p in model.named_parameters() if p.requires_grad}
        self.assertEqual(trainable, {"0.0.down.weight", "0.0.up.weight"})

    def test_update_and_merge_preserve_outputs_and_bias(self):
        model = nn.Sequential(nn.Linear(3, 2)).double()
        base = model[0]
        weight = base.weight.detach().clone()
        inject_lora(model, "0", rank=1, alpha=2)
        with torch.no_grad():
            model[0].down.weight.fill_(1.0)
            model[0].up.weight.fill_(0.25)
        x = torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.double)
        expected = base(x) + 3.0
        actual = model(x)
        torch.testing.assert_close(actual, expected)
        actual.sum().backward()
        torch.testing.assert_close(model[0].down.weight.grad, x)
        expected_grad = torch.full((2, 1), 12.0, dtype=torch.double)
        torch.testing.assert_close(model[0].up.weight.grad, expected_grad)
        self.assertIsNone(base.weight.grad)
        self.assertIsNone(base.bias.grad)
        self.assertIs(merge_lora(model), model)
        self.assertIsInstance(model[0], nn.Linear)
        torch.testing.assert_close(model(x), expected)
        torch.testing.assert_close(base.weight, weight)
        torch.testing.assert_close(model[0].bias, base.bias)

    def test_merging_one_projection_preserves_tied_weights(self):
        model = nn.ModuleDict({name: nn.Linear(2, 2, bias=False) for name in ("q", "k")})
        model["k"].weight = model["q"].weight
        original = model["k"].weight.detach().clone()
        inject_lora(model, "q", rank=1, alpha=1)
        with torch.no_grad():
            model["q"].down.weight.fill_(1)
            model["q"].up.weight.fill_(1)
        merge_lora(model)
        torch.testing.assert_close(model["k"].weight, original)
        torch.testing.assert_close(model["q"].weight, original + 1)

    def test_configuration_errors_leave_model_trainable(self):
        model = nn.Sequential(nn.Linear(3, 2))
        for target, rank, alpha in (("missing", 1, 1), ("0", 0, 1), ("0", 1, -1)):
            with self.assertRaises(ValueError):
                inject_lora(model, target, rank=rank, alpha=alpha)
            self.assertTrue(all(p.requires_grad for p in model.parameters()))
        inject_lora(model, "0", rank=1, alpha=1)
        with self.assertRaises(ValueError):
            inject_lora(model, "base", rank=1, alpha=1)
        self.assertIsInstance(model[0], LoRALinear)
