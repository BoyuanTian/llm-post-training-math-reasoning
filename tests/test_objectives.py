import math
import unittest

import torch

from src.data import problems, prompt
from src.models import ArithmeticTokenizer, TinyLM
from src.preference import dpo_loss, simpo_loss
from src.scoring import Batch
from src.training import labeled_batch


class AlignmentTests(unittest.TestCase):
    def test_causal_shift_and_mask_with_zero_token(self):
        batch = Batch.pack([([1, 2], [0, 3]), ([4], [5])], "cpu")
        self.assertEqual(batch.mask.tolist(), [[False, True, True], [True, False, False]])
        model = TinyLM()
        scores = batch.score(model)
        self.assertTrue((scores[~batch.mask] == 0).all())
        logits, _ = model(batch.inputs)
        expected = torch.log_softmax(logits, dim=-1)
        selected = torch.stack([expected[0, 1, 0], expected[0, 2, 3], expected[1, 0, 5]])
        torch.testing.assert_close(scores[batch.mask], selected)
        torch.testing.assert_close(batch.sft_loss(model), -selected.mean())

    def test_pair_order_lengths_and_eos(self):
        data = problems("arithmetic", "train", 7)
        tokenizer = ArithmeticTokenizer()
        batch = labeled_batch(data, tokenizer, "cpu", paired=True)
        for i, row in enumerate(data):
            for k, text in enumerate([row.preferred, row.rejected]):
                j = 2 * i + k
                n = len(tokenizer.encode(prompt(row.question)))
                prefix = tokenizer.decode(batch.inputs[j, :n].tolist())
                self.assertEqual(prefix, prompt(row.question))
                response = batch.targets[j, batch.mask[j]].tolist()
                self.assertEqual(response[-1], tokenizer.eos_token_id)
                self.assertEqual(tokenizer.decode(response), text)
                self.assertEqual(len(response), len(tokenizer.encode(text)) + 1)

    def test_empty_sequences_are_rejected(self):
        for rows in ([], [([], [1])], [([1], [])]):
            with self.assertRaises(ValueError):
                Batch.pack(rows, "cpu")


class PreferenceTests(unittest.TestCase):
    def test_simpo_gradient_scales_with_each_length(self):
        # -3/2 minus -10/5 is the target gap of 0.5.
        sums = torch.tensor([-3.0, -10.0], requires_grad=True)
        loss = simpo_loss(sums, torch.tensor([2, 5]))
        self.assertAlmostEqual(loss.item(), math.log(2))
        loss.backward()
        torch.testing.assert_close(sums.grad, torch.tensor([-0.5, 0.2]))

    def test_simpo_invariant_to_repeating_each_completion(self):
        sums = torch.tensor([-4.0, -9.0, -3.0, -2.0])
        counts = torch.tensor([2, 5, 3, 1])
        scale = torch.tensor([3, 1, 2, 4])
        loss = simpo_loss(sums, counts)
        torch.testing.assert_close(loss, simpo_loss(sums * scale, counts * scale))
        expected = (math.log1p(math.exp(1.4)) + math.log1p(math.exp(-1))) / 2
        self.assertAlmostEqual(loss.item(), expected, places=6)

    def test_dpo_uses_total_change_and_detaches_reference(self):
        ref = torch.tensor([-8.0, -10.0, -2.0, -1.0], requires_grad=True)
        self.assertAlmostEqual(dpo_loss(ref, ref).item(), math.log(2))
        scores = torch.tensor([-6.0, -9.0, -2.0, -1.0], requires_grad=True)
        loss = dpo_loss(scores, ref, beta=1.0)
        expected = (math.log1p(math.exp(-1)) + math.log(2)) / 2
        self.assertAlmostEqual(loss.item(), expected)
        loss.backward()
        self.assertIsNone(ref.grad)
        self.assertTrue((scores.grad[::2] < 0).all())
        torch.testing.assert_close(scores.grad[::2], -scores.grad[1::2])

    def test_invalid_lengths_and_odd_pairs(self):
        for lengths in ([2, 0], [1], [2, -1]):
            with self.assertRaises(ValueError):
                simpo_loss(torch.ones(2), torch.tensor(lengths))
        with self.assertRaises(ValueError):
            dpo_loss(torch.ones(3), torch.ones(3))
