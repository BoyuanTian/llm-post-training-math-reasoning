import math
import unittest

import torch

from src.grpo import grpo_loss, group_advantages


class GRPOTests(unittest.TestCase):
    def test_groups_are_independent_and_ties_are_neutral(self):
        rewards = torch.tensor([[1.0, 2.0], [50.0, 0.0], [0.5, 0.5]]).requires_grad_()
        actual = group_advantages(rewards)
        expected = torch.tensor([[-1.0, 1.0], [1.0, -1.0], [0.0, 0.0]])
        torch.testing.assert_close(actual, expected)
        self.assertFalse(actual.requires_grad)

    def test_unequal_lengths_and_padding(self):
        scores = torch.tensor([[-1.0, -math.inf], [-1.0, -1.0]], requires_grad=True)
        old = scores.detach().clone().requires_grad_()
        ref = scores.detach().clone().requires_grad_()
        advantages = torch.tensor([1.0, -1.0], requires_grad=True)
        mask = torch.tensor([[1, 0], [1, 1]])
        loss = grpo_loss(scores, old, ref, mask, advantages)
        self.assertAlmostEqual(loss.item(), 0.0)
        loss.backward()
        expected = torch.tensor([[-0.5, 0.0], [0.25, 0.25]])
        torch.testing.assert_close(scores.grad, expected)
        for fixed in (old, ref, advantages):
            self.assertIsNone(fixed.grad)

    def test_clipping_depends_on_advantage_sign(self):
        old = torch.full((2, 2), math.log(0.4))
        scores = torch.tensor([[0.6, 0.2], [0.6, 0.2]]).log().requires_grad_()
        mask = torch.ones_like(old, dtype=torch.bool)
        loss = grpo_loss(scores, old, old, mask, torch.tensor([1, -1]), kl_weight=0)
        self.assertAlmostEqual(loss.item(), (-1.2 - 0.5 + 1.5 + 0.8) / 4)
        loss.backward()
        expected = torch.tensor([[0.0, -0.125], [0.375, 0.0]])
        torch.testing.assert_close(scores.grad, expected)

    def test_kl_penalty_with_zero_reward_advantage(self):
        scores = torch.tensor([[math.log(0.2)]], requires_grad=True)
        ref = torch.tensor([[math.log(0.4)]])
        mask = torch.ones(1, 1)
        loss = grpo_loss(scores, scores, ref, mask, torch.zeros(1), kl_weight=0.5)
        self.assertAlmostEqual(loss.item(), 0.5 * (1 - math.log(2)))
        loss.backward()
        self.assertAlmostEqual(scores.grad.item(), -0.5)

    def test_policy_gradient_matches_finite_differences(self):
        scores = torch.tensor([[-0.7, -0.8], [-1.2, -0.9]], dtype=torch.double)
        scores.requires_grad_()
        old = torch.full_like(scores, -0.8)
        ref = torch.full_like(scores, -1.2)
        mask = torch.tensor([[True, False], [True, True]])
        adv = torch.tensor([0.9, -0.7])
        torch.autograd.gradcheck(lambda x: grpo_loss(x, old, ref, mask, adv), (scores,))

    def test_invalid_groups_and_masks(self):
        for rewards in (torch.zeros(2, 1), torch.tensor([[1.0, math.nan]])):
            with self.assertRaises(ValueError):
                group_advantages(rewards)
        x = torch.zeros(1, 2)
        for bad_mask in (torch.zeros(1, 2), torch.tensor([[1, 2]]), torch.ones(2, 1)):
            with self.assertRaises(ValueError):
                grpo_loss(x, x, x, bad_mask, torch.ones(1))
