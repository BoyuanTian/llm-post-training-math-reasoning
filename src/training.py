"""Small training loops. One step draws a fresh minibatch or rollout group."""

import random
from copy import deepcopy

import torch
from torch.nn.utils import clip_grad_norm_

from .data import parse_answer, prompt
from .grpo import group_advantages, grpo_loss
from .lora import inject_lora, merge_lora
from .models import generate
from .preference import dpo_loss, simpo_loss
from .scoring import Batch


def labeled_batch(examples, tokenizer, device, *, paired, mixed=False):
    rows = []
    for index, example in enumerate(examples):
        prefix = tokenizer.encode(prompt(example.question))
        if paired:
            texts = (example.preferred, example.rejected)
        else:
            # In the CPU demo both styles appear before preferences are learned.
            texts = (example.rejected if mixed and index % 2 else example.preferred,)
        for text in texts:
            rows.append((prefix, tokenizer.encode(text) + [tokenizer.eos_token_id]))
    return Batch.pack(rows, device)


def rollouts(model, tokenizer, examples, group_size, max_tokens, device):
    rows, rewards = [], []
    for example in examples:
        prefix = tokenizer.encode(prompt(example.question))
        responses = generate(
            model, prefix, tokenizer.eos_token_id, max_tokens, samples=group_size
        )
        rows.extend((prefix, response) for response in responses)
        answers = [parse_answer(tokenizer.decode(r)) for r in responses]
        # Exact matches earn one point. Give a small bonus for parseable output.
        rewards.append([float(a == example.answer) + 0.1 * (a is not None) for a in answers])
    return Batch.pack(rows, device), torch.tensor(rewards, device=device)


def fit(model, tokenizer, examples, stage, config):
    """Update model in place. Return run diagnostics, merging any LoRA weights."""
    cfg = config[stage]
    rng = random.Random(config["seed"])
    torch.manual_seed(config["seed"])
    if cfg["steps"] < 1 or not 1 <= cfg["batch_size"] <= len(examples):
        raise ValueError("Use positive steps and a batch no larger than the training set")
    if stage == "grpo" and (cfg["updates"] < 1 or cfg["group_size"] < 2):
        raise ValueError("GRPO requires at least one update and two rollouts per prompt")
    if stage == "lora":
        inject_lora(model, cfg["targets"], rank=cfg["rank"], alpha=cfg["alpha"])

    # Keep dropout off even when differentiating the policy. A fresh forward
    # pass must agree with the sampling distribution before the first update.
    model.eval()
    reference = None
    if stage in {"dpo", "grpo"}:
        reference = deepcopy(model).requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg["lr"], betas=(0.9, 0.95), weight_decay=0.1)
    device = params[0].device
    losses, rewards = [], []

    optimizer.zero_grad(set_to_none=True)

    def update(loss):
        loss.backward()
        clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        losses.append(loss.item())

    for _ in range(cfg["steps"]):
        sample = rng.sample(examples, cfg["batch_size"])
        if stage == "grpo":
            batch, scores = rollouts(
                model, tokenizer, sample, cfg["group_size"], config["max_tokens"], device
            )
            rewards.append(scores)
            advantages = group_advantages(scores).flatten()
            with torch.no_grad():
                old = batch.score(model)
                baseline = batch.score(reference)
            for _ in range(cfg["updates"]):
                update(
                    grpo_loss(
                        batch.score(model),
                        old,
                        baseline,
                        batch.mask,
                        advantages,
                        kl_weight=cfg["kl_weight"],
                    )
                )
        elif stage in {"sft", "lora"}:
            batch = labeled_batch(
                sample, tokenizer, device, paired=False, mixed=cfg.get("mixed", False)
            )
            update(batch.sft_loss(model))
        elif stage in {"dpo", "simpo"}:
            batch = labeled_batch(sample, tokenizer, device, paired=True)
            sums = batch.score(model).sum(dim=1)
            if stage == "dpo":
                with torch.no_grad():
                    baseline = batch.score(reference).sum(dim=1)
                update(dpo_loss(sums, baseline, beta=cfg["beta"]))
            else:
                lengths = batch.mask.sum(dim=1)
                update(simpo_loss(sums, lengths, beta=cfg["beta"], gamma=cfg["gamma"]))
        else:
            raise ValueError(f"Unknown stage: {stage}")

    if stage == "lora":
        merge_lora(model)
    info = {
        "trainable": sum(p.numel() for p in params),
        "updates": len(losses),
        "loss_first": losses[0],
        "loss_last": losses[-1],
    }
    if rewards:
        scores = torch.cat(rewards)
        info["mean_reward"] = scores.mean().item()
        info["groups_with_contrast"] = int((scores.amax(1) > scores.amin(1)).sum())
    return info
