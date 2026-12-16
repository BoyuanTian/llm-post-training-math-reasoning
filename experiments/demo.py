"""Exercise all five methods on CPU with no datasets or weights to download."""

import json
from copy import deepcopy
from pathlib import Path

import torch

from evaluation.score import evaluate, summarize
from src.data import problems
from src.models import ArithmeticTokenizer, TinyLM
from src.training import fit


def demo(config):
    torch.manual_seed(config["seed"])
    train = problems("arithmetic", "train", config["train_size"], config["seed"])
    test = problems("arithmetic", "test", config["test_size"])
    tokenizer = ArithmeticTokenizer()
    base = TinyLM()
    results = {}

    def run(stage, model):
        info = fit(model, tokenizer, train, stage, config)
        scores = evaluate(model, tokenizer, test, config["max_tokens"])
        seen = evaluate(model, tokenizer, train[: len(test)], config["max_tokens"])
        results[stage] = {
            **info,
            **summarize(scores),
            "train_correct": summarize(seen)["correct"],
            "train_n": len(seen),
        }
        return model

    run("lora", deepcopy(base))
    sft = run("sft", base)
    grpo = run("grpo", sft)
    # Both preference runs begin from identical GRPO weights.
    run("dpo", deepcopy(grpo))
    run("simpo", grpo)
    return results


def main():
    torch.set_num_threads(1)
    path = Path(__file__).resolve().parents[1] / "configs" / "demo.json"
    print("CPU demo | generated arithmetic | randomly initialized GRU")
    print("Losses have different scales. Train and test show correct answers.\n")
    print(
        f"{'Stage':<9}{'Trainable':>11}{'Updates':>10}{'First loss':>13}{'Last loss':>12}"
        f"{'Train':>10}{'Test':>11}{'Valid (test)':>15}"
    )
    results = demo(json.loads(path.read_text()))
    names = {"lora": "LoRA", "sft": "SFT", "grpo": "GRPO", "dpo": "DPO", "simpo": "SimPO"}
    for name, r in results.items():
        valid = f"{r['valid']}/{r['n']}"
        seen = f"{r['train_correct']}/{r['train_n']}"
        correct = f"{r['correct']}/{r['n']}"
        print(
            f"{names[name]:<9}{r['trainable']:>11,}{r['updates']:>10}"
            f"{r['loss_first']:>13.4f}{r['loss_last']:>12.4f}{seen:>10}{correct:>11}{valid:>15}"
        )

    print(f"\nRollout groups with unequal rewards: {results['grpo']['groups_with_contrast']}")


if __name__ == "__main__":
    main()
