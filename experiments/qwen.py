"""Train or evaluate a single stage with a Qwen3 checkpoint."""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import torch

from evaluation.score import evaluate, summarize
from src.data import problems
from src.models import load_transformer
from src.training import fit


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    default = Path(__file__).resolve().parents[1] / "configs" / "qwen.json"
    parser.add_argument("stage", choices=("sft", "lora", "grpo", "dpo", "simpo", "eval"))
    parser.add_argument(
        "--model",
        default="Qwen/Qwen3-0.6B-Base",
        help="Hugging Face model ID or local checkpoint directory",
    )
    parser.add_argument("--data", choices=("gsm8k", "arithmetic"), default="gsm8k")
    parser.add_argument("--config", type=Path, default=default)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, required=True, help="A new run directory")
    parser.add_argument(
        "--save-model", action="store_true", help="Export trained weights and tokenizer"
    )
    parser.add_argument(
        "--steps", type=int, help="Override training minibatches or rollout groups"
    )
    parser.add_argument("--test-size", type=int)
    parser.add_argument("--max-tokens", type=int)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output directory already exists. Choose a new run name.")
    if args.stage == "eval" and (args.save_model or args.steps is not None):
        parser.error("Evaluation has no training steps or model export")
    for value in (args.steps, args.test_size, args.max_tokens):
        if value is not None and value < 1:
            parser.error("Steps, test size and token budget must be positive")
    return args


def checkpoint_info(name, model):
    path = Path(name)
    if not path.is_dir():
        return {"hub_id": name, "revision": getattr(model.config, "_commit_hash", None)}
    info = {"local_name": path.name}
    parent = path.parent / "run.json"
    if path.name == "model" and parent.is_file():
        info["parent_run_sha256"] = hashlib.sha256(parent.read_bytes()).hexdigest()
    return info


def main():
    args = arguments()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    if args.steps:
        cfg[args.stage]["steps"] = args.steps
    if args.max_tokens:
        cfg["max_tokens"] = args.max_tokens
    if args.test_size:
        cfg["test_size"] = args.test_size
    torch.manual_seed(cfg["seed"])
    test = problems(args.data, "test", cfg["test_size"])
    train = []
    if args.stage != "eval":
        train = problems(args.data, "train", cfg["train_size"], cfg["seed"])
        if {p.question for p in train}.intersection(p.question for p in test):
            raise ValueError("Training and test questions overlap")

    model, tokenizer = load_transformer(args.model, args.device)
    report = {
        "stage": args.stage,
        "source": args.data,
        "checkpoint": checkpoint_info(args.model, model.model),
        "device": args.device,
        "versions": {name: version(name) for name in ("torch", "transformers")},
        "config": cfg,
    }
    args.output.mkdir(parents=True)
    if train:
        report["training"] = fit(model, tokenizer, train, args.stage, cfg)
        if args.save_model:
            destination = args.output / "model"
            model.model.save_pretrained(destination)
            tokenizer.raw.save_pretrained(destination)

    records = evaluate(model, tokenizer, test, cfg["max_tokens"])
    report["evaluation"] = summarize(records)
    with (args.output / "scores.jsonl").open("w", encoding="utf-8") as stream:
        for record in records:
            print(json.dumps(record), file=stream)
    summary = json.dumps(report, indent=2, allow_nan=False)
    (args.output / "run.json").write_text(summary + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
