"""Greedy evaluation without storing the source questions or model responses."""

import hashlib

from src.data import parse_answer, prompt
from src.models import generate


def evaluate(model, tokenizer, examples, max_tokens):
    model.eval()
    records = []
    for example in examples:
        prefix = tokenizer.encode(prompt(example.question))
        (ids,) = generate(model, prefix, tokenizer.eos_token_id, max_tokens, greedy=True)
        text = tokenizer.decode(ids)
        parsed = parse_answer(text)
        key = f"{example.question}\0{example.answer}".encode()
        records.append(
            {
                "id": hashlib.sha256(key).hexdigest(),
                "correct": parsed == example.answer,
                "valid": parsed is not None,
                "tokens": len(ids) - int(ids[-1] == tokenizer.eos_token_id),
                "words": len(text.split()),
            }
        )
    return records


def summarize(records):
    n = len(records)
    return {
        "n": n,
        "correct": sum(r["correct"] for r in records),
        "valid": sum(r["valid"] for r in records),
        "mean_tokens": sum(r["tokens"] for r in records) / n,
    }
