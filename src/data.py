"""Offline arithmetic and optional GSM8K examples for the standalone runs."""

import re
from dataclasses import dataclass
from itertools import combinations_with_replacement, product
from random import Random


INSTRUCTION = "Show your work. End with 'Answer: <number>'.\n"
PREFACE = "Here is my calculation.\n"


@dataclass(frozen=True)
class Problem:
    question: str
    work: str
    answer: str

    @property
    def preferred(self) -> str:
        return f"{self.work}\nAnswer: {self.answer}"

    @property
    def rejected(self) -> str:
        """Synthetic verbosity control. The calculation and answer stay fixed."""
        return PREFACE + self.preferred


def prompt(question: str) -> str:
    return f"{INSTRUCTION}{question.strip()}\n"


_NUMBER = re.compile(r"-?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?")


def parse_answer(completion: str) -> str | None:
    """Accept one final answer line and remove only valid thousands separators."""
    lines = completion.splitlines()
    if not lines or completion.count("Answer:") != 1:
        return None
    if not lines[-1].startswith("Answer: "):
        return None
    value = lines[-1].removeprefix("Answer: ")
    return value.replace(",", "") if _NUMBER.fullmatch(value) else None


def _arithmetic(split: str) -> list[Problem]:
    # Fix the partition independently of the training seed. Keep both operand
    # orders and both operations together, even when the caller changes seeds.
    pairs = list(combinations_with_replacement(range(10), 2))
    Random(42).shuffle(pairs)
    held_out = set(pairs[:11])
    rows = []
    for a, b in product(range(10), repeat=2):
        is_test = (min(a, b), max(a, b)) in held_out
        if is_test != (split == "test"):
            continue
        for op, value in (("+", a + b), ("-", a - b)):
            expr = f"{a} {op} {b}"
            rows.append(Problem(f"What is {expr}?", f"{expr} = {value}.", str(value)))
    return rows


def _from_gsm8k(row: dict[str, str]) -> Problem:
    work, separator, final = row["answer"].rpartition("####")
    if not separator or not work.strip() or not _NUMBER.fullmatch(final.strip()):
        raise ValueError("Expected a GSM8K solution ending in #### and a number")
    return Problem(row["question"].strip(), work.strip(), final.strip().replace(",", ""))


def problems(source: str, split: str, limit: int, seed: int = 42) -> list[Problem]:
    """Sample training rows without replacement. Test order is seed-independent."""
    if split not in {"train", "test"}:
        raise ValueError("split must be train or test")
    if limit < 1:
        raise ValueError("limit must be positive")
    if source == "arithmetic":
        rows = _arithmetic(split)
    elif source == "gsm8k":
        from datasets import load_dataset

        rows = load_dataset("openai/gsm8k", "main", split=split)
    else:
        raise ValueError("source must be arithmetic or gsm8k")

    if limit > len(rows):
        raise ValueError(f"{source} {split} has only {len(rows)} examples")
    indices = list(range(len(rows)))
    if split == "train":
        Random(seed).shuffle(indices)
    if source == "gsm8k":
        return [_from_gsm8k(rows[i]) for i in indices[:limit]]
    return [rows[i] for i in indices[:limit]]
