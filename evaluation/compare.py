"""Compare historical aggregates or two JSONL evaluations, always first minus second."""

import argparse
import json
from math import comb
from pathlib import Path


def exact_p(wins, losses):
    """Two-sided sign test, also the exact McNemar test for discordant pairs."""
    n = wins + losses
    if n == 0:
        return 1.0
    tail = sum(comb(n, k) for k in range(min(wins, losses) + 1))
    return min(1.0, 2 * tail / (1 << n))


def accuracy(n, a, b, both):
    left, right = a - both, b - both
    if n <= 0 or min(both, left, right, n - both - left - right) < 0:
        raise ValueError("Inconsistent paired accuracy counts")
    return (
        f"Accuracy     {a}/{n} ({a/n:.2%}) vs {b}/{n} ({b/n:.2%})"
        f"   {100*(a-b)/n:+.2f} pp\n"
        f"Discordant   {left} first only, {right} second only"
        f"   exact McNemar p = {exact_p(left, right):.4g}"
    )


def length(unit, a, b):
    change = f" ({(a-b)/b:+.2%})" if b else ""
    return f"Mean {unit:<8}{a:.2f} vs {b:.2f}   {a-b:+.2f}{change}"


def historical(data):
    test, pool = data["gsm8k_test"], data["judge_pool"]
    for section, counts in (
        (test, test["paired_correct"]),
        (pool, {k: sum(row.values()) for k, row in pool["by_correctness"].items()}),
    ):
        if any(type(v) is not int or v < 0 for v in counts.values()):
            raise ValueError("Expected nonnegative integer counts")
        if sum(counts.values()) != section["n"]:
            raise ValueError("Paired counts do not sum to sample size")
        for model in ("simpo", "dpo_b"):
            if counts["both"] + counts[model + "_only"] != section["models"][model]["correct"]:
                raise ValueError(f"Inconsistent correct count for {model}")

    rows, votes = pool["by_correctness"], pool["verdicts"]
    if any(type(v) is not int or v < 0 for row in rows.values() for v in row.values()):
        raise ValueError("Expected nonnegative integer verdict counts")
    if sum(votes.values()) != pool["n"]:
        raise ValueError("Judge counts do not sum to sample size")
    for key in ("simpo", "dpo_b", "tie"):
        if sum(row[key] for row in rows.values()) != votes[key]:
            raise ValueError(f"Inconsistent judge count for {key}")

    a, b = test["models"]["simpo"], test["models"]["dpo_b"]
    wins, losses = votes["simpo"], votes["dpo_b"]
    return "\n".join(
        [
            "Historical GSM8K test | SimPO minus DPO-B",
            accuracy(test["n"], a["correct"], b["correct"], test["paired_correct"]["both"]),
            length("words", a["mean_words"], b["mean_words"]),
            f"\nSeparate judge pool | {pool['n']} questions",
            f"SimPO        {wins} wins, {losses} losses, {votes['tie']} ties",
            f"Sign test    p = {exact_p(wins, losses):.4g} (two-sided, ties excluded)",
            length(
                "tokens",
                pool["models"]["simpo"]["mean_tokens"],
                pool["models"]["dpo_b"]["mean_tokens"],
            ),
        ]
    )


def load_rows(path):
    rows = {}
    with path.open(encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            row = json.loads(line)
            key = row.get("id") if isinstance(row, dict) else None
            if not isinstance(key, str) or not key.strip() or key in rows:
                raise ValueError(f"{path} line {i} has a missing or duplicate ID")
            if (
                any(type(row.get(k)) is not bool for k in ("valid", "correct"))
                or any(type(row.get(k)) is not int or row[k] < 0 for k in ("tokens", "words"))
                or (row["correct"] and not row["valid"])
            ):
                raise ValueError(f"{path} line {i} has invalid metrics")
            rows[key] = row
    if not rows:
        raise ValueError(f"{path} has no samples")
    return rows


def compare(first, second):
    a, b = load_rows(first), load_rows(second)
    if a.keys() != b.keys():
        raise ValueError("Evaluations have different sets of question IDs")
    n = len(a)
    both = sum(a[i]["correct"] and b[i]["correct"] for i in a)

    def counts(key):
        return [sum(row[key] for row in group.values()) for group in (a, b)]

    report = [
        f"Paired evaluation | {first} minus {second}",
        accuracy(n, *counts("correct"), both),
    ]
    for unit in ("tokens", "words"):
        x, y = counts(unit)
        report.append(length(unit, x / n, y / n))
    return "\n".join(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="*", metavar="FILE")
    paths = parser.parse_args().files
    if len(paths) not in (0, 2):
        parser.error("Provide either two JSONL paths or none for historical results")
    try:
        if paths:
            print(compare(*paths))
        else:
            path = Path(__file__).with_name("results.json")
            print(historical(json.loads(path.read_text(encoding="utf-8"))))
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
