"""Rebuild the three historical figures offline with python -m evaluation.figures."""

import json
from math import sqrt
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "figures"

INK, MUTED, GRID = "#182D42", "#50667A", "#DDE5ED"
TEAL, OCHRE, STEEL = "#00776F", "#B05418", "#466583"
COLORS = {"simpo": TEAL, "dpo_b": OCHRE, "tie": "#728495"}
NAMES = {
    "lora": "LoRA SFT",
    "sft": "Full SFT",
    "grpo_200": "GRPO · 200",
    "grpo": "GRPO · 400",
    "dpo_a": "DPO-A",
    "dpo_b": "DPO-B",
    "simpo": "SimPO",
    "tie": "Tie",
}


def canvas(title, subtitle, height):
    fig = plt.figure(figsize=(10, height))
    fig.text(0.045, 1 - 0.40 / height, title, fontsize=18, weight="bold")
    fig.text(0.045, 1 - 0.71 / height, subtitle, fontsize=11, color=MUTED)
    return fig


def save(fig, name):
    fig.savefig(OUT / name, dpi=180, facecolor="white")
    plt.close(fig)


def accuracy(test):
    n = test["n"]
    fig = canvas(
        "Strict accuracy on GSM8K", f"{n:,} test questions   /   Zero-shot greedy decoding", 4.7
    )
    ax = fig.add_axes([0.225, 0.125, 0.545, 0.64])
    ax.set(xlim=(55.5, 68.5), ylim=(-0.55, 7.6), xticks=range(56, 69, 2))
    ax.xaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.set_yticks([])
    ax.grid(axis="x")
    for y in (2.75, 5.25):
        ax.axhline(y, xmin=-0.33, xmax=1.34, color=GRID, lw=0.8, clip_on=False)
    for x, title in ((-0.33, "Checkpoint"), (1.19, "Accuracy"), (1.34, "Correct")):
        ax.text(
            x,
            1.04,
            title,
            transform=ax.transAxes,
            fontsize=10,
            ha="left" if x < 0 else "right",
            color=MUTED,
            weight="bold",
        )
    rows = ["lora", "sft", "grpo_200", "grpo", "dpo_a", "dpo_b", "simpo"]
    for key, y in zip(rows, [7, 6, 4.5, 3.5, 2, 1, 0]):
        correct = test["models"][key]["correct"]
        pct = 100 * correct / n
        color = COLORS.get(key, STEEL)
        ax.scatter(pct, y, s=90, color=color, zorder=3)
        for x, text in ((-0.33, NAMES[key]), (1.19, f"{pct:.2f}%"), (1.34, str(correct))):
            ax.text(
                x,
                y,
                text,
                transform=ax.get_yaxis_transform(),
                va="center",
                color=color if key in COLORS else INK,
                ha="left" if x < 0 else "right",
                weight="bold" if x == 1.19 else "normal",
            )
    save(fig, "accuracy.png")


def group_size(ablation):
    start, end = ablation["steps"]
    fig = canvas(
        "GRPO group size",
        f"Steps {start}–{end}   /   {ablation['prompts_per_step']} prompts per update"
        "   /   K completions per prompt",
        3.85,
    )
    runs = ablation["runs"]
    for left, key, title, ticks, limits in [
        (0.117, "reward", "Mean training reward", [0.3, 0.4, 0.5, 0.6], (0.27, 0.74)),
        (0.592, "rollout_sec", "Mean rollout time (seconds)", [1, 1.2, 1.4, 1.6], (0.85, 1.8)),
    ]:
        ax = fig.add_axes([left, 0.235, 0.35, 0.45])
        ax.set_title(title, loc="left", pad=9)
        ax.set(xlim=limits, xticks=ticks, ylim=(-0.5, 2.5))
        ax.set_yticks([2, 1, 0], labels=[f"K = {r['k']}" for r in runs])
        ax.grid(axis="x")
        for i, row in enumerate(runs):
            value = row[f"{key}_mean"]
            spread = sqrt(row[f"{key}_variance"])
            ax.errorbar(
                value,
                2 - i,
                xerr=spread,
                fmt="o",
                ms=8,
                lw=2,
                color=STEEL,
                capsize=4,
                capthick=1.5,
            )
            ax.text(
                1,
                2 - i,
                f"{value:.3f}",
                transform=ax.get_yaxis_transform(),
                va="center",
                ha="right",
                fontsize=10.5,
                weight="bold",
            )
    fig.text(
        0.045,
        0.065,
        "Dots show means. Whiskers show one standard deviation across steps in each run.",
        color=MUTED,
        fontsize=10,
    )
    save(fig, "group-size.png")


def preferences(test, pool):
    fig = canvas(
        "Response length and model preference",
        "Both preference methods started from the same GRPO checkpoint.",
        4.45,
    )
    ax = fig.add_axes([0.105, 0.19, 0.352, 0.485])
    ax.set_title(f"GSM8K test  ·  {test['n']:,} questions", loc="left", pad=14)
    ax.set(
        xlim=(91, 117),
        ylim=(64, 68.25),
        xticks=[95, 100, 105, 110, 115],
        yticks=[64, 65, 66, 67, 68],
        xlabel="Mean words per response",
        ylabel="Strict accuracy",
    )
    ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.grid()
    for key, dx, dy in [
        ("grpo", -10, -6),
        ("dpo_a", -10, 12),
        ("dpo_b", 9, 6),
        ("simpo", 9, -13),
    ]:
        row = test["models"][key]
        x, y = row["mean_words"], 100 * row["correct"] / test["n"]
        color = COLORS.get(key, STEEL)
        ax.scatter(x, y, s=80, color=color, zorder=3)
        label = "GRPO" if key == "grpo" else NAMES[key]
        ax.annotate(
            label,
            (x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            color=color,
            ha="left" if dx > 0 else "right",
            weight="bold",
            fontsize=10,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
        )
    ax = fig.add_axes([0.555, 0.36, 0.4, 0.315])
    ax.set_title(f"Judge pool  ·  {pool['n']} comparisons", loc="left", pad=14)
    ax.set(xlim=(-18, 48), ylim=(-0.5, 2.5), xticks=[], yticks=[])
    for i, key in enumerate(["simpo", "tie", "dpo_b"]):
        n = pool["verdicts"][key]
        ax.barh(2 - i, n, height=0.47, color=COLORS[key])
        label = "Tie" if key == "tie" else f"{NAMES[key]} wins"
        ax.text(-18, 2 - i, label, va="center", color=INK)
        ax.text(n + 1.2, 2 - i, str(n), weight="bold", va="center")
    fig.text(
        0.555, 0.24, "Mean tokens per response on the judge pool", fontsize=10, color=MUTED
    )
    for left, key in ((0.555, "simpo"), (0.76, "dpo_b")):
        tokens = pool["models"][key]["mean_tokens"]
        fig.text(left, 0.16, f"{NAMES[key]}  {tokens:.2f}", weight="bold", color=COLORS[key])
    save(fig, "preferences.png")


def main():
    plt.switch_backend("Agg")
    results = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
    OUT.mkdir(exist_ok=True)
    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "text.color": INK,
            "axes.titleweight": "bold",
            "axes.titlesize": 12,
            "axes.labelcolor": MUTED,
            "axes.labelpad": 8,
            "axes.axisbelow": True,
            "axes.spines.top": False,
            "axes.spines.bottom": False,
            "axes.spines.left": False,
            "axes.spines.right": False,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "xtick.major.pad": 7,
            "ytick.major.pad": 7,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "grid.color": GRID,
        }
    ):
        accuracy(results["gsm8k_test"])
        group_size(results["grpo_ablation"])
        preferences(results["gsm8k_test"], results["judge_pool"])


if __name__ == "__main__":
    main()
