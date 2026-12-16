# Language Model Post-Training for Mathematical Reasoning

**Can a model write shorter math solutions without losing correct answers?**

I trained Qwen3-0.6B-Base with Simple Preference Optimization (SimPO) and compared it with our Direct Preference Optimization (DPO-B) baseline. Both runs used the same 256 preference pairs. SimPO solved **855 of 1,319** GSM8K problems, five fewer than DPO-B. On a separate set of 100 questions, it used **6.5% fewer tokens** per answer.

![GSM8K accuracy against answer length and a separate comparison of SimPO and DPO-B on 100 questions](figures/preferences.png)

[Experiment notes](docs/experiments.md) · [Run on Qwen3](docs/running.md) · [Preference losses](src/preference.py) · [Tests](tests/)

## My contribution

This was a three-person project in ECE 498JH, AI Systems and Engineering, at the University of Illinois Urbana-Champaign. We prepared supervised data, fine-tuned Qwen3, trained a GRPO policy, and compared two sets of DPO labels.

For the final experiment, I implemented SimPO in PyTorch, wrote tests for length normalization and gradients, and ran the comparison against our DPO-B checkpoint. I wanted to know which answers changed when the model learned to be concise.

The figures summarize our original team experiments. This standalone implementation uses new training and evaluation code, a small offline demo, and an optional public-data workflow. It excludes the course framework, private preference pairs, judge service, and team checkpoints.

## Check the results

From the repository root, run the paired analysis with Python alone.

```bash
python -m evaluation.compare
```

The script recomputes the differences and exact tests from [aggregate counts](evaluation/results.json). **131 questions changed outcome** between DPO-B and SimPO. SimPO got 63 right that DPO-B missed and missed 68 that DPO-B got right. The paired result gives little evidence for a difference in strict accuracy (two-sided McNemar test, *p* = 0.727).

On the 100-question judge pool, SimPO won 40 comparisons, lost 25, and tied 35. The judge favored SimPO most often when both models were already correct. In that subset the split was 36 wins, 14 losses, and 31 ties.

## Run the CPU demo

Use Python 3.11 or 3.12. Once PyTorch is installed, the demo runs offline.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m experiments.demo
python -m unittest discover -s tests -v
```

The demo fits a small GRU to generated arithmetic. It compares full supervised fine-tuning (SFT) with low-rank adaptation (LoRA), then runs group relative policy optimization (GRPO) from the full SFT model. DPO and SimPO each start from identical GRPO weights.

Compare the **Train**, **Test**, and **Valid (test)** columns. The model can learn the answer format and memorize training examples while failing on new operand pairs. Use the demo to check the training code. The Qwen3 results below come from the original experiments.

## Original Qwen3 experiments

![Strict accuracy on 1,319 GSM8K questions for LoRA, full SFT, two GRPO checkpoints, two DPO runs and SimPO](figures/accuracy.png)

Full SFT solved 826 problems. GRPO solved 888 after 400 steps, a gain of **4.70 percentage points**. Two DPO runs used the same pairs with different labels. Set A selected the shorter response 117 times. Set B selected it in all 256 pairs, which made DPO-B the relevant comparison for SimPO.

The [experiment notes](docs/experiments.md) cover the group-size ablation, evaluation protocol, and limitations. The [run guide](docs/running.md) shows how to train and compare fresh checkpoints with public GSM8K data.

## Implementation

| Component | What to inspect |
| --- | --- |
| [Token scoring](src/scoring.py) | Shifted targets, completion masks and token-weighted SFT loss |
| [LoRA](src/lora.py) | Frozen projections, low-rank updates and merging |
| [GRPO](src/grpo.py) | Group advantages, clipped policy ratios and a sampled KL penalty |
| [DPO and SimPO](src/preference.py) | Reference-relative sequence scores and length-normalized scores |
| [Training](src/training.py) | Sampling, optimization and frozen references |
| [Paired evaluation](evaluation/compare.py) | Matched question IDs, exact tests and response lengths |

## Acknowledgments and references

Credit for the original experiments is shared with my two teammates. The course staff provided the original training framework, preference pairs, and model judge. The standalone examples use a different, synthetic preference task.

- [Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base), [GSM8K](https://huggingface.co/datasets/openai/gsm8k) and [OpenMathInstruct-2](https://huggingface.co/datasets/nvidia/OpenMathInstruct-2)
- [LoRA](https://arxiv.org/abs/2106.09685) and [DeepSeekMath / GRPO](https://arxiv.org/abs/2402.03300)
- [Direct Preference Optimization](https://arxiv.org/abs/2305.18290) and [SimPO](https://arxiv.org/abs/2405.14734)
