# Running the experiments

[Project overview](../README.md) · [Original experiment notes](experiments.md)

Run commands from the project root. There are three ways to explore the work.

| Goal | Command | Dependencies |
| --- | --- | --- |
| Check the original paired statistics | `python -m evaluation.compare` | Python standard library |
| Train all five methods on generated arithmetic | `python -m experiments.demo` | PyTorch, CPU |
| Train a fresh Qwen3 checkpoint | `python -m experiments.qwen --help` | PyTorch, Transformers, Datasets |

## Rebuild the figures

```bash
python -m pip install -r requirements-figures.txt
python -m evaluation.figures
```

This command reads [results.json](../evaluation/results.json) and rewrites the three PNG files in `figures/`. Fresh training runs write to their own output directories and leave those figures alone.

## Understand the offline demo

Install [requirements.txt](../requirements.txt) and run the commands in the [README](../README.md). The [demo configuration](../configs/demo.json) sets the seed, learning rates, and number of updates.

The generator constructs all 200 ordered addition and subtraction questions over digits 0–9. It groups questions by unordered operand pair before splitting. If one operand pair is held out, neither operation nor either order appears in training. This gives 160 training and 40 test questions.

The demo uses a 64-unit GRU with a small arithmetic vocabulary. Full SFT and LoRA see both concise and verbose demonstrations. LoRA changes only the output projection. The train column evaluates the first 40 shuffled training examples, while the other columns count correct answers and parseable responses on the 40 held-out questions. In a small model these can diverge sharply.

GRPO samples several answers per prompt. Each exact match earns 1 point and a valid final answer line earns 0.1. Equal rewards give zero group advantages. The printed count of groups with unequal rewards indicates how often the policy received a relative signal. Clipped updates reuse the same rollouts and cached scores from the old policy.

For DPO and SimPO, each synthetic pair consists of a worked solution and the same solution preceded by “Here is my calculation.” This deliberately simple task checks the direction of a preference update. A model can learn to avoid a single phrase without learning to reason more efficiently.

## Run Qwen3 with public data

Use a separate environment if you want to keep the CPU installation minimal.

```bash
python -m pip install -r requirements-qwen.txt
python -m experiments.qwen --help
```

The defaults load [Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base) and [GSM8K](https://huggingface.co/datasets/openai/gsm8k) on first use. Supply a local Transformers directory with `--model` and use `--data arithmetic` to exercise the runner without downloading either resource.

The runner selects CUDA when available and otherwise uses the CPU. It uses FP32 parameters and AdamW. Full training requires substantial memory for parameters, gradients, optimizer states and activations. DPO and GRPO also keep a frozen reference. Start with a short LoRA run before allocating a full training job.

```bash
python -m experiments.qwen lora --steps 1 --test-size 2 --max-tokens 32 --output runs/check
```

### Train matched preference models

The small [Qwen configuration](../configs/qwen.json) samples 128 training examples and evaluates the first 16 test questions. It uses short runs for checking the pipeline. For a full evaluation, pass `--test-size 1319` with the same generation budget for each model. Training uses only the training split.

```bash
python -m experiments.qwen sft --output runs/sft --save-model
python -m experiments.qwen grpo --model runs/sft/model --output runs/grpo --save-model
python -m experiments.qwen dpo --model runs/grpo/model --output runs/dpo --save-model
python -m experiments.qwen simpo --model runs/grpo/model --output runs/simpo --save-model
python -m evaluation.compare runs/simpo/scores.jsonl runs/dpo/scores.jsonl
```

The final two training commands read the same GRPO export. To evaluate an existing export without changing its weights, use the following command.

```bash
python -m experiments.qwen eval --model runs/simpo/model --output runs/simpo-test --test-size 1319
```

Each invocation needs a new output path. The runner writes a configuration and summary to `run.json`, and one metric record per question to `scores.jsonl`. Records contain a hash of the question and gold answer, correctness, answer validity, token count excluding EOS, and word count. The comparison matches IDs across files, rejects missing or duplicate items, and reports the first file minus the second. Use the same tokenizer when comparing token counts. The `--save-model` option also writes a Transformers checkpoint in `model/`. LoRA weights are merged before export.

### Interpret new scores

- The prompt asks for one final line of the form `Answer: 42`. The parser removes valid thousands separators and matches the resulting string exactly against the numeric target. It rejects repeated answer markers or text following the final line.
- The standalone supervised stage uses public GSM8K solutions. Preference pairs use the synthetic preface described above. The original study used filtered OpenMathInstruct-2 data, course preference labels, a tagged answer format, a different reward function and a separate judge.
- Rollouts use the raw policy distribution. Evaluation uses greedy decoding. Each GRPO step collects a fresh group and performs the configured number of updates on that group. Each other step performs one update.
- The two workflows share the research question and learning objectives. Their metrics are not directly comparable. The historical results can be analyzed from aggregates but cannot be regenerated from the released examples.

## Tests

```bash
python -m unittest discover -s tests -v
```

The numerical tests check the causal shift, prompt and padding exclusion, preference gradients, low-rank merging, GRPO clipping, and exact paired statistics. The optional Transformers test constructs a random single-layer Qwen3 locally, trains each stage, exports and reloads checkpoints, and compares predictions. It skips automatically when Transformers is absent. The public dataset loader is tested with an in-memory fixture. The tests require no downloads.
