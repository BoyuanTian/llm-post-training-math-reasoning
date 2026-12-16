# Does a shorter solution preserve the answer?

[Project overview](../README.md) · [Aggregate data](../evaluation/results.json) · [Analysis script](../evaluation/compare.py)

## Why compare these two objectives?

We observed a trade-off after training DPO with a consistent preference for brevity. The model wrote 99.4 words per GSM8K answer on average, down from 112.4 for its GRPO starting point. It also solved 28 fewer problems. I tested whether normalizing each response score by its own length could recover some of those answers.

In each of the 256 pairs, both responses gave the same final answer, including cases where it was wrong. Set B always favored the shorter version. The median preferred and rejected lengths were 48 and 59 words. These labels reward a style choice and provide no direct signal about which numeric answer is correct.

## Training history

All reported results here come from the original Qwen3-0.6B-Base experiments. The [run guide](running.md) describes a smaller independent implementation.

1. **Supervised training.** We filtered the augmented GSM8K portion of OpenMathInstruct-2 into 5,000 training examples and 500 validation examples. Full SFT and rank-16 LoRA each ran for 200 updates with effective batch size 32. We selected exports by validation loss. Full SFT at step 160 solved 826 test problems. LoRA at step 200 solved 766 with about 1.34% as many trainable parameters.
2. **Verifiable rewards.** The selected full SFT checkpoint initialized both the trainable policy and the frozen GRPO reference. We trained on 6,973 GSM8K training questions and rewarded correct final answers and formatting. With eight completions per prompt, the policy solved 884 test problems at step 200 and 888 at step 400.
3. **Preference learning.** Both DPO policies and SimPO started from the same step-400 GRPO model. Sets A and B differed only in the preference labels. We trained SimPO with set B, so DPO-B is its matched baseline. DPO-A solved three more problems than GRPO but learned from a different labeling rule.

### GRPO group size

![Mean training reward and rollout time for 2, 4 and 8 completions per prompt](../figures/group-size.png)

With eight prompts per update, increasing the group size from two to eight quadrupled the number of sampled completions. Mean rollout time went from 1.163 to 1.478 seconds, roughly a 27% increase. Each point summarizes steps 11–50 of one run. The whiskers show variation across steps within each run. Measuring variation across independent runs would require more seeds. Training reward and test accuracy measure different outcomes.

## The matched comparison

Let $s_\theta(y)$ be the sum of the completion token log probabilities given the question, and let $T_y$ count those tokens. Write $\Delta$ for the preferred score minus the rejected score. Both objectives minimize $\log(1+\exp(-z))$.

| Objective | Preference logit | Original settings |
| --- | --- | --- |
| DPO-B | $z = \beta_D \Delta(s_\theta - s_{\mathrm{ref}})$ | $\beta_D = 0.1$ |
| SimPO | $z = \beta_S \Delta(s_\theta/T_y) - \gamma$ | $\beta_S = 2$, $\gamma = 1$ |

For SimPO, the two sums are divided by **their own** token counts before subtraction. A mean log-probability gap of 0.5 puts the pair exactly at the decision boundary. The loss is then $\log 2$ and the gradient still pushes the preferred response up. The [gradient test](../tests/test_objectives.py) checks that the shorter response receives a larger gradient per token at that boundary.

The original comparison used seed 42, 100 updates of 16 pairs, and a peak learning rate of $3 \times 10^{-7}$. Each method saw 1,600 pair presentations. We used the same greedy decoding settings, including a 768-token output limit and a 4,096-token context. DPO-B predictions came from the earlier run. Strict accuracy required an extractable tagged answer that matched the gold answer.

### Five fewer correct answers concealed 131 changes

| GSM8K test | DPO-B correct | DPO-B incorrect | Total |
| --- | ---: | ---: | ---: |
| SimPO correct | 792 | 63 | 855 |
| SimPO incorrect | 68 | 396 | 464 |
| Total | 860 | 459 | 1,319 |

The net difference was −0.38 percentage points. The exact paired test compares the 63 and 68 discordant outcomes. Its two-sided *p* value of 0.727 leaves the direction of a small accuracy difference unresolved. This experiment does not establish equivalence.

### Where the judge favored SimPO

The judge compared the two generated responses for each of 100 separate questions. We kept incorrect answers and ties. Output length averaged 136.41 tokens for SimPO and 145.88 for DPO-B. These are generated tokens on the judge pool. The full GSM8K comparison measures whitespace-delimited words.

| Correct answer from | SimPO wins | DPO-B wins | Ties | Questions |
| --- | ---: | ---: | ---: | ---: |
| Both | 36 | 14 | 31 | 81 |
| SimPO only | 4 | 0 | 0 | 4 |
| DPO-B only | 0 | 10 | 0 | 10 |
| Neither | 0 | 1 | 4 | 5 |
| **Total** | **40** | **25** | **35** | **100** |

When just one policy was correct, the judge chose it in all 14 cases. When both were correct, the judge favored SimPO more often. Across the 65 decisive comparisons, a two-sided sign test gives *p* = 0.082. A single model judge cannot establish how people would rank the responses.

## Limits and next experiment

This comparison used one seed, one set of 256 preferences, and one judge. Changing from DPO to SimPO also changes the reference model, score normalization, and target margin together. To isolate the effect of length normalization, I would fix the reference policy and margin, vary the length exponent, and repeat with multiple seeds.

The aggregate file contains no prompts or generated answers. LoRA figures come from the original report and evaluation log. DPO-A comes from the report. The other reported test counts were checked against saved predictions, and the group-size statistics against training logs. The historical command recomputes paired statistics from these totals. It cannot rerun the private judge or regenerate the original model outputs.
