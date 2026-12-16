"""Two backends with the same logits and incremental decoding interface."""

import torch
from torch import nn

from .data import INSTRUCTION, PREFACE


class ArithmeticTokenizer:
    """A fixed vocabulary for the generated arithmetic task.

    Collapse boilerplate to keep the CPU demo short. Operands and answers
    always use individual digits, including numbers unseen in training.
    """

    pieces = (
        INSTRUCTION,
        "What is ",
        PREFACE,
        "Answer: ",
        " + ",
        " - ",
        " = ",
        "?\n",
        ".\n",
        "-",
        *"0123456789",
    )
    eos_token_id = len(pieces)

    def encode(self, text):
        ids = []
        while text:
            for index, piece in enumerate(self.pieces):
                if text.startswith(piece):
                    ids.append(index)
                    text = text[len(piece) :]
                    break
            else:
                raise ValueError("Text outside the arithmetic vocabulary")
        return ids

    def decode(self, ids):
        return "".join(self.pieces[i] for i in ids if i != self.eos_token_id)


class TinyLM(nn.Module):
    """Small, randomly initialized arithmetic model for exercising the pipeline on CPU."""

    def __init__(self, width=64):
        super().__init__()
        vocab_size = ArithmeticTokenizer.eos_token_id + 1
        self.embed = nn.Embedding(vocab_size, width)
        self.rnn = nn.GRU(width, width, batch_first=True)
        self.head = nn.Linear(width, vocab_size)

    def forward(self, ids, state=None, *, cache=False):
        hidden, state = self.rnn(self.embed(ids), state)
        if cache:
            hidden = hidden[:, -1:]
        return self.head(hidden), state


class TransformerLM(nn.Module):
    """Adapter for a Hugging Face decoder-only model with a KV cache."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, ids, state=None, *, cache=False):
        out = self.model(input_ids=ids, use_cache=cache, past_key_values=state)
        return out.logits, out.past_key_values


class TextTokenizer:
    def __init__(self, tokenizer):
        self.raw = tokenizer
        self.eos_token_id = tokenizer.eos_token_id
        if self.eos_token_id is None:
            raise ValueError("A tokenizer with an EOS token is required")

    def encode(self, text):
        return self.raw.encode(text, add_special_tokens=False)

    def decode(self, ids):
        return self.raw.decode(ids, skip_special_tokens=True)


def load_transformer(name, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # Keep the Qwen tokenizer's own split pattern on local exports that
    # omit version metadata. Mistral's optional regex patch is unrelated.
    tokenizer = TextTokenizer(AutoTokenizer.from_pretrained(name, fix_mistral_regex=False))
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
    return TransformerLM(model).to(device), tokenizer


@torch.no_grad()
def generate(model, prefix, eos, max_tokens, *, samples=1, greedy=False):
    """Return sampled token IDs, including the first EOS if emitted.

    Draw from the unmodified policy for GRPO. Retaining IDs avoids changing
    the sampled actions through decoding followed by re-tokenization.
    """
    if not prefix or samples < 1 or max_tokens < 1:
        raise ValueError("Provide a prompt, at least one sample and a token budget")
    device = next(model.parameters()).device
    ids = torch.tensor([prefix] * samples, device=device)
    done = torch.zeros(samples, dtype=torch.bool, device=device)
    state, outputs = None, []
    for _ in range(max_tokens):
        logits, state = model(ids, state, cache=True)
        scores = logits[:, -1].float()
        if greedy:
            ids = scores.argmax(dim=1, keepdim=True)
        else:
            ids = torch.multinomial(scores.softmax(dim=1), 1)
        outputs.append(ids)
        done |= ids[:, 0].eq(eos)
        if done.all():
            break

    rows = torch.cat(outputs, dim=1).tolist()
    return [row[: row.index(eos) + 1] if eos in row else row for row in rows]
