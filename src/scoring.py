"""Share one causal alignment across all four training objectives."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence


@dataclass(frozen=True)
class Batch:
    inputs: Tensor
    targets: Tensor
    mask: Tensor

    @classmethod
    def pack(cls, rows: list[tuple[list[int], list[int]]], device: torch.device):
        """Right-pad prompt/completion pairs. The last prompt token predicts
        the first completion token. Token 0 is just a filler after the sequence.
        """
        if not rows or any(not p or not c for p, c in rows):
            raise ValueError("Every row needs a nonempty prompt and completion")
        ids = pad_sequence([torch.tensor(p + c) for p, c in rows], batch_first=True)
        # Positions are in the unshifted sequence, starting at the second token.
        position = torch.arange(1, ids.size(1))
        start = torch.tensor([len(p) for p, _ in rows])[:, None]
        end = torch.tensor([len(p) + len(c) for p, c in rows])[:, None]
        mask = (position >= start) & (position < end)
        ids = ids.to(device)
        return cls(ids[:, :-1], ids[:, 1:], mask.to(device))

    def score(self, model: nn.Module) -> Tensor:
        """Return one log probability per target, with prompt/padding set to zero."""
        logits, _ = model(self.inputs)
        # Upcast only positions we score. The vocabulary can be much larger
        # than the sequence, so avoid an extra full log-softmax tensor.
        selected = logits[self.mask].float()
        logp = -F.cross_entropy(selected, self.targets[self.mask], reduction="none")
        return logp.new_zeros(self.mask.shape).masked_scatter(self.mask, logp)

    def sft_loss(self, model: nn.Module) -> Tensor:
        """Average over supervised tokens, including the end of each response."""
        return -self.score(model).sum() / self.mask.sum()
