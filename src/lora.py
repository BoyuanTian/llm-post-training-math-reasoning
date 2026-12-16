"""Low-rank adaptation for dense projections in PyTorch models."""

import math
from collections.abc import Iterable
from copy import deepcopy

import torch
from torch import Tensor, nn


class LoRALinear(nn.Module):
    """Add a trainable low-rank update to a frozen linear transformation."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        if not isinstance(rank, int) or rank < 1:
            raise ValueError("LoRA rank must be a positive integer")
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("LoRA alpha must be finite and positive")
        self.scale = alpha / rank
        options = {"device": base.weight.device, "dtype": base.weight.dtype}
        self.down = nn.Linear(base.in_features, rank, bias=False, **options)
        self.up = nn.Linear(rank, base.out_features, bias=False, **options)
        nn.init.zeros_(self.up.weight)  # Start with the exact base function.
        self.base = base.requires_grad_(False)
        self.train(base.training)

    def forward(self, x: Tensor) -> Tensor:
        return self.base(x) + self.scale * self.up(self.down(x))

    @torch.no_grad()
    def merged(self) -> nn.Linear:
        """Fold the update into a copy to avoid changing any tied base weights."""
        linear = deepcopy(self.base)
        linear.weight.add_(self.up.weight @ self.down.weight, alpha=self.scale)
        return linear


def inject_lora(
    model: nn.Module, targets: str | Iterable[str], *, rank: int, alpha: float
) -> nn.Module:
    """Freeze the model and wrap linear layers matching exact leaf names.

    This mutates and returns the model. Build the optimizer after injection.
    For example, targets=["q_proj", "v_proj"] adapts those names in each block.
    """
    names = {targets} if isinstance(targets, str) else set(targets)
    if any(isinstance(m, LoRALinear) for m in model.modules()):
        raise ValueError("This model already contains LoRA adapters")
    matches = [
        (path, layer)
        for path, layer in model.named_modules(remove_duplicate=False)
        if path and path.split(".")[-1] in names and isinstance(layer, nn.Linear)
    ]
    if not matches:
        raise ValueError("No linear layers matched the requested target names")

    # Construct adapters before freezing so an invalid configuration leaves
    # the input model trainable. Install only after freezing its original layers.
    adapters = [(path, LoRALinear(layer, rank, alpha)) for path, layer in matches]
    model.requires_grad_(False)
    for path, adapter in adapters:
        parent, _, leaf = path.rpartition(".")
        setattr(model.get_submodule(parent), leaf, adapter)
    return model


def merge_lora(model: nn.Module) -> nn.Module:
    """Replace all adapter children in place with frozen linear layers for export."""
    if isinstance(model, LoRALinear):
        return model.merged()
    # Keep only names so old projections can be released one at a time.
    paths = [name for name, layer in model.named_modules() if isinstance(layer, LoRALinear)]
    for path in paths:
        parent, _, leaf = path.rpartition(".")
        setattr(model.get_submodule(parent), leaf, model.get_submodule(path).merged())
    return model
