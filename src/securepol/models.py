"""Networks: ResNets for small images, a small CNN, a small language model, and a way to plug in your own."""

from __future__ import annotations

import importlib

import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import Layout


def build_model(name: str, args: dict | None, layout: Layout) -> nn.Module:
    """Build a built-in network for this data, or call "package.module:Class" with `args`.

    A network that returns an object with `logits`, as those of Hugging Face do, works as it is.
    """
    args = dict(args or {})
    if ":" in name:
        module, _, attribute = name.partition(":")
        model = getattr(importlib.import_module(module), attribute)(**args)
        model.register_forward_hook(lambda module, inputs, output: getattr(output, "logits", output))
        return model
    if name not in MODELS:
        raise ValueError(f"Unknown model '{name}'. Use {', '.join(MODELS)}, or 'package.module:Class'.")
    return MODELS[name](layout, **args)


def init_weights(model: nn.Module) -> None:
    """Draw the weights of every convolution and linear layer from the Kaiming normal distribution.

    The verifier tests the first checkpoint against this distribution, so it holds for your own network too.
    """
    for _, weight, _ in weight_layers(model):
        nn.init.kaiming_normal_(weight)


def weight_layers(model: nn.Module):
    """Name, weight and expected standard deviation of the layers that `init_weights` draws."""
    for name, module in model.named_modules():
        if isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d)):
            fan_in = module.weight[0].numel()
            yield f"{name}.weight", module.weight, (2 / fan_in) ** 0.5


class BasicBlock(nn.Module):
    """Two 3x3 convolutions with a shortcut that has no weights (option A of He et al., 2016)."""

    def __init__(self, inside: int, outside: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(inside, outside, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(outside)
        self.conv2 = nn.Conv2d(outside, outside, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(outside)
        self.stride, self.extra = stride, outside - inside

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.bn2(self.conv2(F.relu(self.bn1(self.conv1(x)))))
        if self.stride != 1 or self.extra:
            pad = self.extra // 2
            x = F.pad(x[:, :, :: self.stride, :: self.stride], (0, 0, 0, 0, pad, self.extra - pad))
        return F.relu(out + x)


class SmallResNet(nn.Module):
    """The narrow ResNet for CIFAR-sized images: three stages of 16, 32 and 64 channels."""

    def __init__(self, layout: Layout, blocks: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(layout.shape[0], 16, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.layer1 = self._stage(blocks, 16, 16, 1)
        self.layer2 = self._stage(blocks, 16, 32, 2)
        self.layer3 = self._stage(blocks, 32, 64, 2)
        self.linear = nn.Linear(64, layout.classes)

    @staticmethod
    def _stage(blocks: int, inside: int, outside: int, stride: int) -> nn.Sequential:
        first = BasicBlock(inside, outside, stride)
        return nn.Sequential(first, *(BasicBlock(outside, outside) for _ in range(blocks - 1)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.layer3(self.layer2(self.layer1(x)))
        return self.linear(x.mean((2, 3)))


class WideBlock(nn.Module):
    """Basic (two convolutions) or bottleneck (three) block with a learned shortcut."""

    def __init__(self, inside: int, width: int, stride: int, expansion: int) -> None:
        super().__init__()
        outside = width * expansion
        if expansion == 1:
            sizes = [(inside, width, 3, stride), (width, outside, 3, 1)]
        else:
            sizes = [(inside, width, 1, 1), (width, width, 3, stride), (width, outside, 1, 1)]
        layers: list[nn.Module] = []
        for a, b, kernel, step in sizes:
            layers += [nn.Conv2d(a, b, kernel, step, kernel // 2, bias=False), nn.BatchNorm2d(b), nn.ReLU()]
        self.body = nn.Sequential(*layers[:-1])
        self.shortcut = nn.Identity()
        if stride != 1 or inside != outside:
            self.shortcut = nn.Sequential(nn.Conv2d(inside, outside, 1, stride, bias=False), nn.BatchNorm2d(outside))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.body(x) + self.shortcut(x))


class WideResNet(nn.Module):
    """The four-stage ResNet with a 3x3 stem, as used for CIFAR-100."""

    def __init__(self, layout: Layout, blocks, expansion: int) -> None:
        super().__init__()
        first = nn.Conv2d(layout.shape[0], 64, 3, 1, 1, bias=False)
        self.stem = nn.Sequential(first, nn.BatchNorm2d(64), nn.ReLU())
        stages, inside = [], 64
        for stage, count in enumerate(blocks):
            width = 64 * 2**stage
            for block in range(count):
                stages.append(WideBlock(inside, width, 2 if stage and block == 0 else 1, expansion))
                inside = width * expansion
        self.stages = nn.Sequential(*stages)
        self.linear = nn.Linear(inside, layout.classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(self.stages(self.stem(x)).mean((2, 3)))


class SmallCNN(nn.Module):
    """Two convolutions and a linear layer. It trains in seconds on a laptop."""

    def __init__(self, layout: Layout, width: int = 16) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(layout.shape[0], width, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(width)
        self.conv2 = nn.Conv2d(width, 2 * width, 3, 2, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(2 * width)
        self.linear = nn.Linear(2 * width, layout.classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        return self.linear(x.mean((2, 3)))


class TransformerBlock(nn.Module):
    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.attention, self.mix = nn.Linear(width, 3 * width, bias=False), nn.Linear(width, width, bias=False)
        self.feed = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, width = x.shape
        parts = self.attention(self.norm1(x)).view(batch, length, 3, self.heads, width // self.heads)
        query, key, value = parts.permute(2, 0, 3, 1, 4)
        seen = F.scaled_dot_product_attention(query, key, value, is_causal=True)
        x = x + self.mix(seen.transpose(1, 2).reshape(batch, length, width))
        return x + self.feed(self.norm2(x))


class SmallTransformer(nn.Module):
    """A small language model: tokens in, a score for every possible next token out, at each position."""

    def __init__(self, layout: Layout, width: int = 64, heads: int = 4, blocks: int = 2) -> None:
        super().__init__()
        self.classes = layout.classes
        self.token = nn.Linear(layout.classes, width, bias=False)  # on one-hot tokens: exact to replay on any device
        self.position = nn.Parameter(0.1 * torch.randn(layout.shape[0], width))
        self.blocks = nn.Sequential(*(TransformerBlock(width, heads) for _ in range(blocks)))
        self.norm = nn.LayerNorm(width)
        self.linear = nn.Linear(width, layout.classes)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.token(F.one_hot(tokens, self.classes).float()) + self.position[: tokens.shape[1]]
        return self.linear(self.norm(self.blocks(x)))


def _small(depth: int):
    return lambda layout, **args: SmallResNet(layout, (depth - 2) // 6, **args)


def _wide(blocks, expansion: int):
    return lambda layout, **args: WideResNet(layout, blocks, expansion, **args)


MODELS = {
    "small_cnn": SmallCNN,
    "small_transformer": SmallTransformer,
    **{f"resnet{depth}": _small(depth) for depth in (20, 32, 44, 56, 110)},
    "resnet18": _wide((2, 2, 2, 2), 1),
    "resnet34": _wide((3, 4, 6, 3), 1),
    "resnet50": _wide((3, 4, 6, 3), 4),
}
