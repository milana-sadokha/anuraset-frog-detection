"""Mała sieć DS-CNN (depthwise-separable CNN) pod klasyfikację wieloetykietową log-mel.

Wejście: (B, 1, 64, 301) w [0, 1]. Wyjście: logity (B, n_classes) - bez sigmoidu.
"""
import torch
import torch.nn as nn


class DSBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int = 1):
        super().__init__()
        self.depthwise = nn.Conv2d(c_in, c_in, 3, stride=stride, padding=1, groups=c_in, bias=False)
        self.bn1 = nn.BatchNorm2d(c_in)
        self.pointwise = nn.Conv2d(c_in, c_out, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.act = nn.ReLU()

    def forward(self, x):
        x = self.act(self.bn1(self.depthwise(x)))
        return self.act(self.bn2(self.pointwise(x)))


class DSCNN(nn.Module):
    """Stem + 4 bloki DS. Wczesne warstwy mają mało kanałów i szybki downsampling,
    bo na MCU (Nano: 256 KB RAM) ogranicza nas pamięć aktywacji, nie liczba parametrów."""

    def __init__(self, n_classes: int = 8, width: int = 24, stem_channels: int = 16):
        super().__init__()
        w = width
        self.stem = nn.Sequential(
            nn.Conv2d(1, stem_channels, 3, stride=2, padding=1, bias=False),  # 64x301 -> 32x151
            nn.BatchNorm2d(stem_channels),
            nn.ReLU(),
        )
        self.blocks = nn.Sequential(
            DSBlock(stem_channels, 2 * w, stride=2),  # -> 16x76
            DSBlock(2 * w, 2 * w),
            DSBlock(2 * w, 4 * w, stride=2),          # -> 8x38
            DSBlock(4 * w, 4 * w),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(4 * w, n_classes)

    def forward(self, x):
        x = self.blocks(self.stem(x))
        x = self.pool(x).flatten(1)
        return self.classifier(x)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


@torch.no_grad()
def estimate_peak_activation_bytes(model: nn.Module, input_shape=(1, 1, 64, 301)) -> int:
    """Szacunek szczytowej pamięci aktywacji po kwantyzacji int8 (1 B/wartość):
    max po warstwach z (wejście + wyjście). Odczyt orientacyjny (realne zużycie podaje plan pamięci ExecuTorch)"""
    records, hooks = [], []

    def hook(_, inp, out):
        records.append(inp[0].numel() + out.numel())

    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear, nn.AdaptiveAvgPool2d)):
            hooks.append(m.register_forward_hook(hook))
    was_training = model.training
    model.eval()
    model(torch.zeros(input_shape))
    model.train(was_training)
    for h in hooks:
        h.remove()
    return max(records)