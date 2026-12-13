"""A small U-Net."""
import torch
from torch import nn


def block(n_in, n_out):
    """Two 3x3 convolutions: the basic unit at every level."""
    return nn.Sequential(
        nn.Conv2d(n_in, n_out, 3, padding=1, bias=False), nn.BatchNorm2d(n_out), nn.ReLU(),
        nn.Conv2d(n_out, n_out, 3, padding=1, bias=False), nn.BatchNorm2d(n_out), nn.ReLU())


class UNet(nn.Module):
    def __init__(self, width=16):
        super().__init__()
        c = [width, width * 2, width * 4, width * 8, width * 16]
        self.down = nn.ModuleList(block(i, o) for i, o in zip([3] + c[:-1], c))
        self.up = nn.ModuleList(nn.ConvTranspose2d(c[k + 1], c[k], 2, stride=2) for k in range(4))
        self.merge = nn.ModuleList(block(c[k] * 2, c[k]) for k in range(4))
        self.out = nn.Conv2d(width, 1, 1)

    def forward(self, x):
        skips = []
        for k, layer in enumerate(self.down):
            if k:
                x = nn.functional.max_pool2d(x, 2)  # shrink: more context, less detail
            x = layer(x)
            skips.append(x)
        for k in (3, 2, 1, 0):
            x = self.merge[k](torch.cat([skips[k], self.up[k](x)], 1))  # skip connection
        return self.out(x)  # one logit per pixel


if __name__ == "__main__":
    net = UNet()
    assert net(torch.zeros(1, 3, 256, 256)).shape == (1, 1, 256, 256)
    print("ok,", sum(p.numel() for p in net.parameters()), "parameters")
