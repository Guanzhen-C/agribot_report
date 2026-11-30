"""A spatial RGB encoder for the continuous Lite6 actor."""

import torch
from torch import nn
from torch.nn import functional as F


GRID = 32
CELL = 256 / GRID
SCHEMA = "lite6-orchard-rgb-spatial-heatmap-v1"


class RGBGrounding(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 12, 5, stride=2, padding=2), nn.GroupNorm(3, 12), nn.SiLU(),
            nn.MaxPool2d(2), nn.Conv2d(12, 24, 3, stride=2, padding=1), nn.GroupNorm(4, 24), nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=2, dilation=2), nn.GroupNorm(4, 24), nn.SiLU(),
        )
        self.score = nn.Sequential(nn.Conv2d(27, 24, 3, padding=3, dilation=3), nn.SiLU(), nn.Conv2d(24, 1, 1))
        voxels = (torch.arange(GRID, dtype=torch.float32) + .5)*CELL
        y, x = torch.meshgrid(voxels, voxels, indexing="ij")
        self.register_buffer("grid", torch.stack((x, y)), persistent=False)
        self.register_buffer("canvas", (y >= 32) & (y < 224), persistent=False)

    def map(self, image, camera):
        if image.ndim != 4 or image.shape[1:] != (3, 256, 256) or camera.shape != (len(image),):
            raise ValueError("Expect a batch of letterboxed RGB frames and their mounted camera indices")
        x = self.features(image)
        grid = ((self.grid-128.)/128.).to(x).expand(len(x), -1, -1, -1)
        eye = (2.*camera-1.).to(x)[:, None, None, None].expand(-1, 1, GRID, GRID)
        logits = self.score(torch.cat((x, grid, eye), dim=1)).squeeze(1).float()
        return logits.masked_fill(~self.canvas[None], -1.e4)

    def loss(self, image, camera, pixels):
        distance = (self.grid[None] - pixels[:, :, None, None]).square().sum(dim=1)
        target = (-distance/(2.*CELL**2)).masked_fill(~self.canvas[None], -1.e4).flatten(1).softmax(dim=1)
        log_prob = self.map(image, camera).flatten(1).log_softmax(dim=1)
        return -(target*log_prob).sum(dim=1).mean()

    def readout(self, logits):
        probability = logits.flatten(1).softmax(dim=1).reshape_as(logits)
        grid = (self.grid - 128.) / 128.
        centre = (probability[:, None] * grid).sum(dim=(-1, -2))
        variance = (probability[:, None] * (grid - centre[:, :, None, None]).square()).sum(dim=(-1, -2))
        peaks = probability.flatten(1).amax(dim=1, keepdim=True)
        return torch.cat((centre, variance, peaks), dim=1)


def rgb_colour_logits(image, canvas):
    r, g, b = ((image+1.)*127.5).unbind(dim=1)
    red = (r >= 9.) & (r >= 1.7*g+3.) & (r >= 1.3*b+3.)
    weights = F.avg_pool2d(red[:, None].float(), kernel_size=11, stride=8, padding=5).squeeze(1)
    return weights.masked_fill(~canvas[None], -1.e4)
