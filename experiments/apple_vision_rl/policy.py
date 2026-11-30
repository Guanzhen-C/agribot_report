"""Small RGB encoder shared by the replay trainer and the live local runner."""

from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn


class WristEncoder(BaseFeaturesExtractor):
    def __init__(self, observation_space):
        super().__init__(observation_space, features_dim=48)
        self.network = nn.Sequential(
            nn.Conv2d(3, 12, kernel_size=5, stride=2), nn.ReLU(),
            nn.Conv2d(12, 16, kernel_size=3, stride=2), nn.ReLU(),
            nn.Conv2d(16, 16, kernel_size=3, stride=2), nn.ReLU(),
            nn.AdaptiveAvgPool2d((6, 8)), nn.Flatten(),
            nn.Linear(16 * 6 * 8, 48), nn.ReLU(),
        )

    def forward(self, observations):
        return self.network(observations)
