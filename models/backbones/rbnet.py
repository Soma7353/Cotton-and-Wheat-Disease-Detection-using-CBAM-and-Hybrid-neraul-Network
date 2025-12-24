import torch
import torch.nn as nn
import torch.nn.functional as F

from models.backbones.cbam import CBAM
from models.hybrid.cnn_transformer import CNNTransformer


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, use_cbam=False):
        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels, out_channels, 3, stride, 1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)

        self.conv2 = nn.Conv2d(
            out_channels, out_channels, 3, 1, 1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.cbam = CBAM(out_channels) if use_cbam else nn.Identity()

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.cbam(out)
        out += self.shortcut(x)
        return F.relu(out)


class RBNet(nn.Module):
    def __init__(
        self,
        num_classes,
        use_cbam=False,
        use_hybrid=False
    ):
        super().__init__()

        self.in_channels = 64
        self.use_hybrid = use_hybrid

        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2, padding=1)
        )

        self.layer1 = self._make_layer(64, stride=1, use_cbam=use_cbam)
        self.layer2 = self._make_layer(128, stride=2, use_cbam=use_cbam)
        self.layer3 = self._make_layer(256, stride=2, use_cbam=use_cbam)
        self.layer4 = self._make_layer(512, stride=2, use_cbam=use_cbam)

        # 🔥 HYBRID TRANSFORMER (GLOBAL CONTEXT)
        if self.use_hybrid:
            self.hybrid = CNNTransformer(
                in_channels=512,
                embed_dim=256,
                depth=1,
                num_heads=4
            )
        else:
            self.hybrid = nn.Identity()

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(512, num_classes)

    def _make_layer(self, out_channels, stride, use_cbam):
        block = ResidualBlock(
            self.in_channels,
            out_channels,
            stride=stride,
            use_cbam=use_cbam
        )
        self.in_channels = out_channels
        return block

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.hybrid(x)   # <-- hybrid here

        x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)
