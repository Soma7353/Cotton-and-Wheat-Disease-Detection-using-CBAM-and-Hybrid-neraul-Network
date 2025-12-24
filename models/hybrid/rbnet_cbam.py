import torch
import torch.nn as nn
import torch.nn.functional as F

from models.backbones.rbnet import RBNet
from models.attention.cbam import CBAM


class RBNetCBAM(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        # ✅ Use RBNet as classifier (NOT backbone)
        self.rbnet = RBNet(num_classes=num_classes)

        # CBAM after final conv block
        self.cbam = CBAM(in_channels=512)

    def forward(self, x):
        # Extract features up to last conv block
        x = self.rbnet.stem(x)
        x = self.rbnet.layer1(x)
        x = self.rbnet.layer2(x)
        x = self.rbnet.layer3(x)
        x = self.rbnet.layer4(x)

        # Attention
        x = self.cbam(x)

        # Pool + classify
        x = F.adaptive_avg_pool2d(x, 1)
        x = x.view(x.size(0), -1)
        x = self.rbnet.fc(x)

        return x
