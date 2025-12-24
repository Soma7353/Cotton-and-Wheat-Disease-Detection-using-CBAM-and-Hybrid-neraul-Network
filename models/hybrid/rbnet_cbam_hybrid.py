import torch
import torch.nn as nn
import torch.nn.functional as F

from models.backbones.rbnet import RBNet
from models.attention.cbam import CBAM
from models.hybrid.cnn_transformer import CNNTransformer


class RBNetCBAMHybrid(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        # RBNet backbone as feature extractor
        self.backbone = RBNet(num_classes=None)

        # CBAM attention
        self.cbam = CBAM(in_channels=512)

        # CNN-Transformer hybrid
        # 🔑 FIX: pass BOTH in_channels and embed_dim
        self.transformer = CNNTransformer(
            in_channels=512,
            embed_dim=512
        )

        # Final classifier
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x):
        # CNN features
        x = self.backbone.extract_features(x)   # [B, 512, H, W]

        # Attention
        x = self.cbam(x)

        # Transformer refinement
        x = self.transformer(x)

        # Global pooling
        x = F.adaptive_avg_pool2d(x, 1)
        x = x.view(x.size(0), -1)

        return self.classifier(x)
