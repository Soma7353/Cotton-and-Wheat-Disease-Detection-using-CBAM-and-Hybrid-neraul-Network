import torch
import torch.nn as nn


class PatchEmbedding(nn.Module):
    """
    Converts CNN feature maps into patch tokens
    """
    def __init__(self, in_channels, embed_dim, patch_size=1):
        super().__init__()
        self.proj = nn.Conv2d(
            in_channels,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size
        )

    def forward(self, x):
        x = self.proj(x)                  # [B, E, H, W]
        x = x.flatten(2)                  # [B, E, N]
        x = x.transpose(1, 2)             # [B, N, E]
        return x


class TransformerEncoderBlock(nn.Module):
    def __init__(self, embed_dim, num_heads=4, mlp_ratio=4.0, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.norm2 = nn.LayerNorm(embed_dim)

        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, int(embed_dim * mlp_ratio)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(embed_dim * mlp_ratio), embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        x = x + self.attn(self.norm1(x), self.norm1(x), self.norm1(x))[0]
        x = x + self.mlp(self.norm2(x))
        return x


class CNNTransformer(nn.Module):
    """
    Hybrid block for CNN feature refinement
    """
    def __init__(
        self,
        in_channels,
        embed_dim=256,
        depth=1,
        num_heads=4
    ):
        super().__init__()

        self.patch_embed = PatchEmbedding(
            in_channels=in_channels,
            embed_dim=embed_dim,
            patch_size=1
        )

        self.transformer = nn.Sequential(*[
            TransformerEncoderBlock(
                embed_dim=embed_dim,
                num_heads=num_heads
            )
            for _ in range(depth)
        ])

        self.project_back = nn.Conv2d(
            embed_dim, in_channels, kernel_size=1
        )

    def forward(self, x):
        B, C, H, W = x.shape

        tokens = self.patch_embed(x)       # [B, N, E]
        tokens = self.transformer(tokens)  # [B, N, E]

        tokens = tokens.transpose(1, 2)    # [B, E, N]
        tokens = tokens.reshape(B, -1, H, W)

        return self.project_back(tokens)
