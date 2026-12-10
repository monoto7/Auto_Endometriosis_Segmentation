import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels, out_channels,
                kernel_size=3, padding=1, bias=False
            ),
            nn.GroupNorm(32, out_channels),
            nn.GELU(),

            nn.Conv2d(
                out_channels, out_channels,
                kernel_size=3, padding=1, bias=False
            ),
            nn.GroupNorm(32, out_channels),
            nn.GELU(),
        )

    def forward(self, x):
        return self.block(x)


class DinoV2Segmenter(nn.Module):
    def __init__(
        self,
        backbone,
        embed_dim,
        num_classes,
        patch_size=14,
        freeze_backbone=True,
    ):
        super().__init__()

        self.backbone = backbone
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

        self.projections = nn.ModuleList([
            nn.Conv2d(embed_dim, 256, kernel_size=1)
            for _ in range(3)
        ])

        self.fusion = ConvBlock(256 * 3, 256)

        self.decoder1 = ConvBlock(256, 128)
        self.decoder2 = ConvBlock(128, 64)
        self.decoder3 = ConvBlock(64, 32)

        self.classifier = nn.Conv2d(
            32, num_classes, kernel_size=1
        )

    def forward(self, x):
        h, w = x.shape[-2:]

        with torch.no_grad():
            outputs = self.backbone(
                pixel_values=x,
                output_hidden_states=True,
                return_dict=True,
            )

            features = [
                outputs.hidden_states[i][:, 1:, :]
                for i in [6, 9, 12]
            ]

        B = x.shape[0]
        gh = h // self.patch_size
        gw = w // self.patch_size

        features = [
            proj(
                feat.transpose(1, 2).reshape(
                    B, self.embed_dim, gh, gw
                )
            )
            for proj, feat in zip(self.projections, features)
        ]

        x = self.fusion(torch.cat(features, dim=1))

        x = F.interpolate(x, scale_factor=2, mode="bilinear",
                        align_corners=False)
        x = self.decoder1(x)

        x = F.interpolate(x, scale_factor=2, mode="bilinear",
                        align_corners=False)
        x = self.decoder2(x)

        x = F.interpolate(x, scale_factor=2, mode="bilinear",
                        align_corners=False)
        x = self.decoder3(x)

        x = self.classifier(x)

        return F.interpolate(
            x, size=(h, w),
            mode="bilinear", align_corners=False
        )