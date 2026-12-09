import torch
import torch.nn as nn
import torchvision.models as models


class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()

        hidden = max(channels // reduction, 8)

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
        )

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.mlp(self.avg_pool(x))
        max_out = self.mlp(self.max_pool(x))
        attn = self.sigmoid(avg_out + max_out)
        return x * attn


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()

        padding = kernel_size // 2

        self.conv = nn.Conv2d(
            2,
            1,
            kernel_size=kernel_size,
            padding=padding,
            bias=False,
        )

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)

        concat = torch.cat([avg_out, max_out], dim=1)
        attn = self.sigmoid(self.conv(concat))

        return x * attn


class CBAM(nn.Module):
    def __init__(self, channels, reduction=16, spatial_kernel=7):
        super().__init__()

        self.channel_attention = ChannelAttention(channels, reduction)
        self.spatial_attention = SpatialAttention(spatial_kernel)

    def forward(self, x):
        x = self.channel_attention(x)
        x = self.spatial_attention(x)
        return x


class ResNet50CBAM3DCNN_AGTO(nn.Module):
    def __init__(
        self,
        num_classes=4,
        pretrained=True,
        temporal_channels=256,
        dropout=0.4,
        freeze_backbone=False,
    ):
        super().__init__()

        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        backbone = models.resnet50(weights=weights)

        # keep ResNet until layer4, remove avgpool and fc
        self.feature_extractor = nn.Sequential(*list(backbone.children())[:-2])
        self.feature_channels = 2048

        if freeze_backbone:
            for p in self.feature_extractor.parameters():
                p.requires_grad = False

        self.cbam = CBAM(self.feature_channels)

        # Input after ResNet + CBAM:
        # B,T,2048,7,7
        # Convert to:
        # B,2048,T,7,7 for 3D CNN
        self.temporal_3d = nn.Sequential(
            nn.Conv3d(
                in_channels=self.feature_channels,
                out_channels=temporal_channels,
                kernel_size=(3, 3, 3),
                padding=(1, 1, 1),
                bias=False,
            ),
            nn.BatchNorm3d(temporal_channels),
            nn.ReLU(inplace=True),

            nn.Conv3d(
                in_channels=temporal_channels,
                out_channels=temporal_channels,
                kernel_size=(3, 3, 3),
                padding=(1, 1, 1),
                bias=False,
            ),
            nn.BatchNorm3d(temporal_channels),
            nn.ReLU(inplace=True),

            nn.AdaptiveAvgPool3d((1, 1, 1)),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(temporal_channels, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        # x: B,T,C,H,W
        b, t, c, h, w = x.shape

        x = x.view(b * t, c, h, w)

        feat = self.feature_extractor(x)      # B*T,2048,7,7
        feat = self.cbam(feat)                # B*T,2048,7,7

        _, ch, fh, fw = feat.shape

        feat = feat.view(b, t, ch, fh, fw)    # B,T,2048,7,7
        feat = feat.permute(0, 2, 1, 3, 4)    # B,2048,T,7,7

        temporal_feat = self.temporal_3d(feat)
        logits = self.classifier(temporal_feat)

        return logits
