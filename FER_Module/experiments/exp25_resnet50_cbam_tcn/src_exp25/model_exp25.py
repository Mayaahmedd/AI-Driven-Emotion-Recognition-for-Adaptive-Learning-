import torch
import torch.nn as nn
import torchvision.models as models


class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()

        hidden = max(channels // reduction, 8)

        self.mlp = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels),
        )

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x: B,C,H,W
        b, c, h, w = x.shape

        avg_pool = torch.mean(x, dim=(2, 3))
        max_pool = torch.amax(x, dim=(2, 3))

        avg_out = self.mlp(avg_pool)
        max_out = self.mlp(max_pool)

        attention = self.sigmoid(avg_out + max_out).view(b, c, 1, 1)

        return x * attention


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
        # x: B,C,H,W
        avg_map = torch.mean(x, dim=1, keepdim=True)
        max_map, _ = torch.max(x, dim=1, keepdim=True)

        pooled = torch.cat([avg_map, max_map], dim=1)
        attention = self.sigmoid(self.conv(pooled))

        return x * attention


class CBAM(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()

        self.channel_attention = ChannelAttention(channels, reduction)
        self.spatial_attention = SpatialAttention(kernel_size=7)

    def forward(self, x):
        x = self.channel_attention(x)
        x = self.spatial_attention(x)
        return x


class TemporalResidualBlock(nn.Module):
    def __init__(self, channels, kernel_size=3, dilation=1, dropout=0.3):
        super().__init__()

        padding = (kernel_size - 1) * dilation // 2

        self.net = nn.Sequential(
            nn.Conv1d(
                channels,
                channels,
                kernel_size=kernel_size,
                padding=padding,
                dilation=dilation,
            ),
            nn.BatchNorm1d(channels),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),

            nn.Conv1d(
                channels,
                channels,
                kernel_size=kernel_size,
                padding=padding,
                dilation=dilation,
            ),
            nn.BatchNorm1d(channels),
        )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        # x: B,C,T
        out = self.net(x)
        out = out + x
        out = self.relu(out)
        return out


class TCN(nn.Module):
    def __init__(self, channels=512, dropout=0.3):
        super().__init__()

        self.blocks = nn.Sequential(
            TemporalResidualBlock(channels, dilation=1, dropout=dropout),
            TemporalResidualBlock(channels, dilation=2, dropout=dropout),
            TemporalResidualBlock(channels, dilation=4, dropout=dropout),
        )

    def forward(self, x):
        # x: B,T,C
        x = x.transpose(1, 2)  # B,C,T
        x = self.blocks(x)
        x = x.transpose(1, 2)  # B,T,C
        return x


class ResNet50CBAMTCN(nn.Module):
    def __init__(
        self,
        num_classes=4,
        pretrained=True,
        feature_dim=512,
        dropout=0.4,
        freeze_backbone=False,
    ):
        super().__init__()

        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        resnet = models.resnet50(weights=weights)

        # Keep ResNet until layer4, before avgpool/fc
        self.backbone = nn.Sequential(*list(resnet.children())[:-2])  # B,2048,7,7

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

        self.cbam = CBAM(channels=2048)

        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        self.project = nn.Sequential(
            nn.Linear(2048, feature_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

        self.tcn = TCN(channels=feature_dim, dropout=0.3)

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feature_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        # x: B,T,C,H,W
        b, t, c, h, w = x.shape

        x = x.view(b * t, c, h, w)

        fmap = self.backbone(x)       # B*T,2048,7,7
        fmap = self.cbam(fmap)        # B*T,2048,7,7

        feat = self.pool(fmap)        # B*T,2048,1,1
        feat = feat.flatten(1)        # B*T,2048

        feat = self.project(feat)     # B*T,512
        feat = feat.view(b, t, -1)    # B,T,512

        temporal_out = self.tcn(feat) # B,T,512

        video_feat = temporal_out.mean(dim=1)  # B,512

        logits = self.classifier(video_feat)   # B,4

        return logits
