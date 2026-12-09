import torch
import torch.nn as nn
import torchvision.models as models


class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.shape
        y = self.pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y


class ShuffleNetV2SEBiLSTM(nn.Module):
    """
    ShuffleNetV2 x1.0 + SE + 2-layer BiLSTM for multilabel FER
    Input:  [B, T, 3, H, W]
    Output: [B, 4] logits
    """
    def __init__(
        self,
        num_classes=4,
        pretrained=True,
        hidden_size=256,
        num_layers=2,
        dropout=0.3,
    ):
        super().__init__()

        weights = models.ShuffleNet_V2_X1_0_Weights.DEFAULT if pretrained else None
        backbone = models.shufflenet_v2_x1_0(weights=weights)

        self.feature_extractor = nn.Sequential(*list(backbone.children())[:-1])
        self.global_pool = nn.AdaptiveAvgPool2d(1)

        self.feature_dim = 1024
        self.se = SEBlock(self.feature_dim, reduction=16)

        self.lstm = nn.LSTM(
            input_size=self.feature_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x):
        b, t, c, h, w = x.shape

        x = x.view(b * t, c, h, w)

        feats = self.feature_extractor(x)   # [B*T, 1024, 7, 7]
        feats = self.se(feats)              # [B*T, 1024, 7, 7]
        feats = self.global_pool(feats)     # [B*T, 1024, 1, 1]
        feats = feats.flatten(1)            # [B*T, 1024]

        feats = feats.view(b, t, -1)        # [B, T, 1024]

        lstm_out, _ = self.lstm(feats)      # [B, T, 2H]
        last_out = lstm_out[:, -1, :]       # [B, 2H]
        last_out = self.dropout(last_out)

        logits = self.classifier(last_out)  # [B, 4]
        return logits
