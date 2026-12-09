import torch
import torch.nn as nn
import torchvision.models as models


class SEBlock(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        reduced = max(channels // reduction, 4)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, reduced, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(reduced, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        # x: [B, T, C]
        b, t, c = x.shape
        y = x.mean(dim=1)          # [B, C]
        y = self.fc(y)             # [B, C]
        y = y.unsqueeze(1)         # [B, 1, C]
        return x * y


class ShuffleNetSEBiLSTM(nn.Module):
    def __init__(self, num_classes=4, pretrained=True, hidden_size=256, num_layers=1, dropout=0.3):
        super().__init__()

        weights = models.ShuffleNet_V2_X1_0_Weights.DEFAULT if pretrained else None
        backbone = models.shufflenet_v2_x1_0(weights=weights)

        self.feature_extractor = nn.Sequential(
            backbone.conv1,
            backbone.maxpool,
            backbone.stage2,
            backbone.stage3,
            backbone.stage4,
            backbone.conv5,
        )

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.feature_dim = 1024

        self.se = SEBlock(self.feature_dim, reduction=8)

        self.lstm = nn.LSTM(
            input_size=self.feature_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True
        )

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x):
        # x: [B, T, C, H, W]
        batch_size, time_steps, C, H, W = x.shape

        x = x.view(batch_size * time_steps, C, H, W)
        features = self.feature_extractor(x)
        features = self.pool(features).flatten(1)           # [B*T, 1024]
        features = features.view(batch_size, time_steps, self.feature_dim)

        features = self.se(features)                        # [B, T, 1024]

        lstm_out, _ = self.lstm(features)
        last_output = lstm_out[:, -1, :]                    # [B, 2H]

        out = self.dropout(last_output)
        out = self.classifier(out)
        return out
