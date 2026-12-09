import torch
import torch.nn as nn
import torchvision.models as models


class EfficientNetV2BiLSTM(nn.Module):
    def __init__(self, num_classes=4, pretrained=True, hidden_size=256, num_layers=1, dropout=0.3):
        super().__init__()

        weights = models.EfficientNet_V2_S_Weights.DEFAULT if pretrained else None
        backbone = models.efficientnet_v2_s(weights=weights)

        self.feature_extractor = backbone.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.feature_dim = 1280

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
        features = self.pool(features).flatten(1)  # [B*T, 1280]
        features = features.view(batch_size, time_steps, self.feature_dim)

        lstm_out, _ = self.lstm(features)
        last_output = lstm_out[:, -1, :]

        out = self.dropout(last_output)
        out = self.classifier(out)
        return out
