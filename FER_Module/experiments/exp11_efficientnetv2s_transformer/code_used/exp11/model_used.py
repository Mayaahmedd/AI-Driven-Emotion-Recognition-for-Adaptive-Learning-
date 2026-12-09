import torch
import torch.nn as nn
import torchvision.models as models


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=500):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-torch.log(torch.tensor(10000.0)) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        self.register_buffer("pe", pe.unsqueeze(0))  # [1, max_len, d_model]

    def forward(self, x):
        # x: [B, T, D]
        return x + self.pe[:, :x.size(1), :]


class EfficientNetV2Transformer(nn.Module):
    def __init__(
        self,
        num_classes=4,
        pretrained=True,
        d_model=256,
        nhead=8,
        num_layers=2,
        dim_feedforward=512,
        dropout=0.3
    ):
        super().__init__()

        weights = models.EfficientNet_V2_S_Weights.DEFAULT if pretrained else None
        backbone = models.efficientnet_v2_s(weights=weights)

        self.feature_extractor = backbone.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.feature_dim = 1280

        self.proj = nn.Linear(self.feature_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model=d_model, max_len=64)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, x):
        # x: [B, T, C, H, W]
        batch_size, time_steps, C, H, W = x.shape

        x = x.view(batch_size * time_steps, C, H, W)
        features = self.feature_extractor(x)
        features = self.pool(features).flatten(1)  # [B*T, 1280]
        features = features.view(batch_size, time_steps, self.feature_dim)

        x = self.proj(features)           # [B, T, d_model]
        x = self.pos_encoder(x)
        x = self.transformer(x)           # [B, T, d_model]

        x = x.mean(dim=1)                 # temporal pooling
        x = self.dropout(x)
        out = self.classifier(x)
        return out
