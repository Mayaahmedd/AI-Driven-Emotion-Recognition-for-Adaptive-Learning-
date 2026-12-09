
import torch
import torch.nn as nn
import torchvision.models as models


class ResNet50BiLSTM(nn.Module):
    def __init__(self, num_classes=4, pretrained=True, hidden_size=256, num_layers=1):
        super().__init__()

        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        backbone = models.resnet50(weights=weights)

        self.feature_extractor = nn.Sequential(*list(backbone.children())[:-1])
        self.feature_dim = 2048

        self.lstm = nn.LSTM(
            input_size=self.feature_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True
        )

        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x):
        batch_size, time_steps, C, H, W = x.shape

        x = x.view(batch_size * time_steps, C, H, W)
        features = self.feature_extractor(x)
        features = features.view(batch_size, time_steps, self.feature_dim)

        lstm_out, _ = self.lstm(features)
        last_output = lstm_out[:, -1, :]

        out = self.dropout(last_output)
        out = self.classifier(out)
        return out
