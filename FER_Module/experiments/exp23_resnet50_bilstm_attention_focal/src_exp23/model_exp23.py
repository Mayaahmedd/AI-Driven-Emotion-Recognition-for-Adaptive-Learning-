import torch
import torch.nn as nn
import torchvision.models as models


class TemporalAttention(nn.Module):
    def __init__(self, input_dim):
        super().__init__()

        self.attention = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 1)
        )

    def forward(self, lstm_outputs):
        # lstm_outputs shape: B,T,H
        scores = self.attention(lstm_outputs)      # B,T,1
        weights = torch.softmax(scores, dim=1)     # B,T,1

        context = torch.sum(weights * lstm_outputs, dim=1)  # B,H

        return context, weights


class ResNet50BiLSTMAttention(nn.Module):
    def __init__(
        self,
        num_classes=4,
        pretrained=True,
        hidden_size=256,
        num_layers=1,
        dropout=0.4,
        freeze_backbone=False,
    ):
        super().__init__()

        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        backbone = models.resnet50(weights=weights)

        self.feature_extractor = nn.Sequential(*list(backbone.children())[:-1])
        self.feature_dim = 2048

        if freeze_backbone:
            for p in self.feature_extractor.parameters():
                p.requires_grad = False

        self.bilstm = nn.LSTM(
            input_size=self.feature_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.0 if num_layers == 1 else dropout,
        )

        self.attention = TemporalAttention(hidden_size * 2)

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        # x shape: B,T,C,H,W
        b, t, c, h, w = x.shape

        # ResNet expects images, not videos
        x = x.view(b * t, c, h, w)

        feat = self.feature_extractor(x)  # B*T,2048,1,1
        feat = feat.flatten(1)            # B*T,2048

        feat = feat.view(b, t, self.feature_dim)  # B,T,2048

        lstm_out, _ = self.bilstm(feat)  # B,T,512

        video_feat, attn_weights = self.attention(lstm_out)  # B,512 and B,T,1

        logits = self.classifier(video_feat)  # B,4

        return logits
