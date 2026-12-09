import torch
import torch.nn as nn
import torchvision.models as models


class ShuffleNetV2BiLSTM(nn.Module):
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

        weights = models.ShuffleNet_V2_X1_0_Weights.DEFAULT if pretrained else None
        backbone = models.shufflenet_v2_x1_0(weights=weights)

        # Remove final classifier
        backbone.fc = nn.Identity()

        self.feature_extractor = backbone
        self.feature_dim = 1024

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

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        # x: B,T,C,H,W
        b, t, c, h, w = x.shape

        x = x.view(b * t, c, h, w)

        feat = self.feature_extractor(x)  # B*T,1024
        feat = feat.view(b, t, self.feature_dim)  # B,T,1024

        lstm_out, _ = self.bilstm(feat)  # B,T,512

        video_feat = lstm_out[:, -1, :]  # B,512

        logits = self.classifier(video_feat)  # B,4
        return logits
