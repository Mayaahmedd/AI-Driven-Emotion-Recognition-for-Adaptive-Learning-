import torch
import torch.nn as nn
import torchvision.models as models


class ShuffleNetV2BiLSTMMultiheadAttention(nn.Module):
    def __init__(
        self,
        num_classes=4,
        pretrained=True,
        hidden_size=256,
        num_layers=1,
        num_heads=8,
        dropout=0.4,
        freeze_backbone=False,
    ):
        super().__init__()

        weights = models.ShuffleNet_V2_X1_0_Weights.DEFAULT if pretrained else None
        backbone = models.shufflenet_v2_x1_0(weights=weights)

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

        self.temporal_dim = hidden_size * 2

        self.multihead_attention = nn.MultiheadAttention(
            embed_dim=self.temporal_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.norm = nn.LayerNorm(self.temporal_dim)

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(self.temporal_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        # x: B,T,C,H,W
        b, t, c, h, w = x.shape

        x = x.view(b * t, c, h, w)

        feat = self.feature_extractor(x)       # B*T,1024
        feat = feat.view(b, t, self.feature_dim)  # B,T,1024

        lstm_out, _ = self.bilstm(feat)        # B,T,512

        attn_out, _ = self.multihead_attention(
            lstm_out,
            lstm_out,
            lstm_out,
            need_weights=False,
        )                                      # B,T,512

        attn_out = self.norm(attn_out + lstm_out)

        video_feat = attn_out.mean(dim=1)      # B,512

        logits = self.classifier(video_feat)   # B,4
        return logits
