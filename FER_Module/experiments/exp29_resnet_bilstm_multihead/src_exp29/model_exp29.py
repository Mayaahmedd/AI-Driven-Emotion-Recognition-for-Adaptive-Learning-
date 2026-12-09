import torch
import torch.nn as nn
import torchvision.models as models

class ResNet50BiLSTMMultihead(nn.Module):
    def __init__(
        self,
        num_classes=4,
        hidden_size=256,
        num_heads=8,
        dropout=0.4,
        pretrained=True
    ):
        super().__init__()

        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        backbone = models.resnet50(weights=weights)

        self.feature_extractor = nn.Sequential(*list(backbone.children())[:-1])
        self.feature_dim = 2048

        self.bilstm = nn.LSTM(
            input_size=2048,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )

        self.temporal_dim = hidden_size * 2

        self.attn = nn.MultiheadAttention(
            embed_dim=self.temporal_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )

        self.norm = nn.LayerNorm(self.temporal_dim)

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(self.temporal_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        # x = B,T,C,H,W
        b,t,c,h,w = x.shape

        x = x.view(b*t, c, h, w)

        feat = self.feature_extractor(x)
        feat = feat.flatten(1)
        feat = feat.view(b,t,self.feature_dim)

        lstm_out, _ = self.bilstm(feat)

        attn_out, _ = self.attn(lstm_out, lstm_out, lstm_out)

        out = self.norm(attn_out + lstm_out)

        video_feat = out.mean(dim=1)

        logits = self.classifier(video_feat)

        return logits
