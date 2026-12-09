import torch
import torch.nn as nn
from facenet_pytorch import InceptionResnetV1


class FaceNetBiLSTM(nn.Module):
    def __init__(
        self,
        num_classes=4,
        hidden_size=256,
        num_layers=1,
        dropout=0.4,
        freeze_facenet=True,
    ):
        super().__init__()

        self.facenet = InceptionResnetV1(
            pretrained="vggface2",
            classify=False
        )

        self.feature_dim = 512

        if freeze_facenet:
            for p in self.facenet.parameters():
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

        embeddings = self.facenet(x)          # B*T,512
        embeddings = embeddings.view(b, t, self.feature_dim)  # B,T,512

        lstm_out, _ = self.bilstm(embeddings)  # B,T,512

        video_feat = lstm_out[:, -1, :]        # B,512

        logits = self.classifier(video_feat)   # B,4
        return logits
