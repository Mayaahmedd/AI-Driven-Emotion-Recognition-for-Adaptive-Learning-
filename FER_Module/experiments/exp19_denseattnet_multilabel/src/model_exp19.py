import torch
import torch.nn as nn
import torch.nn.functional as F


class SelfAttention3D(nn.Module):
    def __init__(self, channels):
        super().__init__()
        reduced = max(channels // 8, 8)

        self.query = nn.Conv3d(channels, reduced, kernel_size=1)
        self.key = nn.Conv3d(channels, reduced, kernel_size=1)
        self.value = nn.Conv3d(channels, channels, kernel_size=1)

        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        b, c, t, h, w = x.shape

        q = self.query(x).view(b, -1, t * h * w).permute(0, 2, 1)
        k = self.key(x).view(b, -1, t * h * w)
        v = self.value(x).view(b, c, t * h * w)

        attn = torch.bmm(q, k)
        attn = F.softmax(attn, dim=-1)

        out = torch.bmm(v, attn.permute(0, 2, 1))
        out = out.view(b, c, t, h, w)

        return self.gamma * out + x


class DenseBlock3D(nn.Module):
    def __init__(self, in_channels, growth_rate=16, num_layers=4):
        super().__init__()
        self.layers = nn.ModuleList()

        channels = in_channels
        for _ in range(num_layers):
            self.layers.append(
                nn.Sequential(
                    nn.BatchNorm3d(channels),
                    nn.ReLU(inplace=True),
                    nn.Conv3d(channels, growth_rate, kernel_size=3, padding=1, bias=False),
                )
            )
            channels += growth_rate

        self.out_channels = channels

    def forward(self, x):
        features = [x]
        for layer in self.layers:
            new_feat = layer(torch.cat(features, dim=1))
            features.append(new_feat)
        return torch.cat(features, dim=1)


class Transition3D(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.BatchNorm3d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.AvgPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2)),
        )

    def forward(self, x):
        return self.net(x)


class DenseAttNetLite(nn.Module):
    def __init__(self, num_labels=4):
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv3d(3, 32, kernel_size=(3, 7, 7), stride=(1, 2, 2), padding=(1, 3, 3), bias=False),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1)),
        )

        self.db1 = DenseBlock3D(32, growth_rate=16, num_layers=4)
        self.tr1 = Transition3D(self.db1.out_channels, 64)

        self.db2 = DenseBlock3D(64, growth_rate=16, num_layers=4)
        self.tr2 = Transition3D(self.db2.out_channels, 96)

        self.db3 = DenseBlock3D(96, growth_rate=16, num_layers=4)
        self.tr3 = Transition3D(self.db3.out_channels, 128)

        self.db4 = DenseBlock3D(128, growth_rate=16, num_layers=4)

        self.attn = SelfAttention3D(self.db4.out_channels)

        self.pool = nn.AdaptiveAvgPool3d((1, 1, 1))

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.db4.out_channels, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(64, num_labels),
        )

    def forward(self, x):
        # x shape: B,C,T,H,W
        x = self.stem(x)
        x = self.tr1(self.db1(x))
        x = self.tr2(self.db2(x))
        x = self.tr3(self.db3(x))
        x = self.db4(x)
        x = self.attn(x)
        x = self.pool(x)
        logits = self.classifier(x)
        return logits
