import torch
import torch.nn as nn
import torch.nn.functional as F


class DenseLayer3D(nn.Module):
    def __init__(self, in_channels, growth_rate):
        super().__init__()

        self.layer = nn.Sequential(
            nn.BatchNorm3d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(in_channels, growth_rate, kernel_size=3, padding=1, bias=False),
        )

    def forward(self, x):
        new_features = self.layer(x)
        return torch.cat([x, new_features], dim=1)


class DenseBlock3D(nn.Module):
    def __init__(self, in_channels, growth_rate=16, num_layers=4):
        super().__init__()

        layers = []
        channels = in_channels

        for _ in range(num_layers):
            layers.append(DenseLayer3D(channels, growth_rate))
            channels += growth_rate

        self.block = nn.Sequential(*layers)
        self.out_channels = channels

    def forward(self, x):
        return self.block(x)


class Transition3D(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.transition = nn.Sequential(
            nn.BatchNorm3d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.AvgPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2)),
        )

    def forward(self, x):
        return self.transition(x)


class SelfAttention3D(nn.Module):
    def __init__(self, channels):
        super().__init__()

        reduced = max(channels // 8, 8)

        self.query = nn.Conv3d(channels, reduced, kernel_size=1)
        self.key = nn.Conv3d(channels, reduced, kernel_size=1)
        self.value = nn.Conv3d(channels, channels, kernel_size=1)

        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        # x: B,C,T,H,W
        b, c, t, h, w = x.shape
        n = t * h * w

        q = self.query(x).view(b, -1, n).permute(0, 2, 1)  # B,N,C'
        k = self.key(x).view(b, -1, n)                     # B,C',N
        v = self.value(x).view(b, c, n)                    # B,C,N

        attn = torch.bmm(q, k)                             # B,N,N
        attn = F.softmax(attn, dim=-1)

        out = torch.bmm(v, attn.permute(0, 2, 1))          # B,C,N
        out = out.view(b, c, t, h, w)

        return self.gamma * out + x


class DenseAttNetLite3D(nn.Module):
    def __init__(self, num_classes=4, growth_rate=16, dropout=0.4):
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv3d(
                3,
                32,
                kernel_size=(3, 7, 7),
                stride=(1, 2, 2),
                padding=(1, 3, 3),
                bias=False,
            ),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(
                kernel_size=(1, 3, 3),
                stride=(1, 2, 2),
                padding=(0, 1, 1),
            ),
        )

        self.db1 = DenseBlock3D(32, growth_rate=growth_rate, num_layers=4)
        self.tr1 = Transition3D(self.db1.out_channels, 64)

        self.db2 = DenseBlock3D(64, growth_rate=growth_rate, num_layers=4)
        self.tr2 = Transition3D(self.db2.out_channels, 96)

        self.db3 = DenseBlock3D(96, growth_rate=growth_rate, num_layers=4)
        self.tr3 = Transition3D(self.db3.out_channels, 128)

        self.db4 = DenseBlock3D(128, growth_rate=growth_rate, num_layers=4)

        self.attention = SelfAttention3D(self.db4.out_channels)

        self.pool = nn.AdaptiveAvgPool3d((1, 1, 1))

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(self.db4.out_channels, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        # x: B,C,T,H,W
        x = self.stem(x)

        x = self.db1(x)
        x = self.tr1(x)

        x = self.db2(x)
        x = self.tr2(x)

        x = self.db3(x)
        x = self.tr3(x)

        x = self.db4(x)

        x = self.attention(x)

        x = self.pool(x)

        logits = self.classifier(x)

        return logits
