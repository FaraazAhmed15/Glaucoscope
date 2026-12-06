# src/models/cnn.py
import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

    def forward(self, x):
        return self.net(x)


class GlaucoCNN(nn.Module):
    """Input [B,3,512,512] float in [0,1]. Output [B] raw logits (glaucoma)."""

    def __init__(self, widths=(16, 32, 64, 128, 256), dropout=0.3):
        super().__init__()
        chans = (3,) + tuple(widths)
        self.features = nn.Sequential(
            *[ConvBlock(chans[i], chans[i + 1]) for i in range(len(widths))]
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(widths[-1], 1))

    def forward(self, x):
        x = self.pool(self.features(x)).flatten(1)
        return self.head(x).squeeze(1)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    m = GlaucoCNN()
    out = m(torch.rand(2, 3, 512, 512))
    print("Output shape:", tuple(out.shape))
    print("Trainable parameters:", count_params(m))
    # to run >   python -m src.models.cnn
    # Output
    # Output shape: (2,)
#Trainable parameters: 1180017