import torch
import torch.nn as nn

class TransformerModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.embedding = nn.Linear(28, 64)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=64,
            nhead=4,
            dim_feedforward=128,
            dropout=0.1,
            batch_first=True
        )

        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.classifier = nn.Linear(64, 10)

    def forward(self, x):
        # x: (B, 1, 28, 28)
        x = x.squeeze(1)          # (B, 28, 28)
        x = self.embedding(x)     # (B, 28, 64)
        x = self.encoder(x)       # (B, 28, 64)
        x = x.mean(dim=1)         # global average pooling
        return self.classifier(x)
