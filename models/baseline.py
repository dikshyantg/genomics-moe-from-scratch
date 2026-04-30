import torch.nn as nn


class ExpressionMLPBaseline(nn.Module):
    """
    Dense MLP baseline for expression classification.
    """

    def __init__(self, input_dim, hidden_dim, num_classes, dropout=0.1):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        return self.net(x)
