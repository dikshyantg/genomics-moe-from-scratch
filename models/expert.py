import torch.nn as nn


class Expert(nn.Module):
    """
    A small feed-forward expert network for expression vectors.
    """

    def __init__(self, input_dim, hidden_dim, dropout=0.1):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, input_dim),
        )

    def forward(self, x):
        return self.net(x)
