import torch.nn as nn

from models.moe import MoELayer


class GenomicsMoEClassifier(nn.Module):
    """
    MoE classifier for gene-expression vectors.
    """

    def __init__(
        self,
        input_dim,
        hidden_dim,
        num_classes,
        num_experts=8,
        top_k=2,
        dropout=0.1,
    ):
        super().__init__()

        self.input_layer = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.moe = MoELayer(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_experts=num_experts,
            top_k=top_k,
            dropout=dropout,
        )

        self.classifier = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x, return_router_info=False):
        x = self.input_layer(x)

        if return_router_info:
            x, router_info = self.moe(x, return_router_info=True)
            logits = self.classifier(x)
            return logits, router_info

        x = self.moe(x)
        return self.classifier(x)
