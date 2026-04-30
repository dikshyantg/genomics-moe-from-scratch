import torch
import torch.nn as nn

from models.expert import Expert
from models.router import Router


class MoELayer(nn.Module):
    """
    Simple readable Mixture-of-Experts layer for expression vectors.
    """

    def __init__(self, input_dim, hidden_dim, num_experts=8, top_k=2, dropout=0.1):
        super().__init__()

        self.num_experts = num_experts
        self.top_k = top_k

        self.experts = nn.ModuleList([
            Expert(input_dim=input_dim, hidden_dim=hidden_dim, dropout=dropout)
            for _ in range(num_experts)
        ])

        self.router = Router(
            input_dim=input_dim,
            num_experts=num_experts,
            top_k=top_k,
        )

    def forward(self, x, return_router_info=False):
        topk_probs, topk_indices, router_probs = self.router(x)

        output = torch.zeros_like(x)

        for k in range(self.top_k):
            expert_ids = topk_indices[:, k]
            expert_weights = topk_probs[:, k].unsqueeze(-1)

            for expert_id in range(self.num_experts):
                mask = expert_ids == expert_id

                if mask.any():
                    expert_input = x[mask]
                    expert_output = self.experts[expert_id](expert_input)
                    output[mask] += expert_weights[mask] * expert_output

        if return_router_info:
            return output, {
                "topk_probs": topk_probs.detach(),
                "topk_indices": topk_indices.detach(),
                "router_probs": router_probs.detach(),
            }

        return output
