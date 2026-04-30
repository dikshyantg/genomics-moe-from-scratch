import torch.nn as nn
import torch.nn.functional as F
import torch


class Router(nn.Module):
    """
    Learnable router that assigns each sample to top-k experts.
    """

    def __init__(self, input_dim, num_experts, top_k=2):
        super().__init__()

        if top_k > num_experts:
            raise ValueError("top_k cannot be greater than num_experts.")

        self.num_experts = num_experts
        self.top_k = top_k
        self.gate = nn.Linear(input_dim, num_experts)

    def forward(self, x):
        router_logits = self.gate(x)
        router_probs = F.softmax(router_logits, dim=-1)

        topk_probs, topk_indices = torch.topk(
            router_probs,
            k=self.top_k,
            dim=-1,
        )

        topk_probs = topk_probs / topk_probs.sum(dim=-1, keepdim=True)

        return topk_probs, topk_indices, router_probs
