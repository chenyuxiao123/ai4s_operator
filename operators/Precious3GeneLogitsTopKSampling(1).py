"""
Precious3GeneLogitsTopKSampling - Temperature-scaled top-p/top-k logits sampling for Precious3.

From: https://huggingface.co/insilicomedicine/precious3-gpt-multi-modal handler.py:EndpointHandler.custom_generate

Core operation:
  1. Temperature scaling: logits = logits / temperature
  2. Sort logits in descending order to get sorted_logits and sorted_indices
  3. Compute cumulative probabilities from softmax of sorted logits
  4. Create top-p mask: positions where cumulative_probs > top_p
  5. Create top-k mask: positions beyond top_k index
  6. Combine masks (top-p OR top-k)
  7. Apply mask to ORIGINAL logits (not sorted): set masked positions to -inf
  8. Apply softmax to masked logits and sample token via multinomial

Notes:
  - The mask is applied to the original logits, not the sorted ones (source behavior)
  - Note: source code uses `logits.where(sorted_indices_to_remove, inf_tensor)` which
    applies the sorted mask to original logits - this is preserved as per task requirement
  - Config: vocab=63740, n_gene_tokens=250, top_p=0.95, top_k=1000
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def precious3_gene_logits_top_k_sampling(logits, temperature=1.0, top_p=0.95, top_k=1000):
    """Functional core for Precious3 gene logits top-k sampling.

    Args:
        logits: Logits tensor [seq_len, vocab] or [batch, seq_len, vocab]
        temperature: Temperature scaling factor (default 1.0)
        top_p: Top-p (nucleus) sampling threshold (default 0.95)
        top_k: Top-k sampling threshold (default 1000)

    Returns:
        sampled_token: Sampled token index [batch] or [seq_len-1] depending on context
        masked_logits: Logits after temperature scaling and masking (for potential reuse)
    """
    # Ensure logits are in the right shape - handle batch dimension
    batch_dim = 0
    if logits.dim() == 2:
        # [seq_len, vocab] -> add batch dim
        logits = logits.unsqueeze(0)
        batch_dim = 0
    elif logits.dim() == 3:
        # [batch, seq_len, vocab] - we'll sample from the last token
        batch_dim = 0

    # Temperature scaling
    if temperature != 1.0:
        logits = logits / temperature

    # Take the last token's logits for sampling [batch, vocab]
    last_logits = logits[:, -1, :]  # [batch, vocab]

    # Sort logits in descending order
    sorted_logits, sorted_indices = torch.sort(last_logits, descending=True)  # [batch, vocab]

    # Compute cumulative probabilities from softmax of sorted logits
    probs = F.softmax(sorted_logits, dim=-1)
    cumulative_probs = torch.cumsum(probs, dim=-1)  # [batch, vocab]

    # Create top-p mask: positions where cumulative_probs > top_p
    sorted_indices_to_remove = cumulative_probs > top_p  # [batch, vocab]

    # Create top-k mask: positions beyond top_k
    if top_k > 0:
        # Set all positions beyond top_k to be removed
        sorted_indices_to_remove[..., top_k:] = True

    # inf tensor with same device and dtype as logits
    inf_tensor = torch.tensor(float("-inf"), device=logits.device, dtype=logits.dtype)

    # Apply mask to ORIGINAL logits (not sorted) - preserve source behavior
    # sorted_indices_to_remove is based on sorted logits but applied to original logits
    masked_logits = last_logits.where(sorted_indices_to_remove, inf_tensor)

    # Apply softmax to masked logits and sample
    sample_probs = F.softmax(masked_logits, dim=-1)  # [batch, vocab]
    sampled_token = torch.multinomial(sample_probs, num_samples=1)  # [batch, 1]

    # Return sampled token as [batch] and masked logits
    return sampled_token.squeeze(-1), masked_logits


class Model(nn.Module):
    def __init__(self, temperature=0.8, top_p=0.95, top_k=1000):
        super().__init__()
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k

    def forward(self, logits):
        """
        Args:
            logits: Logits tensor [seq_len, vocab] or [batch, seq_len, vocab]

        Returns:
            sampled_token: Sampled token index [batch]
        """
        sampled_token, _ = precious3_gene_logits_top_k_sampling(
            logits, temperature=self.temperature, top_p=self.top_p, top_k=self.top_k
        )
        return sampled_token


def get_inputs():
    torch.manual_seed(42)
    vocab = 63740
    seq_len = 10
    return [
        torch.randn(1, seq_len, vocab),  # logits from model
    ]


def get_init_inputs():
    return [0.8, 0.95, 1000]