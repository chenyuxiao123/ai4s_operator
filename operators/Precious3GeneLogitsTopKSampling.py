"""
Precious3GeneLogitsTopKSampling - logits filtering and gene-token top-k append
used by the Precious3 inference handler.

Static source:
  repos/insilicomedicine__precious3-gpt-multi-modal/handler.py:
  EndpointHandler.generate_sequences

Core operation:
  1. Apply temperature scaling.
  2. Sort logits, compute softmax+cumsum for nucleus filtering, and apply top-k.
  3. Select top gene tokens from the final position and append them plus an end tag.

Notes:
  - This is a static candidate, not yet validated with runtime profiler evidence.
  - The source uses tokenizer.encode(...) for special token ids; this sample takes
    the current and end token ids as init inputs.
  - The source appears to use logits.where(sorted_indices_to_remove, -inf), which
    keeps removed positions and masks retained positions. This sample preserves
    that behavior to mirror the code exactly; dynamic validation should confirm
    whether this is intentional.
"""

import torch
import torch.nn as nn


def precious3_gene_logits_topk_sampling(
    logits,
    current_token,
    temperature,
    top_p,
    top_k,
    n_gene_tokens,
    end_token_id,
):
    """Functional core with explicit tensors."""
    if temperature != 1.0:
        logits = logits / temperature

    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
    cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
    sorted_indices_to_remove = cumulative_probs > top_p
    if top_k > 0:
        sorted_indices_to_remove[..., top_k:] = True

    inf_tensor = torch.tensor(float("-inf"), dtype=logits.dtype, device=logits.device)
    filtered_logits = logits.where(sorted_indices_to_remove, inf_tensor)

    gene_scores = torch.softmax(filtered_logits, dim=-1)[0, -1, :].flatten()
    top_gene_tokens = torch.topk(gene_scores, n_gene_tokens).indices
    appended = torch.cat(
        (
            current_token,
            top_gene_tokens.unsqueeze(0),
            torch.tensor([[end_token_id]], dtype=current_token.dtype, device=current_token.device),
        ),
        dim=-1,
    )
    return appended, top_gene_tokens, sorted_indices


class Model(nn.Module):
    def __init__(self, temperature, top_p, top_k, n_gene_tokens, end_token_id):
        super().__init__()
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.n_gene_tokens = n_gene_tokens
        self.end_token_id = end_token_id

    def forward(self, logits, current_token):
        return precious3_gene_logits_topk_sampling(
            logits,
            current_token,
            self.temperature,
            self.top_p,
            self.top_k,
            self.n_gene_tokens,
            self.end_token_id,
        )


BATCH = 1
SEQ_LEN = 32
VOCAB_SIZE = 63740
N_GENE_TOKENS = 250
END_TOKEN_ID = 63710


def get_inputs():
    torch.manual_seed(42)
    logits = torch.randn(BATCH, SEQ_LEN, VOCAB_SIZE, dtype=torch.bfloat16)
    current_token = torch.randint(0, VOCAB_SIZE, (BATCH, SEQ_LEN), dtype=torch.long)
    return [logits, current_token]


def get_init_inputs():
    return [1.0, 0.95, 1000, N_GENE_TOKENS, END_TOKEN_ID]
