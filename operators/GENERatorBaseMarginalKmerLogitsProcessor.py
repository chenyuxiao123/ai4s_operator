"""
GENERatorBaseMarginalKmerLogitsProcessor - k-mer logits to base-level selection.

Static source:
  repos/GenerTeam__GENERator-v2-eukaryote-1.2b-base/modeling_generator.py:
  _BPLogitsProcessor, GENERatorForCausalLM.setup_tokenizer, compute_bp_probs

Core operation:
  1. Restrict next-token logits to DNA k-mer token ids.
  2. Convert k-mer token probabilities into per-position nucleotide marginals.
  3. Select or sample each base independently from the marginal distributions.
  4. Re-map the selected base tuple to one k-mer token id and force generation
     to that token.

Notes:
  - Static candidate only; runtime fusion/profiling evidence is not included.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def generator_base_marginal_kmer_logits(
    scores,
    kmer_ids,
    bp_base_index,
    flat_idx_to_token_id,
    bp_powers,
    do_sample=False,
):
    batch = scores.shape[0]
    k = bp_base_index.shape[0]
    kmer_probs = F.softmax(scores[:, kmer_ids].float(), dim=-1)

    bp_probs = torch.zeros(batch, k, 4, device=scores.device, dtype=kmer_probs.dtype)
    for pos in range(k):
        idx = bp_base_index[pos]
        for nt in range(4):
            bp_probs[:, pos, nt] = kmer_probs[:, idx == nt].sum(dim=-1)

    if do_sample:
        base_indices = torch.multinomial(bp_probs.view(-1, 4), 1).view(batch, k)
    else:
        base_indices = bp_probs.argmax(dim=-1)

    flat_idx = (base_indices * bp_powers).sum(dim=-1)
    selected = flat_idx_to_token_id[flat_idx]
    new_scores = torch.full_like(scores, float("-inf"))
    new_scores.scatter_(1, selected[:, None], 0.0)
    return new_scores, bp_probs


class Model(nn.Module):
    def __init__(self, vocab_size=512, k=3):
        super().__init__()
        self.vocab_size = vocab_size
        self.k = k
        num_kmers = 4 ** k
        self.register_buffer("kmer_ids", torch.arange(num_kmers, dtype=torch.long))
        bp_base_index = torch.zeros(k, num_kmers, dtype=torch.long)
        for flat in range(num_kmers):
            value = flat
            digits = []
            for _ in range(k):
                digits.append(value % 4)
                value //= 4
            for pos, base in enumerate(reversed(digits)):
                bp_base_index[pos, flat] = base
        self.register_buffer("bp_base_index", bp_base_index)
        self.register_buffer("flat_idx_to_token_id", torch.arange(num_kmers, dtype=torch.long))
        self.register_buffer("bp_powers", torch.tensor([4 ** i for i in range(k - 1, -1, -1)], dtype=torch.long))

    def forward(self, scores):
        new_scores, _ = generator_base_marginal_kmer_logits(
            scores,
            self.kmer_ids,
            self.bp_base_index,
            self.flat_idx_to_token_id,
            self.bp_powers,
            False,
        )
        return new_scores


BATCH = 4
VOCAB = 512
K = 3


def get_inputs():
    torch.manual_seed(42)
    return [torch.randn(BATCH, VOCAB)]


def get_init_inputs():
    return [VOCAB, K]
