"""PagedAttention Decoding Kernel (GQA-compatible)."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from src.cache.block_allocator import SequenceBlockTable


def compute_paged_attention(
    query: torch.Tensor,                # [num_heads, head_dim]
    block_table: SequenceBlockTable,
    layer_idx: int,
    num_query_heads: int,
    num_kv_heads: int,
    head_dim: int
) -> torch.Tensor:
    """
    Computes single-token decoding attention using Paged KV cache blocks:
    - Gathers past K and V from non-contiguous physical DRAM blocks via block_table.
    - Broadcasts GQA key/value heads to match query heads (num_query_heads / num_kv_heads).
    - Computes scaled dot-product attention over sequence length.
    Returns: [num_query_heads, head_dim]
    """
    # Read non-contiguous physical blocks into logical past tensors: [seq_len, num_kv_heads, head_dim]
    past_k, past_v = block_table.read_kv(layer_idx)
    seq_len = past_k.shape[0]

    if seq_len == 0:
        return torch.zeros_like(query)

    # Transpose to [num_kv_heads, seq_len, head_dim]
    k = past_k.transpose(0, 1)
    v = past_v.transpose(0, 1)

    # GQA expansion: if num_query_heads > num_kv_heads, repeat KV heads
    num_queries_per_kv = num_query_heads // num_kv_heads
    if num_queries_per_kv > 1:
        # Repeat interleave: [num_query_heads, seq_len, head_dim]
        k = k.repeat_interleave(num_queries_per_kv, dim=0)
        v = v.repeat_interleave(num_queries_per_kv, dim=0)

    # Query: [num_query_heads, 1, head_dim]
    q = query.unsqueeze(1)

    # Scaled Dot-Product: (Q @ K^T) / sqrt(head_dim)
    # [num_query_heads, 1, head_dim] @ [num_query_heads, head_dim, seq_len] -> [num_query_heads, 1, seq_len]
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(head_dim)

    # Softmax over past sequence length
    attn_weights = F.softmax(scores.float(), dim=-1).to(query.dtype)

    # Weighted sum: [num_query_heads, 1, seq_len] @ [num_query_heads, seq_len, head_dim]
    context = torch.matmul(attn_weights, v).squeeze(1)  # [num_query_heads, head_dim]

    return context
