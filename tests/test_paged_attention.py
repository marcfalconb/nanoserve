"""Unit tests for PagedAttention GQA Kernel."""

import torch
import torch.nn.functional as F
from src.cache.block_allocator import BlockAllocator, SequenceBlockTable
from src.attention.paged_attention import compute_paged_attention


def test_paged_attention_vs_contiguous():
    torch.manual_seed(42)
    device = "cpu"
    num_query_heads = 4
    num_kv_heads = 2
    head_dim = 16
    seq_len = 12
    block_size = 4

    allocator = BlockAllocator(
        num_blocks=8,
        block_size=block_size,
        num_layers=1,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        dtype=torch.float32,
        device=device
    )
    table = SequenceBlockTable(allocator, request_id="test_attn")

    # Generate random past keys and values
    contiguous_k = torch.randn(seq_len, num_kv_heads, head_dim)
    contiguous_v = torch.randn(seq_len, num_kv_heads, head_dim)

    # Write into non-contiguous physical blocks via block table
    for t in range(seq_len):
        table.append_slot()
        table.write_kv(0, contiguous_k[t], contiguous_v[t])

    # Single-token query at decode step
    query = torch.randn(num_query_heads, head_dim)

    # 1. Compute via PagedAttention
    paged_out = compute_paged_attention(
        query=query,
        block_table=table,
        layer_idx=0,
        num_query_heads=num_query_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim
    )

    # 2. Compute via Standard Reference Contiguous Attention
    # Repeat KV heads for GQA: [seq_len, num_query_heads, head_dim]
    k_ref = contiguous_k.repeat_interleave(num_query_heads // num_kv_heads, dim=1).transpose(0, 1) # [H_q, S, D]
    v_ref = contiguous_v.repeat_interleave(num_query_heads // num_kv_heads, dim=1).transpose(0, 1) # [H_q, S, D]

    q_ref = query.unsqueeze(1) # [H_q, 1, D]
    scores_ref = torch.matmul(q_ref, k_ref.transpose(-2, -1)) / (head_dim ** 0.5)
    attn_weights = F.softmax(scores_ref, dim=-1)
    ref_out = torch.matmul(attn_weights, v_ref).squeeze(1) # [H_q, D]

    # Verify mathematical equivalence
    assert torch.allclose(paged_out, ref_out, atol=1e-5), "PagedAttention must match reference contiguous attention!"
    print("test_paged_attention_vs_contiguous passed!")


if __name__ == "__main__":
    test_paged_attention_vs_contiguous()
