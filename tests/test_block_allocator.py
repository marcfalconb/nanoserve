"""Unit tests for Block Allocator and Sequence Block Table."""

import pytest
import torch
from src.cache.block_allocator import BlockAllocator, SequenceBlockTable


def test_block_allocator_allocation_and_free():
    allocator = BlockAllocator(
        num_blocks=8,
        block_size=16,
        num_layers=2,
        num_kv_heads=2,
        head_dim=32,
        device="cpu"
    )
    assert len(allocator.free_blocks) == 8
    assert allocator.utilization_pct == 0.0

    b1 = allocator.allocate()
    b2 = allocator.allocate()
    assert b1 != b2
    assert allocator.num_allocated == 2
    assert allocator.utilization_pct == 25.0

    allocator.free(b1)
    assert allocator.num_allocated == 1
    assert b1 in allocator.free_blocks

    # Allocate remaining 7 blocks
    for _ in range(7):
        allocator.allocate()

    assert allocator.num_allocated == 8
    with pytest.raises(MemoryError):
        allocator.allocate()

    print("test_block_allocator_allocation_and_free passed!")


def test_sequence_block_table_read_write():
    allocator = BlockAllocator(
        num_blocks=16,
        block_size=4,  # Small 4-token block to force multiple block allocations
        num_layers=1,
        num_kv_heads=2,
        head_dim=8,
        device="cpu"
    )
    table = SequenceBlockTable(allocator, request_id="req_001")

    # Add 10 tokens (requires 3 physical blocks: 4 + 4 + 2)
    for i in range(10):
        block_id, slot = table.append_slot()
        k_val = torch.full((2, 8), float(i))
        v_val = torch.full((2, 8), float(i * 10))
        table.write_kv(layer_idx=0, k_val=k_val, v_val=v_val)

    assert len(table.block_ids) == 3  # ceil(10 / 4) = 3
    assert table.num_tokens == 10

    # Read back all 10 tokens
    keys, values = table.read_kv(layer_idx=0)
    assert keys.shape == (10, 2, 8)
    assert values.shape == (10, 2, 8)

    # Verify token 7 value is 70.0
    assert torch.all(values[7] == 70.0)

    # Release and verify memory returns to allocator
    table.release()
    assert len(table.block_ids) == 0
    assert allocator.num_allocated == 0

    print("test_sequence_block_table_read_write passed!")


if __name__ == "__main__":
    test_block_allocator_allocation_and_free()
    test_sequence_block_table_read_write()
