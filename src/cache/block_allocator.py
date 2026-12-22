"""Physical Memory Block Allocator & Logical-to-Physical Block Table."""

from typing import List, Tuple, Dict
import torch


class BlockAllocator:
    """
    Physical KV-cache pool in GPU/MPS memory.
    Partitions memory into fixed-size token blocks (e.g., 16 tokens).
    Assigns non-contiguous blocks on demand, eliminating external fragmentation.
    """
    def __init__(
        self,
        num_blocks: int = 512,
        block_size: int = 16,
        num_layers: int = 30,
        num_kv_heads: int = 3,
        head_dim: int = 64,
        dtype: torch.dtype = torch.bfloat16,
        device: str = "cpu"
    ):
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.dtype = dtype
        self.device = device

        self.free_blocks: List[int] = list(range(num_blocks))

        # Physical KV tensor pool: [num_layers, num_blocks, 2 (K/V), block_size, num_kv_heads, head_dim]
        self.kv_pool = torch.zeros(
            (num_layers, num_blocks, 2, block_size, num_kv_heads, head_dim),
            dtype=dtype,
            device=device
        )

        bytes_per_elem = 2 if dtype == torch.bfloat16 else 4
        self.total_bytes = self.kv_pool.numel() * bytes_per_elem
        self.total_mb = self.total_bytes / (1024 * 1024)

    def allocate(self) -> int:
        if not self.free_blocks:
            raise MemoryError("KV Cache Out-of-Memory: All physical blocks allocated!")
        return self.free_blocks.pop(0)

    def free(self, block_id: int):
        if block_id not in self.free_blocks:
            self.free_blocks.append(block_id)

    @property
    def num_allocated(self) -> int:
        return self.num_blocks - len(self.free_blocks)

    @property
    def utilization_pct(self) -> float:
        return (self.num_allocated / self.num_blocks) * 100.0


class SequenceBlockTable:
    """
    Maps logical sequence tokens for a single request to non-contiguous physical blocks.
    Acts as the Virtual Memory page table for a sequence.
    """
    def __init__(self, allocator: BlockAllocator, request_id: str):
        self.allocator = allocator
        self.request_id = request_id
        self.block_ids: List[int] = []
        self.num_tokens: int = 0

    def append_slot(self) -> Tuple[int, int]:
        """
        Returns (physical_block_id, slot_in_block) for next token.
        Allocates a new physical block if previous block is filled.
        """
        slot = self.num_tokens % self.allocator.block_size
        if slot == 0:
            new_block = self.allocator.allocate()
            self.block_ids.append(new_block)

        current_block = self.block_ids[-1]
        self.num_tokens += 1
        return current_block, slot

    def write_kv(
        self,
        layer_idx: int,
        k_val: torch.Tensor,  # [num_kv_heads, head_dim]
        v_val: torch.Tensor   # [num_kv_heads, head_dim]
    ):
        """Writes single-token Key and Value into the allocated physical slot."""
        # Find slot for the current latest token
        slot = (self.num_tokens - 1) % self.allocator.block_size
        block_id = self.block_ids[-1]

        self.allocator.kv_pool[layer_idx, block_id, 0, slot, :, :] = k_val
        self.allocator.kv_pool[layer_idx, block_id, 1, slot, :, :] = v_val

    def read_kv(self, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Gathers all past Keys and Values for this sequence across its physical blocks.
        Returns: (Keys, Values) with shape [num_tokens, num_kv_heads, head_dim]
        """
        if self.num_tokens == 0:
            empty = torch.empty(
                (0, self.allocator.num_kv_heads, self.allocator.head_dim),
                dtype=self.allocator.dtype,
                device=self.allocator.device
            )
            return empty, empty

        keys_list = []
        values_list = []
        tokens_remaining = self.num_tokens

        for block_id in self.block_ids:
            tokens_in_block = min(self.allocator.block_size, tokens_remaining)
            k_chunk = self.allocator.kv_pool[layer_idx, block_id, 0, :tokens_in_block, :, :]
            v_chunk = self.allocator.kv_pool[layer_idx, block_id, 1, :tokens_in_block, :, :]
            keys_list.append(k_chunk)
            values_list.append(v_chunk)
            tokens_remaining -= tokens_in_block

        keys = torch.cat(keys_list, dim=0)
        values = torch.cat(values_list, dim=0)
        return keys, values

    def release(self):
        """Frees all physical blocks allocated to this sequence back to the pool."""
        for b in self.block_ids:
            self.allocator.free(b)
        self.block_ids.clear()
        self.num_tokens = 0
