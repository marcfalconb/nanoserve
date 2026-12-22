"""Prefix Caching Engine (Radix Trie / Hash-based prefix KV sharing)."""

from typing import List, Tuple, Optional, Dict
import hashlib


class PrefixCache:
    """
    Maintains a hash-indexed cache of precomputed physical KV block sequences.
    Enables instant TTFT speedup for multi-turn chat and shared system prompts.
    """
    def __init__(self, block_size: int = 16):
        self.block_size = block_size
        # Maps token hash -> list of physical block IDs
        self.cache_table: Dict[str, List[int]] = {}

    def _hash_tokens(self, tokens: List[int]) -> str:
        token_bytes = ",".join(map(str, tokens)).encode("utf-8")
        return hashlib.sha256(token_bytes).hexdigest()

    def match_prefix(self, prompt_tokens: List[int]) -> Tuple[int, List[int]]:
        """
        Finds the longest cached block-aligned prefix for prompt_tokens.
        Returns: (num_cached_tokens, cached_block_ids)
        """
        # Prefix matching must be aligned to block_size boundaries
        num_full_blocks = len(prompt_tokens) // self.block_size
        best_match_tokens = 0
        best_block_ids: List[int] = []

        for b in range(num_full_blocks, 0, -1):
            prefix_slice = prompt_tokens[: b * self.block_size]
            h = self._hash_tokens(prefix_slice)
            if h in self.cache_table:
                best_match_tokens = len(prefix_slice)
                best_block_ids = self.cache_table[h]
                break

        return best_match_tokens, best_block_ids

    def register_prefix(self, tokens: List[int], physical_block_ids: List[int]):
        """Caches physical block mappings for a reusable prompt prefix."""
        num_full_blocks = len(tokens) // self.block_size
        if num_full_blocks > 0:
            aligned_tokens = tokens[: num_full_blocks * self.block_size]
            aligned_blocks = physical_block_ids[:num_full_blocks]
            h = self._hash_tokens(aligned_tokens)
            self.cache_table[h] = list(aligned_blocks)
