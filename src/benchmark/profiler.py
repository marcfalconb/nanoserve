"""Memory Fragmentation & Serving Performance Profiler."""

from typing import List, Dict
import math


def simulate_memory_fragmentation(
    request_lengths: List[int],
    max_context: int = 2048,
    block_size: int = 16,
    bytes_per_token: int = 327680  # e.g., 0.328 MB/token for 70B model or scaled for 1B
) -> Dict[str, float]:
    """
    Compares VRAM allocation and waste between:
    1. Traditional Static Buffer Allocation (pre-allocates max_context per request).
    2. PagedAttention Dynamic Block Allocation (allocates block_size on demand).
    """
    num_requests = len(request_lengths)
    total_needed_tokens = sum(request_lengths)

    # 1. Traditional Static Allocation: reserves max_context slots for every sequence
    static_allocated_tokens = num_requests * max_context
    static_wasted_tokens = static_allocated_tokens - total_needed_tokens
    static_waste_pct = (static_wasted_tokens / static_allocated_tokens) * 100.0

    # 2. PagedAttention Allocation: allocates ceil(len / block_size) * block_size
    paged_allocated_tokens = 0
    for length in request_lengths:
        num_blocks = math.ceil(length / block_size)
        paged_allocated_tokens += num_blocks * block_size

    paged_wasted_tokens = paged_allocated_tokens - total_needed_tokens
    paged_waste_pct = (paged_wasted_tokens / paged_allocated_tokens) * 100.0

    memory_saved_ratio = static_allocated_tokens / float(paged_allocated_tokens)

    return {
        "num_requests": num_requests,
        "total_active_tokens": total_needed_tokens,
        "static_allocated_tokens": static_allocated_tokens,
        "static_wasted_tokens": static_wasted_tokens,
        "static_waste_pct": static_waste_pct,
        "paged_allocated_tokens": paged_allocated_tokens,
        "paged_wasted_tokens": paged_wasted_tokens,
        "paged_waste_pct": paged_waste_pct,
        "memory_capacity_multiplier": memory_saved_ratio
    }


def compute_roofline_operational_intensity(
    num_params: int,
    batch_size: int,
    precision_bytes: int = 2
) -> Dict[str, float]:
    """
    Computes Operational (Arithmetic) Intensity for Autoregressive Decode Phase:
    Intensity = (2 * N * Batch FLOPs) / (2 * N Bytes read from HBM) = Batch FLOPs/Byte
    """
    total_flops = 2 * num_params * batch_size
    bytes_transferred = num_params * precision_bytes
    intensity = total_flops / float(bytes_transferred)

    # Apple M3 Pro bandwidth ≈ 150 GB/s; H100 bandwidth ≈ 3350 GB/s
    return {
        "batch_size": batch_size,
        "total_flops_per_step": total_flops,
        "bytes_transferred": bytes_transferred,
        "operational_intensity_flops_per_byte": intensity,
        "is_memory_bound": intensity < 295.0  # H100 turning point is 295 FLOP/byte
    }
