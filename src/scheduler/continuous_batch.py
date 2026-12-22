"""Continuous (Iteration-Level) Batching Scheduler."""

from dataclasses import dataclass, field
from typing import List, Dict, Optional
import time
import torch

from src.cache.block_allocator import BlockAllocator, SequenceBlockTable


@dataclass
class GenerationRequest:
    request_id: str
    prompt_tokens: List[int]
    max_new_tokens: int = 50
    output_tokens: List[int] = field(default_factory=list)
    arrival_time: float = field(default_factory=time.time)
    start_time: Optional[float] = None
    finish_time: Optional[float] = None
    is_finished: bool = False
    block_table: Optional[SequenceBlockTable] = None


class ContinuousBatchScheduler:
    """
    Iteration-level continuous batching scheduler:
    - Ejects finished sequences immediately upon completion, freeing memory.
    - Admits waiting requests dynamically between iteration decode steps.
    - Eliminates padding bubbles and GPU idle time.
    """
    def __init__(self, allocator: BlockAllocator, max_batch_size: int = 8):
        self.allocator = allocator
        self.max_batch_size = max_batch_size

        self.waiting_queue: List[GenerationRequest] = []
        self.running_batch: List[GenerationRequest] = []
        self.completed_requests: List[GenerationRequest] = []

    def submit_request(self, request: GenerationRequest):
        """Adds a newly arrived request to the waiting queue."""
        self.waiting_queue.append(request)

    def schedule_next_iteration(self) -> List[GenerationRequest]:
        """
        Invoked before every decode step:
        1. Eject finished requests from running batch & release their physical memory blocks.
        2. Admit waiting requests if capacity and physical blocks permit.
        Returns the active batch of requests for the current iteration.
        """
        # 1. Eject completed requests
        active_batch = []
        for req in self.running_batch:
            if req.is_finished:
                req.finish_time = time.time()
                # Immediately return memory blocks to pool
                if req.block_table is not None:
                    req.block_table.release()
                self.completed_requests.append(req)
            else:
                active_batch.append(req)
        self.running_batch = active_batch

        # 2. Admit waiting requests
        while self.waiting_queue and len(self.running_batch) < self.max_batch_size:
            # Check if allocator has enough blocks for initial prompt
            next_req = self.waiting_queue[0]
            needed_blocks = (len(next_req.prompt_tokens) // self.allocator.block_size) + 1

            if len(self.allocator.free_blocks) >= needed_blocks:
                admitted_req = self.waiting_queue.pop(0)
                admitted_req.start_time = time.time()
                admitted_req.block_table = SequenceBlockTable(self.allocator, admitted_req.request_id)
                self.running_batch.append(admitted_req)
            else:
                # Memory full; wait for running requests to finish and release blocks
                break

        return self.running_batch

    @property
    def has_pending_work(self) -> bool:
        return bool(self.waiting_queue or self.running_batch)
