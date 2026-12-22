"""Unit tests for Continuous Batching Scheduler."""

from src.cache.block_allocator import BlockAllocator
from src.scheduler.continuous_batch import ContinuousBatchScheduler, GenerationRequest


def test_continuous_batching_lifecycle():
    allocator = BlockAllocator(num_blocks=32, block_size=4, num_layers=1, num_kv_heads=1, head_dim=8)
    scheduler = ContinuousBatchScheduler(allocator, max_batch_size=2)

    # Submit 3 requests
    req1 = GenerationRequest(request_id="req_1", prompt_tokens=[1, 2, 3], max_new_tokens=2)
    req2 = GenerationRequest(request_id="req_2", prompt_tokens=[4, 5], max_new_tokens=4)
    req3 = GenerationRequest(request_id="req_3", prompt_tokens=[6, 7, 8], max_new_tokens=2)

    scheduler.submit_request(req1)
    scheduler.submit_request(req2)
    scheduler.submit_request(req3)

    assert len(scheduler.waiting_queue) == 3
    assert len(scheduler.running_batch) == 0

    # Iteration 1: Admits req1 and req2 (max_batch_size = 2)
    batch = scheduler.schedule_next_iteration()
    assert len(batch) == 2
    assert batch[0].request_id == "req_1"
    assert batch[1].request_id == "req_2"
    assert len(scheduler.waiting_queue) == 1

    # Simulate req1 finishing
    req1.is_finished = True

    # Iteration 2: Ejects req1, frees its memory, admits req3!
    batch = scheduler.schedule_next_iteration()
    assert len(batch) == 2
    assert batch[0].request_id == "req_2"
    assert batch[1].request_id == "req_3"
    assert len(scheduler.completed_requests) == 1
    assert scheduler.completed_requests[0].request_id == "req_1"
    assert len(scheduler.waiting_queue) == 0

    print("test_continuous_batching_lifecycle passed!")


if __name__ == "__main__":
    test_continuous_batching_lifecycle()
