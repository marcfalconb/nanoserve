"""Unit tests for Lossless Speculative Decoding Rejection Sampling."""

import torch
from src.speculative.draft_verifier import verify_speculative_tokens


def test_speculative_perfect_match():
    # If target model agrees 100% with draft model, all K tokens must be accepted
    draft_tokens = [10, 20, 30, 40]
    vocab_size = 50
    probs = torch.zeros(4, vocab_size)
    for i, tok in enumerate(draft_tokens):
        probs[i, tok] = 1.0

    accepted, num_accepted, rate = verify_speculative_tokens(
        draft_tokens=draft_tokens,
        draft_probs=probs,
        target_probs=probs
    )

    assert num_accepted == 4
    assert accepted == draft_tokens
    assert rate == 1.0
    print("test_speculative_perfect_match passed!")


def test_speculative_rejection_and_residual_replacement():
    # Draft predicts [10, 20, 30]
    # But Target assigns 0.0 probability to token 20 at position 1 (forces rejection!)
    draft_tokens = [10, 20, 30]
    vocab_size = 50

    draft_probs = torch.zeros(3, vocab_size)
    target_probs = torch.zeros(3, vocab_size)

    # Position 0: Match on 10
    draft_probs[0, 10] = 1.0
    target_probs[0, 10] = 1.0

    # Position 1: Draft predicts 20, but Target wants 45
    draft_probs[1, 20] = 1.0
    target_probs[1, 45] = 1.0

    # Position 2: Draft predicts 30
    draft_probs[2, 30] = 1.0
    target_probs[2, 30] = 1.0

    accepted, num_accepted, rate = verify_speculative_tokens(
        draft_tokens=draft_tokens,
        draft_probs=draft_probs,
        target_probs=target_probs
    )

    # Token 0 is accepted (10)
    assert accepted[0] == 10
    # Token 1 must be rejected and replaced with 45 from residual!
    assert accepted[1] == 45
    # Token 2 (30) must NOT be in accepted because candidate verification stopped at rejection!
    assert len(accepted) == 2
    assert num_accepted == 2

    print("test_speculative_rejection_and_residual_replacement passed!")


if __name__ == "__main__":
    test_speculative_perfect_match()
    test_speculative_rejection_and_residual_replacement()
