"""Lossless Speculative Decoding Rejection Sampling Engine."""

from typing import List, Tuple
import torch
import torch.nn.functional as F


def verify_speculative_tokens(
    draft_tokens: List[int],         # Speculative candidate token IDs [K]
    draft_probs: torch.Tensor,       # Probability distribution from draft model [K, vocab_size]
    target_probs: torch.Tensor       # Probability distribution from target model [K, vocab_size]
) -> Tuple[List[int], int, float]:
    """
    Implements Leviathan et al. Lossless Speculative Rejection Sampling:
    - Token x is accepted with probability: alpha = min(1, P(x) / Q(x)).
    - If rejected, sample replacement from adjusted residual: max(0, P - Q) / sum(max(0, P - Q)).
    - All subsequent candidate tokens are pruned.
    Returns: (accepted_tokens, number_accepted, acceptance_rate)
    """
    accepted_tokens: List[int] = []
    K = len(draft_tokens)

    for k in range(K):
        token_id = draft_tokens[k]
        q_p = draft_probs[k, token_id].item()
        p_p = target_probs[k, token_id].item()

        # Rejection sampling threshold
        alpha = min(1.0, (p_p + 1e-9) / (q_p + 1e-9))
        u = torch.rand(1).item()

        if u <= alpha:
            # Token accepted
            accepted_tokens.append(token_id)
        else:
            # Token rejected: Sample replacement token from residual distribution
            residual = torch.clamp(target_probs[k] - draft_probs[k], min=0.0)
            res_sum = residual.sum()
            if res_sum > 0:
                residual_prob = residual / res_sum
                replacement = torch.multinomial(residual_prob, num_samples=1).item()
            else:
                replacement = torch.argmax(target_probs[k]).item()
            accepted_tokens.append(replacement)
            # Break out immediately: all subsequent speculative tokens are discarded
            break

    acceptance_rate = len(accepted_tokens) / float(K)
    return accepted_tokens, len(accepted_tokens), acceptance_rate
