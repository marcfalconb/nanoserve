"""Unit tests for Prefix Caching Engine."""

from src.prefix.prefix_cache import PrefixCache


def test_prefix_caching_and_matching():
    cache = PrefixCache(block_size=4)

    system_prompt = [101, 102, 103, 104, 201, 202, 203, 204]  # 8 tokens = 2 blocks
    cached_blocks = [7, 19]

    # Register system prompt
    cache.register_prefix(system_prompt, cached_blocks)

    # User 1 asks question using exact same system prompt
    query_1 = system_prompt + [501, 502, 503]
    num_matched, matched_blocks = cache.match_prefix(query_1)

    assert num_matched == 8
    assert matched_blocks == [7, 19]

    # User 2 asks with different prefix (no match)
    query_2 = [999, 998, 997, 996] + [501, 502]
    num_matched_2, matched_blocks_2 = cache.match_prefix(query_2)
    assert num_matched_2 == 0
    assert matched_blocks_2 == []

    print("test_prefix_caching_and_matching passed!")


if __name__ == "__main__":
    test_prefix_caching_and_matching()
