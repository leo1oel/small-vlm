"""Token-budget buckets must keep every microbatch within the budget.

Samples longer than the last bucket edge used to share one overflow bucket
sized by that edge, so 8000-token microbatches with a 1536 last edge carried
five samples of up to ~2.9k effective tokens (1.8x the budget).
"""

import pytest
import torch

from vlm.data.data_arguments import DataArguments
from vlm.data.energon_dataset import VLMBucketedChatTaskEncoder, effective_sample_length


def _encoder(edges, budget):
    encoder = object.__new__(VLMBucketedChatTaskEncoder)
    encoder.data_args = DataArguments()
    encoder.length_buckets = list(edges)
    encoder.batch_token_budget = budget
    return encoder


def _sample(effective_length):
    # One image of 256 rows replacing its single sentinel token.
    ids = torch.ones(effective_length - 255, dtype=torch.long)
    ids[0] = -200
    return dict(input_ids=ids, image=[(torch.zeros(256, 1), None, None, "image")])


@pytest.mark.parametrize("edges,budget", [([512, 768, 1024, 1536], 8000), ([320, 4096], 32000)])
def test_every_bucket_stays_within_the_token_budget(edges, budget):
    encoder = _encoder(edges, budget)
    keys = {}
    for length in range(300, 12_000, 7):
        sample = _sample(length)
        assert effective_sample_length(sample, encoder.data_args) == length
        key, size = encoder.batch_group_criterion(sample)
        assert size is not None
        assert size * length <= budget or size == 1
        assert keys.setdefault(key, size) == size
    assert sorted(keys) == list(range(len(keys)))


def test_overflow_lengths_get_doubling_buckets():
    encoder = _encoder([512, 768, 1024, 1536], 8000)
    assert encoder.batch_group_criterion(_sample(1536)) == (3, 5)
    assert encoder.batch_group_criterion(_sample(1537)) == (4, 2)
    assert encoder.batch_group_criterion(_sample(2920)) == (4, 2)
    assert encoder.batch_group_criterion(_sample(3073)) == (5, 1)
    assert encoder.batch_group_criterion(_sample(7000)) == (6, 1)
    fixed = _encoder([512, 768, 1024, 1536], None)
    assert fixed.batch_group_criterion(_sample(7000)) == (4, None)
