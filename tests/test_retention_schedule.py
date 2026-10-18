"""The retention (continued-distillation) weight follows its schedule on the model.

The forward of every arm reads ``_continued_distill_weight``; the dynamic VLM class
only has the methods its table registers, so a missing entry broke every forward.
"""

import torch
from test_caption_structure import tiny_model


def test_every_model_reads_its_retention_weight():
    model = tiny_model(source_routed_attention_mode="none")
    assert model._continued_distill_weight() == 0.0
    model.config.vision_distill_continue_weight = 2.0
    assert model._continued_distill_weight() == 2.0  # constant schedule reads no step
    model.config.vision_distill_continue_weight_schedule = "first_fraction"
    model.config.vision_distill_continue_weight_fraction = 0.5
    model.config.vision_distill_continue_schedule_steps = 100
    model._caption_dropout_step.fill_(49)
    assert model._continued_distill_weight() == 2.0
    model._caption_dropout_step.fill_(50)
    assert model._continued_distill_weight() == 0.0
    model.config.vision_distill_continue_weight_schedule = "cosine"
    assert torch.isclose(torch.tensor(model._continued_distill_weight()), torch.tensor(1.0))
