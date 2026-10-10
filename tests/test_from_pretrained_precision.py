"""trainer.from_pretrained continuation keeps fp32-stored tensors fp32 (audit 3, 3.8).

load_model's from_pretrained branch loads a saved VLM in the bf16 AMP load dtype,
so an fp32-trained checkpoint was rounded (relative change about 1.7e-3) before
the trainables were promoted back, and the frozen fp32 retention head stayed bf16.
"""

import torch
from test_caption_structure import tiny_model

from vlm.models.vision_distill_student import restore_stored_precision


def test_restore_stored_precision_readopts_fp32_tensors_bit_exact(tmp_path):
    model = tiny_model().to(torch.bfloat16)
    fp32_names = set()
    with torch.no_grad():
        for index, (name, parameter) in enumerate(model.named_parameters()):
            if index % 2:  # trained fp32 tensors and the fp32 retention head alike
                parameter.data = parameter.data.float() + 1e-4 * torch.randn(parameter.shape)
                fp32_names.add(name)
    saved = {name: p.detach().clone() for name, p in model.named_parameters()}
    model.save_pretrained(tmp_path)

    reloaded = type(model).from_pretrained(tmp_path, dtype=torch.bfloat16)
    rounded = dict(reloaded.named_parameters())
    assert all(rounded[name].dtype == torch.bfloat16 for name in fp32_names)

    restored = restore_stored_precision(reloaded, tmp_path)
    assert restored == sum(saved[name].numel() for name in fp32_names)
    for name, parameter in reloaded.named_parameters():
        assert parameter.dtype == saved[name].dtype, name
        assert torch.equal(parameter, saved[name]), name
    assert restore_stored_precision(reloaded, tmp_path) == 0  # idempotent
