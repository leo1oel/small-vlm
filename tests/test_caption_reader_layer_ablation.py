import pytest
import torch
from caption_reader_layer_ablation import layer_conditions, suppress_readers


def test_layer_groups_are_complements():
    groups = layer_conditions(28)
    assert groups["drop_8_14"] == tuple(range(8, 15))
    assert groups["keep_8_14"] == (*range(1, 8), *range(15, 29))
    assert groups["intact"] == ()
    assert groups["drop_all"] == tuple(range(1, 29))
    with pytest.raises(ValueError):
        layer_conditions(27)


def test_suppression_only_selected_module_and_cleanup_on_error():
    modules = [torch.nn.Identity(), torch.nn.Identity()]
    value = torch.tensor([[1.0, -3.0]])
    with pytest.raises(RuntimeError), suppress_readers(modules, (2,)):
        assert torch.equal(modules[0](value), value)
        assert torch.equal(modules[1](value), torch.zeros_like(value))
        raise RuntimeError("test cleanup")
    assert torch.equal(modules[1](value), value)
