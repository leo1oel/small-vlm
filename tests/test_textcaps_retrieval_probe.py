import importlib.util
import io
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from PIL import Image

_SPEC = importlib.util.spec_from_file_location(
    "textcaps_probe", Path(__file__).parents[1] / "devtools" / "textcaps_retrieval_probe.py"
)
assert _SPEC and _SPEC.loader
probe = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(probe)


def test_textcaps_parquet_dataset(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    encoded = io.BytesIO()
    Image.new("RGB", (4, 3), (10, 20, 30)).save(encoded, format="JPEG")
    table = pa.table(
        {
            "image": pa.array(
                [{"bytes": encoded.getvalue(), "path": "sample.jpg"}],
                type=pa.struct([("bytes", pa.binary()), ("path", pa.string())]),
            ),
            "image_id": ["unique"],
            "caption_str": [[f"caption {index}" for index in range(5)]],
            "set_name": ["train"],
        }
    )
    pq.write_table(table, data / "train-00000-of-00002.parquet")
    pq.write_table(
        table.set_column(1, "image_id", pa.array(["unique-2"])),
        data / "train-00001-of-00002.parquet",
    )
    dataset = probe.TextCapsParquetDataset(tmp_path, "train", expected_size=2)
    image, caption, captions, index = dataset[0]
    assert image.size == (4, 3)
    assert caption == "caption 0" and len(captions) == 5 and index == 0
    dataset.set_epoch(4)
    assert dataset[0][1] == "caption 4"
    assert dataset[1][0].size == (4, 3)


def test_deduplicate_distributed_validation_padding():
    indices = torch.tensor([0, 2, 1, 0])
    embeddings = {"student": torch.tensor([[0.0], [2.0], [1.0], [99.0]])}
    result = probe.deduplicate_distributed_rows(indices, embeddings, expected_size=3)
    assert result["student"].squeeze(1).tolist() == [0.0, 1.0, 2.0]
