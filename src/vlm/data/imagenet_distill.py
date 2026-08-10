"""Map-style ImageNet-1K input for image-only native vision distillation."""

from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset

from .energon_dataset import prepare_vision_distill_image


class ImageNetVisionDistillDataset(Dataset):
    """Complete ImageNet train split with deterministic Stage-1 preprocessing."""

    def __init__(self, root: str | Path) -> None:
        root = Path(root)
        train_root = root / "ILSVRC" / "Data" / "CLS-LOC" / "train"
        if not train_root.is_dir():
            raise FileNotFoundError(f"ImageNet train directory not found: {train_root}")
        synsets = sorted(path for path in train_root.iterdir() if path.is_dir())
        if len(synsets) != 1_000:
            raise ValueError(f"expected 1,000 ImageNet train classes, found {len(synsets)}")
        self.paths = [path for synset in synsets for path in sorted(synset.glob("*.JPEG"))]
        if len(self.paths) != 1_281_167:
            raise ValueError(f"expected 1,281,167 ImageNet train images, found {len(self.paths)}")

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        with Image.open(self.paths[index]) as image:
            return prepare_vision_distill_image(image)
