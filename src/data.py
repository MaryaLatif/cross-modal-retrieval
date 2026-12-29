from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from src.vocab import Vocab

CAPTION_COLS = [f"caption_{i}" for i in range(5)]
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def _decode_image(value) -> Image.Image:
    if isinstance(value, Image.Image):
        return value.convert("RGB")
    if isinstance(value, dict):
        if value.get("bytes") is not None:
            return Image.open(io.BytesIO(value["bytes"])).convert("RGB")
        if value.get("path"):
            return Image.open(value["path"]).convert("RGB")
    if isinstance(value, (bytes, bytearray)):
        return Image.open(io.BytesIO(value)).convert("RGB")
    raise TypeError(f"unsupported image cell type: {type(value)}")


def load_split_frames(data_dir: str | Path) -> dict[str, pd.DataFrame]:
    data_dir = Path(data_dir)
    frames = {}
    for split, pattern in (
        ("train", "train-*.parquet"),
        ("val", "validation-*.parquet"),
        ("test", "test-*.parquet"),
    ):
        paths = sorted(data_dir.glob(pattern))
        if not paths:
            raise FileNotFoundError(f"no parquet for split {split} in {data_dir}")
        frames[split] = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
    return frames


def captions_from_row(row) -> list[str]:
    return [str(row[c]) for c in CAPTION_COLS]


def build_transforms(image_size: int, augment: bool) -> transforms.Compose:
    if augment:
        ops = [
            transforms.RandomResizedCrop(image_size, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.2, 0.2, 0.2, 0.05),
        ]
    else:
        ops = [
            transforms.Resize(image_size + 16),
            transforms.CenterCrop(image_size),
        ]
    ops.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return transforms.Compose(ops)


class PairDataset(Dataset):
    """One (image, caption) pair per item. Train uses all 5 captions."""

    def __init__(self, frame: pd.DataFrame, vocab: Vocab, transform, max_len: int, expand_captions: bool):
        frame = frame.reset_index(drop=True)
        self.images = frame["image"].tolist()
        self.captions: list[str] = []
        self.image_index: list[int] = []
        for i, row in frame.iterrows():
            caps = captions_from_row(row)
            if expand_captions:
                for cap in caps:
                    self.captions.append(cap)
                    self.image_index.append(int(i))
            else:
                self.captions.append(caps[0])
                self.image_index.append(int(i))
        self.vocab = vocab
        self.transform = transform
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.captions)

    def __getitem__(self, idx: int):
        image = _decode_image(self.images[self.image_index[idx]])
        image = self.transform(image)
        tokens = torch.tensor(self.vocab.encode(self.captions[idx], self.max_len), dtype=torch.long)
        return image, tokens


class RetrievalDataset(Dataset):
    """Unique images; captions kept separately for evaluation."""

    def __init__(self, frame: pd.DataFrame, transform):
        self.images = frame["image"].tolist()
        self.captions = [captions_from_row(row) for _, row in frame.iterrows()]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        image = _decode_image(self.images[idx])
        return self.transform(image), idx
