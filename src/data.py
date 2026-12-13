from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset


LESION_LABELS = ("EX", "HE", "MA", "SE")


def crop_fundus(image: Image.Image, margin: float = 0.02) -> Image.Image:
    bounds = fundus_bounds(image, margin)
    return image.crop(bounds)


def fundus_bounds(image: Image.Image, margin: float = 0.02) -> tuple[int, int, int, int]:
    rgb = np.asarray(image.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    coordinates = cv2.findNonZero(mask)
    if coordinates is None:
        return (0, 0, rgb.shape[1], rgb.shape[0])

    x, y, width, height = cv2.boundingRect(coordinates)
    side_margin = int(width * margin)
    vertical_margin = int(height * margin)
    x0 = max(0, x - side_margin)
    y0 = max(0, y - vertical_margin)
    x1 = min(rgb.shape[1], x + width + side_margin)
    y1 = min(rgb.shape[0], y + height + vertical_margin)
    return (x0, y0, x1, y1)


def resize_fundus(
    image: Image.Image,
    image_size: int,
    resample: Optional[int] = None,
) -> Image.Image:
    if image_size <= 0:
        raise ValueError("image_size must be greater than zero")
    if resample is None:
        resample = Image.Resampling.BILINEAR
    if image.mode not in {"L", "RGB"}:
        image = image.convert("RGB")
    image.thumbnail((image_size, image_size), resample=resample)
    background = 0 if image.mode == "L" else (0, 0, 0)
    canvas = Image.new(image.mode, (image_size, image_size), background)
    left = (image_size - image.width) // 2
    top = (image_size - image.height) // 2
    canvas.paste(image, (left, top))
    return canvas


def resize_mask(mask: np.ndarray, image_size: int) -> torch.Tensor:
    if mask.ndim != 2:
        raise ValueError("mask must be a two-dimensional array")
    resized = resize_fundus(
        Image.fromarray(mask.astype(np.uint8), mode="L"),
        image_size,
        resample=Image.Resampling.NEAREST,
    )
    return torch.from_numpy(np.asarray(resized, dtype=np.int64).copy())


def normalize_image(
    image: Image.Image,
    mean: Sequence[float] = (0.485, 0.456, 0.406),
    std: Sequence[float] = (0.229, 0.224, 0.225),
) -> torch.Tensor:
    array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    mean_array = np.asarray(mean, dtype=np.float32)[None, None, :]
    std_array = np.asarray(std, dtype=np.float32)[None, None, :]
    array = (array - mean_array) / std_array
    return torch.from_numpy(array.transpose(2, 0, 1)).float()


def preprocess_image(
    image: Image.Image,
    image_size: int,
    mean: Sequence[float] = (0.485, 0.456, 0.406),
    std: Sequence[float] = (0.229, 0.224, 0.225),
) -> torch.Tensor:
    cropped = crop_fundus(image)
    resized = resize_fundus(cropped, image_size)
    return normalize_image(resized, mean, std)


class ClassificationDataset(Dataset):
    def __init__(
        self,
        metadata_csv: str | Path,
        split: str,
        image_size: int = 512,
        project_root: Optional[str | Path] = None,
    ) -> None:
        self.project_root = Path(project_root or Path(__file__).resolve().parents[1])
        self.metadata = pd.read_csv(metadata_csv)
        self.metadata = self.metadata[
            (self.metadata["split"] == split)
            & (self.metadata["grade"] != 5)
        ].reset_index(drop=True)
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.metadata)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.metadata.iloc[index]
        image_path = self.project_root / str(row["image_path"])
        with Image.open(image_path) as image:
            tensor = preprocess_image(image, self.image_size)
        label = torch.tensor(int(row["grade"]), dtype=torch.long)
        return tensor, label


class SegmentationDataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        split: str,
        image_size: int = 512,
    ) -> None:
        self.root = Path(root)
        split_root = self.root / split
        self.image_root = split_root / "image"
        label_roots = (split_root / "label", split_root / "segmentation label")
        self.label_root = next((path for path in label_roots if path.is_dir()), None)
        if self.label_root is None:
            raise FileNotFoundError(
                f"No lesion label directory found under {split_root}"
            )
        if not self.image_root.is_dir():
            raise FileNotFoundError(f"Image directory not found: {self.image_root}")
        self.image_paths = sorted(
            path for path in self.image_root.iterdir()
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
        )
        if not self.image_paths:
            raise ValueError(f"No images found under {self.image_root}")
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image_path = self.image_paths[index]
        with Image.open(image_path) as image:
            bounds = fundus_bounds(image)
            cropped_image = image.crop(bounds)
            image_tensor = normalize_image(
                resize_fundus(cropped_image.convert("RGB"), self.image_size)
            )
            source_size = image.size

        mask = np.zeros((bounds[3] - bounds[1], bounds[2] - bounds[0]), dtype=np.uint8)
        for label_index, lesion_name in enumerate(LESION_LABELS, start=1):
            mask_path = self.label_root / lesion_name / f"{image_path.stem}.tif"
            if not mask_path.is_file():
                continue
            with Image.open(mask_path) as mask_image:
                if mask_image.size != source_size:
                    raise ValueError(
                        f"Mask size {mask_image.size} does not match image "
                        f"size {source_size}: {mask_path}"
                    )
                lesion_mask = np.asarray(mask_image.convert("L").crop(bounds))
            mask[(lesion_mask > 0) & (mask == 0)] = label_index

        mask_tensor = resize_mask(mask, self.image_size)
        return image_tensor, mask_tensor
