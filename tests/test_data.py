import numpy as np
from PIL import Image

from src.data import (
    SegmentationDataset,
    normalize_image,
    resize_fundus,
    resize_mask,
)


def test_resize_fundus_has_requested_shape():
    image = Image.new("RGB", (800, 600), "black")
    resized = resize_fundus(image, 512)
    assert resized.size == (512, 512)


def test_normalize_image_has_chw_shape():
    image = Image.new("RGB", (512, 512), "white")
    tensor = normalize_image(image)
    assert tuple(tensor.shape) == (3, 512, 512)


def test_resize_mask_preserves_integer_labels():
    mask = np.array([[0, 1], [2, 0]], dtype=np.uint8)
    resized = resize_mask(mask, 8)
    assert tuple(resized.shape) == (8, 8)
    assert set(resized.unique().tolist()) == {0, 1, 2}


def test_segmentation_dataset_reads_validation_label_directory(tmp_path):
    split_root = tmp_path / "valid"
    image_path = split_root / "image" / "sample.jpg"
    mask_path = split_root / "segmentation label" / "EX" / "sample.tif"
    image_path.parent.mkdir(parents=True)
    mask_path.parent.mkdir(parents=True)

    image = np.zeros((8, 8, 3), dtype=np.uint8)
    image[2:6, 2:6] = 100
    mask = np.zeros((8, 8), dtype=np.uint8)
    mask[3:5, 3:5] = 255
    Image.fromarray(image).save(image_path)
    Image.fromarray(mask).save(mask_path)

    dataset = SegmentationDataset(tmp_path, split="valid", image_size=8)
    image_tensor, mask_tensor = dataset[0]
    assert tuple(image_tensor.shape) == (3, 8, 8)
    assert tuple(mask_tensor.shape) == (8, 8)
    assert set(mask_tensor.unique().tolist()) == {0, 1}
