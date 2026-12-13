from typing import Iterable

import numpy as np
import torch
from sklearn.metrics import cohen_kappa_score, f1_score


def quadratic_weighted_kappa(
    y_true: Iterable[int],
    y_pred: Iterable[int],
    num_classes: int = 5,
) -> float:
    true = np.asarray(list(y_true), dtype=np.int64)
    pred = np.asarray(list(y_pred), dtype=np.int64)
    return float(cohen_kappa_score(true, pred, weights="quadratic", labels=np.arange(num_classes)))


def macro_f1(
    y_true: Iterable[int],
    y_pred: Iterable[int],
    num_classes: int = 5,
) -> float:
    return float(
        f1_score(
            list(y_true),
            list(y_pred),
            labels=np.arange(num_classes),
            average="macro",
            zero_division=0,
        )
    )


def segmentation_confusion(
    y_true: torch.Tensor,
    y_pred: torch.Tensor,
    num_classes: int,
) -> np.ndarray:
    true = y_true.detach().cpu().view(-1).numpy()
    pred = y_pred.detach().cpu().view(-1).numpy()
    valid = (true >= 0) & (true < num_classes)
    return np.bincount(
        true[valid] * num_classes + pred[valid],
        minlength=num_classes * num_classes,
    ).reshape(num_classes, num_classes)


def dice_score(
    y_true: torch.Tensor,
    y_pred: torch.Tensor,
    num_classes: int,
    exclude_background: bool = True,
) -> float:
    confusion = segmentation_confusion(y_true, y_pred, num_classes)
    dice = []
    start = 1 if exclude_background else 0
    for class_index in range(start, num_classes):
        true_positive = confusion[class_index, class_index]
        false_positive = confusion[:, class_index].sum() - true_positive
        false_negative = confusion[class_index, :].sum() - true_positive
        denominator = 2 * true_positive + false_positive + false_negative
        dice.append(1.0 if denominator == 0 else 2 * true_positive / denominator)
    return float(np.mean(dice)) if dice else 0.0


def iou_score(
    y_true: torch.Tensor,
    y_pred: torch.Tensor,
    num_classes: int,
    exclude_background: bool = True,
) -> float:
    confusion = segmentation_confusion(y_true, y_pred, num_classes)
    iou = []
    start = 1 if exclude_background else 0
    for class_index in range(start, num_classes):
        true_positive = confusion[class_index, class_index]
        false_positive = confusion[:, class_index].sum() - true_positive
        false_negative = confusion[class_index, :].sum() - true_positive
        denominator = true_positive + false_positive + false_negative
        iou.append(1.0 if denominator == 0 else true_positive / denominator)
    return float(np.mean(iou)) if iou else 0.0
