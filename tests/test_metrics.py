import torch

from src.metrics import dice_score, iou_score, macro_f1, quadratic_weighted_kappa


def test_quadratic_weighted_kappa_prefect_predictions():
    y_true = [0, 1, 2, 3, 4]
    assert quadratic_weighted_kappa(y_true, y_true) == 1.0


def test_macro_f1_prefect_predictions():
    y_true = [0, 1, 2, 3, 4]
    assert macro_f1(y_true, y_true) == 1.0


def test_dice_and_iou_exclude_background():
    y_true = torch.tensor([[[0, 1], [1, 2]]])
    y_pred = torch.tensor([[[0, 1], [1, 2]]])
    assert dice_score(y_true, y_pred, num_classes=3) == 1.0
    assert iou_score(y_true, y_pred, num_classes=3) == 1.0
