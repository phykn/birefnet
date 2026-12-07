import torch

from src.evaluate import compute_scores, count_confusion


def test_metrics():
    s = compute_scores(torch.tensor([[4, 1], [2, 3]]))
    assert s["class_0_iou"] == 4 / 7 and s["class_1_iou"] == 0.5
    assert s["miou"] == (4 / 7 + 0.5) / 2 and s["pixel_accuracy"] == 0.7
    assert s["class_0_true_area"] == 0.5 and s["class_0_pred_area"] == 0.6
    assert count_confusion(torch.tensor([0, 1]), torch.tensor([0, 255]), 2).sum() == 1
