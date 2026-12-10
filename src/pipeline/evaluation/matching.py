"""Mask assignment and GT identity validation shared by reconstruction methods."""
import numpy as np
from scipy.optimize import linear_sum_assignment


def match_instances(pred, truth, prediction_ids, foreground_ids):
    """Maximum-IoU one-to-one assignment, including zero-IoU pairs.

    Match min(prediction count, visible GT count) objects; no foreground-ratio
    filter, IoU threshold or dummy/unmatched columns.
    """
    pred, truth = np.asarray(pred), np.asarray(truth)
    if pred.shape != truth.shape:
        raise ValueError("prediction and GT mask shapes differ")
    prediction_ids, foreground_ids = sorted(set(prediction_ids)), sorted(set(foreground_ids))
    ious = np.zeros((len(prediction_ids), len(foreground_ids)))
    for i, pid in enumerate(prediction_ids):
        p = pred == pid
        for j, gid in enumerate(foreground_ids):
            g = truth == gid
            union = np.count_nonzero(p | g)
            ious[i, j] = np.count_nonzero(p & g) / union if union else 0.0
    rows, cols = linear_sum_assignment(-ious)
    return [dict(prediction_id=int(prediction_ids[i]), mask_id=int(foreground_ids[j]),
                 mask_iou=float(ious[i, j])) for i, j in zip(rows, cols)]


def validate_object_records(records, objects):
    """Every exported object has one unique, correct GT identity; subsets are OK."""
    identities = {int(obj.mask_id): str(obj.object_id) for obj in objects}
    seen = set()
    for record in records:
        mask_id = int(record["mask_id"])
        if mask_id in seen:
            raise ValueError(f"duplicate exported GT mask_id: {mask_id}")
        if identities.get(mask_id) != str(record["object_id"]):
            raise ValueError(f"exported object has no matching GT identity: {record}")
        seen.add(mask_id)
