"""
EER 等评测指标 (ASVspoof 惯例).

score 约定: 高 = bonafide, 低 = spoof
target  = bonafide 分数
nontarget = spoof 分数
"""

import numpy as np


def compute_eer(target_scores: np.ndarray, nontarget_scores: np.ndarray):
    """
    返回 (eer, threshold).
    target = bonafide 分数, nontarget = spoof 分数.
    若任一为空, 返回 (np.nan, np.nan).
    """
    target_scores = np.asarray(target_scores, dtype=np.float64).reshape(-1)
    nontarget_scores = np.asarray(nontarget_scores, dtype=np.float64).reshape(-1)
    if not np.isfinite(target_scores).all() or not np.isfinite(nontarget_scores).all():
        raise ValueError("EER scores must be finite; invalid scores must be reported explicitly")
    if len(target_scores) == 0 or len(nontarget_scores) == 0:
        return float("nan"), float("nan")

    all_scores = np.concatenate([target_scores, nontarget_scores])
    sorted_scores = np.sort(all_scores)
    n_target = len(target_scores)
    n_nontarget = len(nontarget_scores)

    # threshold 取所有 score 的中间值, 加 ±inf 边界
    thresholds = np.concatenate(
        [[-np.inf], (sorted_scores[:-1] + sorted_scores[1:]) / 2, [np.inf]]
    )

    # 在每个 threshold 处:
    #   FAR = #(nontarget >= thr) / n_nontarget   (把 spoof 误判为 bonafide)
    #   FRR = #(target < thr) / n_target          (把 bonafide 误判为 spoof)
    # 用 searchsorted 加速
    sorted_target = np.sort(target_scores)
    sorted_nontarget = np.sort(nontarget_scores)

    frr = np.searchsorted(sorted_target, thresholds, side="left") / n_target
    far = (
        n_nontarget - np.searchsorted(sorted_nontarget, thresholds, side="left")
    ) / n_nontarget

    diff = far - frr
    # 找到 diff 变号的位置 (EER 附近)
    idx = np.where(np.diff(np.sign(diff)) != 0)[0]
    if len(idx) == 0:
        # 单调情况, 取最小 |diff|
        i = np.argmin(np.abs(diff))
        eer = (far[i] + frr[i]) / 2
        return float(eer), float(thresholds[i])

    i = idx[0]
    # 线性插值
    x0, x1 = thresholds[i], thresholds[i + 1]
    d0, d1 = diff[i], diff[i + 1]
    # Preserve the original finite-threshold calculation. At infinite boundary
    # thresholds, interpolate rates directly to avoid inf/inf for tied scores.
    weight = 0.0 if d1 == d0 else float(d0 / (d0 - d1))
    if np.isfinite(x0) and np.isfinite(x1) and x0 != x1:
        t = x0 if d1 == d0 else x0 - d0 * (x1 - x0) / (d1 - d0)
        far_at_t = far[i] + (far[i + 1] - far[i]) * (t - x0) / (x1 - x0 + 1e-12)
        frr_at_t = frr[i] + (frr[i + 1] - frr[i]) * (t - x0) / (x1 - x0 + 1e-12)
    else:
        far_at_t = far[i] + weight * (far[i + 1] - far[i])
        frr_at_t = frr[i] + weight * (frr[i + 1] - frr[i])
        if not np.isfinite(x0):
            x0 = np.nextafter(sorted_scores[0], -np.inf)
        if not np.isfinite(x1):
            x1 = np.nextafter(sorted_scores[-1], np.inf)
        t = x0 + weight * (x1 - x0)
    eer = (far_at_t + frr_at_t) / 2
    return float(eer), float(t)


def compute_accuracy(scores: np.ndarray, labels: np.ndarray, threshold: float = 0.0):
    """
    label 约定: 0 = bonafide, 1 = spoof.
    score > threshold 判为 bonafide (label=0).
    """
    if len(scores) == 0:
        return float("nan")
    pred = (scores <= threshold).astype(np.int64)  # <=thr 视为 spoof
    return float((pred == labels).mean())
