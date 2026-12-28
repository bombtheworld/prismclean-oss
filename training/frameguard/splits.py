"""
Grouped anti-leakage splitting, overlap auditing, and metadata shortcut audit
for PrismClean-FrameGuard v2.0.

Key guarantees:
1. Splits happen STRICTLY BEFORE generating any derived crops, corruptions, or
   separated mixtures, grouped by entity ID (speaker_id / singer_id / book_id /
   noise_source_id / separator_family_id).
2. Explicit LibriVox / MUSAN-speech overlap guard prevents hidden LibriTTS speaker
   leakage when using MUSAN speech as interference.
3. Mandatory Shortcut Audit: fits a lightweight pure-NumPy L2 logistic probe using
   ONLY nuisance metadata (effective bandwidth, loudness, stereo width, L/R corr).
   Fails loudly if nuisance shortcuts alone achieve ROC-AUC > max_shortcut_auc.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Set, Tuple
import hashlib
import math
import numpy as np


def _stable_group_bucket(group_id: str, seed: int = 2026) -> float:
    """Deterministic hash in [0, 1) independent of Python's PYTHONHASHSEED."""
    h = hashlib.sha256(f"{seed}:{group_id}".encode("utf-8")).digest()
    val = int.from_bytes(h[:8], "big")
    return val / float(1 << 64)


def assign_grouped_splits(
    records: Sequence[Mapping[str, Any]],
    *,
    group_key: str,
    ratios: Tuple[float, float, float] = (0.80, 0.10, 0.10),
    seed: int = 2026,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Deterministically partition records into ('train', 'val', 'test') with zero
    overlap across `group_key`. Guarantees non-empty val/test when >= 3 unique
    groups exist.
    """
    r_tr, r_va, r_te = ratios
    if not (r_tr > 0 and r_va >= 0 and r_te >= 0 and abs((r_tr + r_va + r_te) - 1.0) < 1e-6):
        raise ValueError(f"ratios must sum to 1.0 with train > 0, got {ratios}")

    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for rec in records:
        gid = str(rec[group_key])
        grouped.setdefault(gid, []).append(dict(rec))

    ordered_groups = sorted(
        grouped.keys(), key=lambda g: (_stable_group_bucket(g, seed=seed), g)
    )
    n_g = len(ordered_groups)
    n_te = int(round(n_g * r_te))
    n_va = int(round(n_g * r_va))
    if n_g >= 3:
        if r_te > 0 and n_te == 0:
            n_te = 1
        if r_va > 0 and n_va == 0:
            n_va = 1
    n_tr = max(1, n_g - n_va - n_te) if n_g > 0 else 0
    if n_tr + n_va + n_te > n_g:
        n_va = max(0, n_g - n_tr - n_te)

    test_groups = set(ordered_groups[:n_te])
    val_groups = set(ordered_groups[n_te : n_te + n_va])
    train_groups = set(ordered_groups[n_te + n_va :])

    out: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for gid in ordered_groups:
        if gid in test_groups:
            split = "test"
        elif gid in val_groups:
            split = "val"
        else:
            split = "train"
        for item in grouped[gid]:
            item["split"] = split
            out[split].append(item)
    return out


def verify_zero_group_leakage(
    splits: Mapping[str, Sequence[Mapping[str, Any]]],
    group_keys: Sequence[str],
) -> Dict[str, Any]:
    """
    Assert that no value for any key in `group_keys` appears in more than one split
    (ignoring None or empty string values). Raises ValueError on leakage.
    """
    report: Dict[str, Any] = {"ok": True, "checked_keys": list(group_keys), "counts": {}}
    split_names = list(splits.keys())
    for key in group_keys:
        per_split: Dict[str, Set[str]] = {}
        for sname in split_names:
            vals = {
                str(r[key]).strip()
                for r in splits[sname]
                if key in r and r[key] is not None and str(r[key]).strip() != ""
            }
            per_split[sname] = vals
        report["counts"][key] = {s: len(v) for s, v in per_split.items()}

        for i in range(len(split_names)):
            for j in range(i + 1, len(split_names)):
                s1, s2 = split_names[i], split_names[j]
                overlap = per_split[s1] & per_split[s2]
                if overlap:
                    sample_ids = sorted(overlap)[:5]
                    raise ValueError(
                        f"Data leakage detected for key={key!r} between {s1!r} and {s2!r}: "
                        f"{len(overlap)} overlapping IDs (e.g. {sample_ids})"
                    )
    return report


def filter_musan_librivox_speech(musan_paths: Iterable[str]) -> Tuple[List[str], List[str]]:
    """
    Separate MUSAN speech files originating from LibriVox (potential speaker/book
    overlap with LibriTTS-R) from non-LibriVox files.
    Returns (safe_paths, excluded_librivox_paths).
    """
    safe: List[str] = []
    excluded: List[str] = []
    for p in musan_paths:
        low = p.lower().replace("\\", "/")
        if "/speech/librivox/" in low or "speech-librivox" in low:
            excluded.append(p)
        else:
            safe.append(p)
    return safe, excluded


def _compute_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact pure-NumPy Mann-Whitney U ROC-AUC with average rank for ties."""
    yt = np.asarray(y_true, dtype=np.int32)
    ys = np.asarray(y_score, dtype=np.float64)
    pos = yt == 1
    neg = yt == 0
    n_pos = int(np.sum(pos))
    n_neg = int(np.sum(neg))
    if n_pos == 0 or n_neg == 0:
        return 0.5

    order = np.argsort(ys, kind="mergesort")
    sorted_scores = ys[order]
    ranks = np.empty(len(ys), dtype=np.float64)
    i = 0
    n = len(ys)
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j

    sum_pos_ranks = float(np.sum(ranks[pos]))
    u = sum_pos_ranks - n_pos * (n_pos + 1) / 2.0
    return float(np.clip(u / float(n_pos * n_neg), 0.0, 1.0))


def _fit_logistic_probe(
    X_train: np.ndarray,
    y_train: np.ndarray,
    *,
    l2: float = 1.0,
    lr: float = 0.15,
    steps: int = 250,
) -> Tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Fit a standardized pure-NumPy L2-regularized logistic regression classifier."""
    X = np.asarray(X_train, dtype=np.float64)
    y = np.asarray(y_train, dtype=np.float64)
    mu = np.mean(X, axis=0)
    sd = np.std(X, axis=0)
    sd = np.where(sd > 1e-6, sd, 1.0)
    Xn = (X - mu) / sd

    d = Xn.shape[1]
    w = np.zeros(d, dtype=np.float64)
    b = 0.0
    n = max(1, len(y))
    for _ in range(steps):
        z = np.clip(Xn @ w + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        err = p - y
        grad_w = (Xn.T @ err) / n + (l2 / n) * w
        grad_b = float(np.mean(err))
        w -= lr * grad_w
        b -= lr * grad_b
    return w, b, mu, sd


@dataclass(frozen=True)
class ShortcutAuditResult:
    passed: bool
    max_allowed_auc: float
    worst_auc: float
    worst_target: str
    per_target_auc: Dict[str, Optional[float]]
    insufficient_support_targets: Tuple[str, ...] = ()


def run_metadata_shortcut_audit(
    nuisance_features: np.ndarray,
    binary_targets: Mapping[str, np.ndarray],
    *,
    max_allowed_auc: float = 0.65,
    seed: int = 2026,
) -> ShortcutAuditResult:
    """
    Train a trivial L2 logistic probe on nuisance metadata ONLY (e.g. sample rate,
    effective bandwidth, loudness, mono-vs-stereo flag) using a 70/30 held-out split.
    If nuisance metadata alone can predict any defect with ROC-AUC > max_allowed_auc,
    or if any target lacks sufficient positive/negative support to be audited, the
    audit fails loudly rather than silently returning AUC=0.5.
    """
    X = np.asarray(nuisance_features, dtype=np.float64)
    n = len(X)
    if n < 20:
        raise ValueError(f"Need at least 20 samples for shortcut audit, got {n}")

    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    split_idx = int(round(0.7 * n))
    tr_idx, te_idx = perm[:split_idx], perm[split_idx:]

    per_target_auc: Dict[str, Optional[float]] = {}
    insufficient: List[str] = []
    worst_auc = 0.0
    worst_target = ""

    for name, y_raw in binary_targets.items():
        y = np.asarray(y_raw, dtype=np.int32)
        if len(y) != n:
            raise ValueError(f"Target {name!r} length {len(y)} != features length {n}")
        if (
            np.sum(y[tr_idx] == 1) < 2
            or np.sum(y[tr_idx] == 0) < 2
            or np.sum(y[te_idx] == 1) < 1
            or np.sum(y[te_idx] == 0) < 1
        ):
            per_target_auc[name] = None
            insufficient.append(name)
            continue
        w, b, mu, sd = _fit_logistic_probe(X[tr_idx], y[tr_idx])
        scores = ((X[te_idx] - mu) / sd) @ w + b
        auc = _compute_roc_auc(y[te_idx], scores)
        per_target_auc[name] = round(float(auc), 4)
        if auc > worst_auc:
            worst_auc = float(auc)
            worst_target = name

    passed = (len(insufficient) == 0) and (len(per_target_auc) > 0) and (worst_auc <= max_allowed_auc)
    return ShortcutAuditResult(
        passed=bool(passed),
        max_allowed_auc=float(max_allowed_auc),
        worst_auc=round(float(worst_auc), 4),
        worst_target=worst_target,
        per_target_auc=per_target_auc,
        insufficient_support_targets=tuple(insufficient),
    )
