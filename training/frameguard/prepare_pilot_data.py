"""
Open-licensed dataset manifest builder, local-staged CTC silver-label generator,
stratified identity sampler, and mandatory anti-leakage + shortcut audit for
PrismClean-FrameGuard v2.0 Pilot (Codex Round 2 P0/P1 hardened).
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
import numpy as np

from prismclean.frameguard.contract import TARGET_NAMES
from prismclean.frameguard.features import extract_physics_features
from training.frameguard.corruptions import synthesize_training_example
from training.frameguard.silver_labels import Wav2Vec2CTCAligner
from training.frameguard.splits import (
    assign_grouped_splits,
    filter_musan_librivox_speech,
    run_metadata_shortcut_audit,
    verify_zero_group_leakage,
)
from training.frameguard.train_pilot import _load_audio_pool, _read_wav_stereo

SILVER_CACHE_VERSION = "ctc_v1"


def _wav_duration_sec(path: str) -> float:
    try:
        import soundfile as sf

        info = sf.info(path)
        return float(info.frames) / max(1.0, float(info.samplerate))
    except Exception:
        import wave

        with wave.open(path, "rb") as w:
            return float(w.getnframes()) / max(1.0, float(w.getframerate()))


def _load_bad_ids(path: Optional[str]) -> Set[str]:
    if not path or not os.path.isfile(path):
        return set()
    bad: Set[str] = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            tok = line.strip().split()[0] if line.strip() else ""
            if tok:
                bad.add(os.path.splitext(os.path.basename(tok))[0])
    return bad


def stratified_round_robin_cap(
    records: Sequence[Dict[str, Any]],
    *,
    group_key: str,
    max_hours: float = 0.0,
    max_items: int = 0,
    seed: int = 2026,
) -> List[Dict[str, Any]]:
    """
    Deterministically sample round-robin across unique speakers/singers so capped
    pilot splits and evaluation suites maintain broad identity diversity rather
    than prefix-slicing a single sorted speaker directory!
    """
    if not records:
        return []
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for rec in records:
        grouped.setdefault(str(rec.get(group_key, "unknown")), []).append(dict(rec))

    rng = np.random.default_rng(seed)
    group_ids = sorted(grouped.keys())
    perm = rng.permutation(len(group_ids))
    ordered_groups = [group_ids[int(i)] for i in perm]
    for gid in ordered_groups:
        items = grouped[gid]
        items.sort(key=lambda r: str(r.get("id", "")))
        g_rng = np.random.default_rng(
            int.from_bytes(hashlib.sha256(f"{seed}:{gid}".encode()).digest()[:4], "big")
        )
        idx_p = g_rng.permutation(len(items))
        grouped[gid] = [items[int(i)] for i in idx_p]

    cursors = {gid: 0 for gid in ordered_groups}
    selected: List[Dict[str, Any]] = []
    tot_sec = 0.0

    while True:
        added_any = False
        for gid in ordered_groups:
            c = cursors[gid]
            if c >= len(grouped[gid]):
                continue
            item = grouped[gid][c]
            cursors[gid] = c + 1
            dur = float(item.get("duration_sec", 0.0))
            if max_hours > 0.0 and selected and (tot_sec + dur) / 3600.0 > max_hours:
                return selected
            selected.append(item)
            tot_sec += dur
            added_any = True
            if max_items > 0 and len(selected) >= max_items:
                return selected
        if not added_any:
            break
    return selected


def scan_libritts_r(
    root_dir: str,
    *,
    split_tag: Optional[str] = None,
    max_hours: float = 0.0,
    bad_ids: Optional[Set[str]] = None,
    min_sec: float = 1.5,
    max_sec: float = 15.0,
    seed: int = 2026,
) -> List[Dict[str, Any]]:
    """
    Scan LibriTTS-R ({speaker}/{chapter}/{speaker}_{chapter}_{utt}.wav) and
    apply speaker-stratified round-robin capping when `max_hours > 0`.
    """
    bad = bad_ids or set()
    wavs = sorted(glob.glob(os.path.join(root_dir, "**", "*.wav"), recursive=True))
    records: List[Dict[str, Any]] = []

    for wp in wavs:
        stem = os.path.splitext(os.path.basename(wp))[0]
        if stem in bad:
            continue
        parts = stem.split("_")
        if len(parts) < 3:
            continue
        speaker_id = parts[0]
        book_id = f"{parts[0]}_{parts[1]}"
        try:
            dur = _wav_duration_sec(wp)
        except Exception:
            continue
        if dur < min_sec or dur > max_sec:
            continue

        txt_path = os.path.join(os.path.dirname(wp), f"{stem}.normalized.txt")
        transcript = ""
        if os.path.isfile(txt_path):
            transcript = Path(txt_path).read_text(encoding="utf-8", errors="ignore").strip()

        rec: Dict[str, Any] = {
            "id": stem,
            "path": os.path.abspath(wp),
            "corpus": "libritts_r",
            "speaker_id": speaker_id,
            "book_id": book_id,
            "duration_sec": round(dur, 3),
            "transcript": transcript,
        }
        if split_tag:
            rec["split"] = split_tag
        records.append(rec)

    if max_hours > 0.0:
        records = stratified_round_robin_cap(records, group_key="speaker_id", max_hours=max_hours, seed=seed)
    return records


def scan_musan(musan_root: str) -> Tuple[List[Dict[str, Any]], int]:
    """
    Scan MUSAN noise & music directories, strictly dropping LibriVox speech.
    Preserves per-track grouping (`top:subdir:stem`) so distinct MUSAN tracks
    like `music-fma-0000` and `music-fma-0001` are NOT collapsed into one group.
    """
    all_wavs = sorted(glob.glob(os.path.join(musan_root, "**", "*.wav"), recursive=True))
    safe_wavs, excluded = filter_musan_librivox_speech(all_wavs)
    records: List[Dict[str, Any]] = []
    for wp in safe_wavs:
        rel = os.path.relpath(wp, musan_root).replace("\\", "/")
        top = rel.split("/")[0].lower()
        if top not in ("noise", "music"):
            continue
        stem = os.path.splitext(os.path.basename(wp))[0]
        source_id = f"{top}:{os.path.dirname(rel)}:{stem}"
        records.append(
            {
                "id": f"musan_{top}_{stem}",
                "path": os.path.abspath(wp),
                "kind": top,
                "noise_source_id": source_id,
            }
        )
    return records, len(excluded)


def scan_vocalset(vocalset_root: str, seed: int = 2026) -> List[Dict[str, Any]]:
    """Scan untouched VocalSet singing clips ordered round-robin across singers."""
    wavs = sorted(glob.glob(os.path.join(vocalset_root, "**", "*.wav"), recursive=True))
    records: List[Dict[str, Any]] = []
    for wp in wavs:
        rel = os.path.relpath(wp, vocalset_root).replace("\\", "/")
        parts = rel.split("/")
        singer_id = "unknown_singer"
        for p in parts:
            if re.match(r"^(female|male)\d+$", p.lower()):
                singer_id = p.lower()
                break
        stem = os.path.splitext(os.path.basename(wp))[0]
        try:
            dur = _wav_duration_sec(wp)
        except Exception:
            continue
        if dur < 1.0 or dur > 20.0:
            continue
        records.append(
            {
                "id": f"vocalset_{singer_id}_{stem}",
                "path": os.path.abspath(wp),
                "corpus": "vocalset",
                "singer_id": singer_id,
                "technique": parts[-2] if len(parts) >= 2 else "unknown",
                "duration_sec": round(dur, 3),
                "split": "e2_singing_ood",
            }
        )
    return stratified_round_robin_cap(records, group_key="singer_id", seed=seed)


def _write_jsonl(path: str, rows: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _atomic_save_npz(path: str, **arrays: Any) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp_base = path + ".tmp"
    # np.savez_compressed appends .npz if missing
    np.savez_compressed(tmp_base, **arrays)
    tmp_file = tmp_base + ".npz"
    os.replace(tmp_file, path)


def run_pilot_shortcut_check(
    vocal_rows: List[Dict[str, Any]],
    aux_rows: List[Dict[str, Any]],
    *,
    n_samples: int = 160,
    seed: int = 2026,
    max_allowed_auc: float = 0.65,
) -> Dict[str, Any]:
    """
    Generate `n_samples` pilot examples using the EXACT same 24 kHz resampled
    `_load_audio_pool` loader as training (fixing the 16->24 kHz pitch/speed
    mismatch!) and verify that nuisance metadata cannot predict defect labels
    above `max_allowed_auc`.
    """
    rng = np.random.default_rng(seed)
    pool_n = _load_audio_pool(
        [r["path"] for r in aux_rows if r.get("kind") == "noise"],
        max_items=40,
        seed=seed,
    )
    pool_i = _load_audio_pool(
        [r["path"] for r in aux_rows if r.get("kind") in ("music", "interference")],
        max_items=40,
        seed=seed + 1,
    )

    chosen = [
        vocal_rows[int(i)]
        for i in rng.choice(len(vocal_rows), size=min(n_samples, len(vocal_rows)), replace=False)
    ]
    nuisance_rows: List[List[float]] = []
    clip_labels: Dict[str, List[int]] = {name: [] for name in TARGET_NAMES[1:]}

    for row in chosen:
        st, sr = _read_wav_stereo(row["path"])
        sample = synthesize_training_example(
            st,
            sr,
            rng=rng,
            noise_pool=pool_n,
            interference_pool=pool_i,
            recipe_split="train",
        )
        feats = extract_physics_features(sample.stereo, sample.sr, normalized=False)
        nuisance_rows.append(
            [
                float(np.median(feats[:, 17])),
                float(np.median(feats[:, 1])),
                float(np.median(feats[:, 3])),
                float(np.mean(feats[:, 4])),
            ]
        )
        for idx, name in enumerate(TARGET_NAMES[1:], start=1):
            clip_labels[name].append(1 if float(np.mean(sample.targets[:, idx])) >= 0.08 else 0)

    X_nuis = np.array(nuisance_rows, dtype=np.float64)
    bw_rms_audit = run_metadata_shortcut_audit(
        X_nuis[:, :2],
        {k: np.array(v, dtype=np.int32) for k, v in clip_labels.items()},
        max_allowed_auc=max_allowed_auc,
        seed=seed,
    )
    non_stereo_audit = run_metadata_shortcut_audit(
        X_nuis,
        {k: np.array(v, dtype=np.int32) for k, v in clip_labels.items() if k != "interference"},
        max_allowed_auc=max_allowed_auc,
        seed=seed,
    )
    return {
        "passed": bool(bw_rms_audit.passed and non_stereo_audit.passed),
        "bw_and_loudness_audit": {
            "passed": bw_rms_audit.passed,
            "worst_auc": bw_rms_audit.worst_auc,
            "worst_target": bw_rms_audit.worst_target,
            "per_target_auc": bw_rms_audit.per_target_auc,
            "insufficient_support_targets": list(bw_rms_audit.insufficient_support_targets),
        },
        "full_nuisance_non_stereo_audit": {
            "passed": non_stereo_audit.passed,
            "worst_auc": non_stereo_audit.worst_auc,
            "worst_target": non_stereo_audit.worst_target,
            "per_target_auc": non_stereo_audit.per_target_auc,
            "insufficient_support_targets": list(non_stereo_audit.insufficient_support_targets),
        },
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Build leakage-free FrameGuard v2.0 pilot manifests")
    p.add_argument("--libritts-train", required=True, help="Path to LibriTTS-R train-clean-100 root")
    p.add_argument("--libritts-dev", default=None, help="Optional LibriTTS-R dev-clean root (val split)")
    p.add_argument("--libritts-test", default=None, help="Optional LibriTTS-R test-clean root (test split)")
    p.add_argument("--bad-restoration-list", default=None, help="Optional LibriTTS-R failed restoration list")
    p.add_argument("--musan-root", default=None, help="Optional MUSAN root directory")
    p.add_argument("--vocalset-root", default=None, help="Optional VocalSet root directory")
    p.add_argument("--max-train-hours", type=float, default=10.0)
    p.add_argument("--max-val-hours", type=float, default=1.5)
    p.add_argument("--max-test-hours", type=float, default=1.5)
    p.add_argument("--out-dir", required=True, help="Fast local SSD directory to write manifests & local silver cache")
    p.add_argument("--silver-drive-dir", default=None, help="Optional Google Drive mirror for CTC silver cache")
    p.add_argument("--precompute-ctc-silver", action="store_true")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--max-shortcut-auc", type=float, default=0.65)
    args = p.parse_args()

    bad_ids = _load_bad_ids(args.bad_restoration_list)
    os.makedirs(args.out_dir, exist_ok=True)

    # 1. Build speaker-disjoint LibriTTS-R splits (stratified across speakers!)
    if args.libritts_dev and args.libritts_test:
        tr = scan_libritts_r(args.libritts_train, split_tag="train", max_hours=args.max_train_hours, bad_ids=bad_ids, seed=args.seed)
        va = scan_libritts_r(args.libritts_dev, split_tag="val", max_hours=args.max_val_hours, bad_ids=bad_ids, seed=args.seed + 1)
        te = scan_libritts_r(args.libritts_test, split_tag="test", max_hours=args.max_test_hours, bad_ids=bad_ids, seed=args.seed + 2)
        vocal_splits = {"train": tr, "val": va, "test": te}
    else:
        all_v = scan_libritts_r(
            args.libritts_train,
            max_hours=args.max_train_hours + args.max_val_hours + args.max_test_hours,
            bad_ids=bad_ids,
            seed=args.seed,
        )
        vocal_splits = assign_grouped_splits(all_v, group_key="speaker_id", ratios=(0.80, 0.10, 0.10), seed=args.seed)

    vocal_leak_report = verify_zero_group_leakage(vocal_splits, ["speaker_id", "book_id", "id"])
    vocal_rows = vocal_splits["train"] + vocal_splits["val"] + vocal_splits["test"]

    # 2. Local-staged atomic CTC silver labels (training reads fast local SSD, never Drive!)
    ctc_aligned_count = 0
    if args.precompute_ctc_silver:
        local_silver = os.path.join(args.out_dir, f"silver_{SILVER_CACHE_VERSION}")
        os.makedirs(local_silver, exist_ok=True)
        if args.silver_drive_dir:
            os.makedirs(args.silver_drive_dir, exist_ok=True)
        aligner = Wav2Vec2CTCAligner(device=args.device)
        for idx, row in enumerate(vocal_rows):
            key = f"{SILVER_CACHE_VERSION}_{row['id']}.npz"
            local_npz = os.path.join(local_silver, key)
            drive_npz = os.path.join(args.silver_drive_dir, key) if args.silver_drive_dir else None

            if not os.path.isfile(local_npz) and drive_npz and os.path.isfile(drive_npz):
                shutil.copy2(drive_npz, local_npz)

            if not os.path.isfile(local_npz):
                st, sr = _read_wav_stereo(row["path"])
                sil = aligner.align(st, sr, row.get("transcript", ""))
                _atomic_save_npz(
                    local_npz,
                    y_vocal=sil.y_vocal,
                    m_vocal=sil.m_vocal,
                    source=sil.source,
                    onset_frame=sil.onset_frame,
                    offset_frame_exclusive=sil.offset_frame_exclusive,
                )
                if drive_npz:
                    tmp_d = drive_npz + ".tmp"
                    shutil.copy2(local_npz, tmp_d)
                    os.replace(tmp_d, drive_npz)

            row["silver_npz"] = os.path.abspath(local_npz)
            ctc_aligned_count += 1
            if (idx + 1) % 250 == 0:
                print(f"[Silver CTC] Aligned {idx + 1}/{len(vocal_rows)} utterances...")

    _write_jsonl(os.path.join(args.out_dir, "manifest_vocals.jsonl"), vocal_rows)

    # 3. MUSAN per-kind (noise AND music independently!) source-disjoint splits
    aux_rows: List[Dict[str, Any]] = []
    musan_excluded = 0
    aux_per_split_kind: Dict[str, Dict[str, int]] = {}
    aux_leak_report: Dict[str, Any] = {"ok": True, "skipped": True}
    if args.musan_root and os.path.isdir(args.musan_root):
        raw_aux, musan_excluded = scan_musan(args.musan_root)
        combined_splits: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
        for kind_name in ("noise", "music"):
            sub = [r for r in raw_aux if r["kind"] == kind_name]
            k_splits = assign_grouped_splits(sub, group_key="noise_source_id", ratios=(0.75, 0.125, 0.125), seed=args.seed)
            for sname in ("train", "val", "test"):
                combined_splits[sname].extend(k_splits[sname])
                aux_per_split_kind.setdefault(sname, {})[kind_name] = len(k_splits[sname])
                if len(sub) >= 3 and len(k_splits[sname]) == 0:
                    raise RuntimeError(f"MUSAN kind={kind_name!r} has 0 files in split={sname!r}!")
        aux_leak_report = verify_zero_group_leakage(combined_splits, ["noise_source_id", "id"])
        aux_rows = combined_splits["train"] + combined_splits["val"] + combined_splits["test"]
        _write_jsonl(os.path.join(args.out_dir, "manifest_aux.jsonl"), aux_rows)

    # 4. VocalSet untouched OOD Suite E2 (singer-stratified!)
    vocalset_rows: List[Dict[str, Any]] = []
    vocalset_singers = 0
    if args.vocalset_root and os.path.isdir(args.vocalset_root):
        vocalset_rows = scan_vocalset(args.vocalset_root, seed=args.seed)
        vocalset_singers = len({r["singer_id"] for r in vocalset_rows})
        _write_jsonl(os.path.join(args.out_dir, "manifest_vocalset.jsonl"), vocalset_rows)

    # 5. Mandatory Metadata Shortcut Audit (reusing exact 24 kHz resampled pool!)
    shortcut_report = run_pilot_shortcut_check(
        vocal_splits["train"],
        [r for r in aux_rows if r.get("split") == "train"],
        n_samples=min(160, len(vocal_splits["train"])),
        seed=args.seed,
        max_allowed_auc=args.max_shortcut_auc,
    )

    audit = {
        "vocal_counts": {k: len(v) for k, v in vocal_splits.items()},
        "vocal_unique_speakers": {k: len({r["speaker_id"] for r in v}) for k, v in vocal_splits.items()},
        "vocal_hours": {k: round(sum(r["duration_sec"] for r in v) / 3600.0, 2) for k, v in vocal_splits.items()},
        "ctc_silver_aligned": ctc_aligned_count,
        "musan_aux_count": len(aux_rows),
        "musan_per_split_kind": aux_per_split_kind,
        "musan_librivox_excluded": musan_excluded,
        "vocalset_e2_count": len(vocalset_rows),
        "vocalset_e2_unique_singers": vocalset_singers,
        "vocal_leakage_audit": vocal_leak_report,
        "aux_leakage_audit": aux_leak_report,
        "shortcut_audit": shortcut_report,
    }
    report_path = os.path.join(args.out_dir, "data_audit_report.json")
    Path(report_path).write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2))
    if not shortcut_report["passed"]:
        raise RuntimeError(
            f"SHORTCUT AUDIT FAILED (worst AUC > {args.max_shortcut_auc} or insufficient support): {shortcut_report}"
        )


if __name__ == "__main__":
    main()
