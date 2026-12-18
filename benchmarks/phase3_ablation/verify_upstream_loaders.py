#!/usr/bin/env python3
"""
Phase 3 Upstream Loader Runtime Verification (Google Colab GPU / PyTorch env).

Closes Phase 2 Sign-Off Gate 4 by feeding PrismClean's exported datasets directly
into the REAL upstream codebases of:
  1. Plachtaa/seed-vc  -> data/ft_dataset.py (FT_Dataset)
     * Verifies exact discovered file set == exported files AND disables random
       fallback substitution during __getitem__ so broken files can never hide.
  2. RVC-Project/Retrieval-based-Voice-Conversion-WebUI -> preprocess.py
     * Uses a guaranteed-fresh empty experiment dir AND verifies per-input-file
       output coverage (every exported index 0..N-1 produces matching WAVs in
       BOTH 0_gt_wavs/ and 1_16k_wavs/ with zero errors in preprocess.log).
  3. SWivid/F5-TTS     -> src/f5_tts/train/datasets/prepare_csv_wavs.py
     * Only transfers full-utterance transcripts when ALL extracted slices (kept
       AND quarantined) for a source file equal strictly 1 (preventing partial
       fragment alignment corruption).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from typing import Any, Dict, List, Optional, Sequence

from prismclean.core.review import load_and_validate_manifest, resolve_effective_decisions
from prismclean.exporters import F5TTSExporter, RVCExporter, SeedVCExporter


def _git_head_sha(repo_dir: str) -> Optional[str]:
    try:
        res = subprocess.run(
            ["git", "-C", repo_dir, "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip()
    except Exception:
        return None


def _build_strict_slice_transcripts(
    benchmark_manifest_path: str,
    prismclean_run_path: str,
    out_tx_json: str,
) -> Dict[str, Any]:
    """
    Build a strict 1-to-1 slice transcript map for F5-TTS verification.
    Groups ALL extracted slices (kept + quarantined) by source filename. Only assigns
    the full-utterance transcript when a source file produced strictly 1 extracted
    slice total (never assigning a whole-sentence transcript to a surviving fragment
    of a split utterance!).
    """
    with open(benchmark_manifest_path, "r", encoding="utf-8") as f:
        bench = json.load(f)
    src_tx = {item["filename"]: item["transcript"] for item in bench["dirty_raw"]}

    pc_manifest = load_and_validate_manifest(prismclean_run_path)
    decisions, _ = resolve_effective_decisions(pc_manifest, use_overrides=True)

    total_by_src: Dict[str, List[Any]] = defaultdict(list)
    for d in decisions:
        total_by_src[d.record.get("source", "")].append(d)

    tx_map: Dict[str, str] = {}
    split_kept_sources: List[str] = []
    for src, all_decs in total_by_src.items():
        kept_decs = [d for d in all_decs if d.effective_status == "keep"]
        if not kept_decs:
            continue
        if len(all_decs) == 1 and src in src_tx:
            tx_map[kept_decs[0].record_id] = src_tx[src]
        else:
            # Source was split into >=2 slices (even if only 1 survived quarantine!)
            split_kept_sources.append(src)

    with open(out_tx_json, "w", encoding="utf-8") as f:
        json.dump(tx_map, f, ensure_ascii=False, indent=2)
    return {
        "transcripts_json": out_tx_json,
        "mapped_slices": len(tx_map),
        "split_kept_sources": sorted(split_kept_sources),
    }


def verify_seed_vc(
    prismclean_run: str,
    export_dir: str,
    seed_vc_repo: str,
    *,
    target_sr: int = 22050,
) -> Dict[str, Any]:
    rcpt = SeedVCExporter(target_sr=target_sr, clean_target=True).export(prismclean_run, export_dir)
    dataset_dir = rcpt["dataset_dir"]
    expected_paths = sorted(os.path.realpath(it["path"]) for it in rcpt["exported"])
    expected = len(expected_paths)

    # Probe patches random.randint / np.random.randint to FAIL FAST if FT_Dataset attempts
    # silent random fallback substitution on any broken/out-of-range WAV!
    probe = """
import json, os, random, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
from data.ft_dataset import FT_Dataset

expected_paths = json.loads(sys.argv[4])
ds = FT_Dataset(
    data_path=sys.argv[2],
    spect_params={'n_fft': 1024, 'win_length': 1024, 'hop_length': 256, 'n_mels': 80, 'fmin': 0, 'fmax': None},
    sr=int(sys.argv[3]),
    batch_size=2,
)
cand_attrs = ('data_paths', 'data_list', 'wav_paths', 'audio_paths', 'file_list', 'files')
raw_paths = None
attr_used = None
for attr in cand_attrs:
    val = getattr(ds, attr, None)
    if isinstance(val, (list, tuple)) and len(val) > 0:
        raw_paths = val
        attr_used = attr
        break
if raw_paths is None:
    for k, v in vars(ds).items():
        if isinstance(v, (list, tuple)) and v and all(isinstance(x, (str, os.PathLike)) for x in v):
            raw_paths = v
            attr_used = k
            break
if raw_paths is None:
    raise RuntimeError(f"Could not locate discovered path list on FT_Dataset (attrs={sorted(vars(ds).keys())}, len={len(ds)})")
discovered = sorted(os.path.realpath(os.fspath(p)) for p in raw_paths)
if discovered != expected_paths:
    raise RuntimeError(f"Discovered paths mismatch via {attr_used!r}: got {len(discovered)}, expected {len(expected_paths)}")

def _forbid_fallback(*args, **kwargs):
    raise RuntimeError("FT_Dataset attempted silent random fallback retry during __getitem__!")

random.randint = _forbid_fallback
np.random.randint = _forbid_fallback

loaded = 0
for i in range(len(ds)):
    item = ds[i]
    if item is None:
        raise RuntimeError(f"FT_Dataset returned None at index {i}")
    loaded += 1

print(json.dumps({'dataset_len': len(ds), 'discovered_attr': attr_used, 'discovered_exact_match': True, 'loaded_without_retry': loaded}))
"""
    res = subprocess.run(
        [sys.executable, "-c", probe, seed_vc_repo, dataset_dir, str(target_sr), json.dumps(expected_paths)],
        capture_output=True,
        text=True,
    )
    parsed = {}
    if res.returncode == 0 and res.stdout.strip():
        parsed = json.loads(res.stdout.strip().splitlines()[-1])

    passed = (
        res.returncode == 0
        and parsed.get("discovered_exact_match") is True
        and parsed.get("loaded_without_retry") == expected
    )
    return {
        "framework": "seed-vc",
        "repository": "https://github.com/Plachtaa/seed-vc",
        "commit_sha": _git_head_sha(seed_vc_repo),
        "loader": "data/ft_dataset.py (FT_Dataset, fallback retry disabled)",
        "target_sr": target_sr,
        "exported_count": expected,
        "ingested_result": parsed,
        "returncode": res.returncode,
        "stderr_tail": res.stderr.strip()[-1000:],
        "passed": passed,
    }


def _find_rvc_log_errors(lines: Sequence[str]) -> List[str]:
    """
    Detect real errors/failures in RVC preprocess output while ignoring harmless
    zero-error summary counters like 'Success: 9 | Failed: 0'.
    """
    errors: List[str] = []
    for ln in lines:
        low = ln.lower()
        low = re.sub(r"\b(?:failed|errors?)\s*:\s*0\b", "", low)
        if re.search(r"traceback|\bfailed\b|\b\w*error\b|\bexception\b", low):
            errors.append(ln.strip())
    return errors


def _check_rvc_per_input_coverage(
    work_exp_dir: str,
    expected_inputs: int,
    extra_output_lines: Sequence[str] = (),
) -> Dict[str, Any]:
    """
    Verify RVC preprocess.py produced >=1 non-empty WAV in BOTH 0_gt_wavs/ and 1_16k_wavs/
    for EVERY input index 0..expected_inputs-1 (defeating false passes where one input
    fails while another produces multiple chunks).
    """
    gt_dir = os.path.join(work_exp_dir, "0_gt_wavs")
    wav16_dir = os.path.join(work_exp_dir, "1_16k_wavs")
    gt_wavs = sorted(f for f in os.listdir(gt_dir) if f.endswith(".wav")) if os.path.isdir(gt_dir) else []
    w16_wavs = sorted(f for f in os.listdir(wav16_dir) if f.endswith(".wav")) if os.path.isdir(wav16_dir) else []

    gt_indices = set()
    for fn in gt_wavs:
        stem = os.path.splitext(fn)[0]
        prefix = stem.split("_", 1)[0]
        if prefix.isdigit() and os.path.getsize(os.path.join(gt_dir, fn)) > 44:
            gt_indices.add(int(prefix))

    w16_indices = set()
    for fn in w16_wavs:
        stem = os.path.splitext(fn)[0]
        prefix = stem.split("_", 1)[0]
        if prefix.isdigit() and os.path.getsize(os.path.join(wav16_dir, fn)) > 44:
            w16_indices.add(int(prefix))

    expected_set = set(range(expected_inputs))
    missing_gt = sorted(expected_set - gt_indices)
    missing_16k = sorted(expected_set - w16_indices)

    log_path = os.path.join(work_exp_dir, "preprocess.log")
    scan_lines: List[str] = []
    if os.path.isfile(log_path):
        with open(log_path, "r", encoding="utf-8", errors="replace") as f:
            scan_lines.extend(f.readlines())
    scan_lines.extend(extra_output_lines)
    log_errors = _find_rvc_log_errors(scan_lines)

    all_covered = (
        expected_inputs > 0
        and not missing_gt
        and not missing_16k
        and set(gt_wavs) == set(w16_wavs)
        and not log_errors
    )
    return {
        "produced_0_gt_wavs": len(gt_wavs),
        "produced_1_16k_wavs": len(w16_wavs),
        "covered_input_indices": len(gt_indices),
        "missing_gt_input_indices": missing_gt,
        "missing_16k_input_indices": missing_16k,
        "preprocess_log_errors": log_errors[:10],
        "all_inputs_covered": all_covered,
    }


def verify_rvc(
    prismclean_run: str,
    export_dir: str,
    rvc_repo: str,
    work_exp_dir: str,
    *,
    target_sr: int = 40000,
) -> Dict[str, Any]:
    rcpt = RVCExporter(target_sr=target_sr, clean_target=True).export(prismclean_run, export_dir)
    trainset_dir = rcpt["trainset_dir"]
    expected = rcpt["counts"]["exported"]

    # Always wipe work_exp_dir so stale WAVs from earlier runs can never mask failures
    if os.path.exists(work_exp_dir):
        shutil.rmtree(work_exp_dir)
    os.makedirs(work_exp_dir, exist_ok=True)

    script = os.path.join(rvc_repo, "infer", "modules", "train", "preprocess.py")
    if os.path.isfile(script):
        module_name = "infer.modules.train.preprocess"
    else:
        script = os.path.join(rvc_repo, "train", "preprocess.py")
        module_name = "train.preprocess"

    # Invoke via `-m` from rvc_repo root so `rvc/train/train.py` does not shadow package `train`
    cmd = [sys.executable, "-m", module_name, trainset_dir, str(target_sr), "2", work_exp_dir, "False", "3.0"]
    env = os.environ.copy()
    env["PYTHONPATH"] = rvc_repo + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    res = subprocess.run(cmd, cwd=rvc_repo, env=env, capture_output=True, text=True)

    extra_lines = (res.stdout + "\n" + res.stderr).splitlines()
    cov = _check_rvc_per_input_coverage(work_exp_dir, expected, extra_output_lines=extra_lines)
    passed = res.returncode == 0 and cov["all_inputs_covered"]
    return {
        "framework": "rvc",
        "repository": "https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI",
        "commit_sha": _git_head_sha(rvc_repo),
        "loader": os.path.relpath(script, rvc_repo),
        "target_sr": target_sr,
        "command": cmd,
        "exported_count": expected,
        **cov,
        "returncode": res.returncode,
        "stderr_tail": res.stderr.strip()[-1000:],
        "passed": passed,
    }


def verify_f5_tts(
    benchmark_manifest: str,
    prismclean_run: str,
    export_dir: str,
    f5_repo: str,
    work_out_dir: str,
) -> Dict[str, Any]:
    if os.path.exists(work_out_dir):
        shutil.rmtree(work_out_dir)
    os.makedirs(work_out_dir, exist_ok=True)
    tx_json = os.path.join(work_out_dir, "slice_transcripts.json")
    tx_info = _build_strict_slice_transcripts(benchmark_manifest, prismclean_run, tx_json)
    if tx_info["split_kept_sources"]:
        return {
            "framework": "f5-tts",
            "passed": False,
            "error": (
                "One or more kept benchmark utterances were split into multiple slices "
                "(including slices later quarantined); refusing to attach full-utterance "
                "transcripts to partial fragments. Re-run with --max-slice 12.0."
            ),
            "split_kept_sources": tx_info["split_kept_sources"],
        }

    rcpt = F5TTSExporter(
        target_sr=24000,
        transcripts_path=tx_json,
        clean_target=True,
    ).export(prismclean_run, export_dir)
    expected = rcpt["counts"]["exported"]
    metadata_csv = rcpt["metadata_csv"]
    prep_out = os.path.join(work_out_dir, "prepared_f5")

    script = os.path.join(f5_repo, "src", "f5_tts", "train", "datasets", "prepare_csv_wavs.py")
    cmd = [sys.executable, script, metadata_csv, prep_out]
    res = subprocess.run(cmd, cwd=f5_repo, capture_output=True, text=True)

    dur_json = os.path.join(prep_out, "duration.json")
    raw_arrow = os.path.join(prep_out, "raw.arrow")
    vocab_txt = os.path.join(prep_out, "vocab.txt")
    ingested_count = None
    if os.path.isfile(dur_json):
        with open(dur_json, "r", encoding="utf-8") as f:
            ddata = json.load(f)
        if isinstance(ddata, dict) and isinstance(ddata.get("duration"), list):
            ingested_count = len(ddata["duration"])

    passed = (
        res.returncode == 0
        and os.path.isfile(raw_arrow)
        and os.path.isfile(vocab_txt)
        and ingested_count == expected
    )
    return {
        "framework": "f5-tts",
        "repository": "https://github.com/SWivid/F5-TTS",
        "commit_sha": _git_head_sha(f5_repo),
        "loader": "src/f5_tts/train/datasets/prepare_csv_wavs.py",
        "target_sr": 24000,
        "command": cmd,
        "exported_count": expected,
        "ingested_duration_entries": ingested_count,
        "artifacts_present": {
            "raw.arrow": os.path.isfile(raw_arrow),
            "duration.json": os.path.isfile(dur_json),
            "vocab.txt": os.path.isfile(vocab_txt),
        },
        "returncode": res.returncode,
        "stderr_tail": res.stderr.strip()[-1000:],
        "passed": passed,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Verify PrismClean exporters against real upstream repos on Colab.")
    parser.add_argument("--benchmark", required=True, help="Path to benchmark_manifest.json")
    parser.add_argument("--run", required=True, help="Path to PrismClean run directory")
    parser.add_argument("--work-dir", required=True, help="Working directory for exports & upstream outputs")
    parser.add_argument("--seed-vc-repo", default=None, help="Path to cloned Plachtaa/seed-vc repo")
    parser.add_argument("--rvc-repo", default=None, help="Path to cloned RVC-Project repo")
    parser.add_argument("--f5-repo", default=None, help="Path to cloned SWivid/F5-TTS repo")
    parser.add_argument("--out", required=True, help="Path to write upstream_verification_report.json")
    args = parser.parse_args(argv)

    os.makedirs(args.work_dir, exist_ok=True)
    torch_ver = None
    try:
        import torch  # type: ignore[import-not-found]
        torch_ver = torch.__version__
    except ImportError:
        pass

    results: List[Dict[str, Any]] = []
    if args.seed_vc_repo:
        results.append(
            verify_seed_vc(args.run, os.path.join(args.work_dir, "export_seed_vc"), args.seed_vc_repo)
        )
    if args.rvc_repo:
        results.append(
            verify_rvc(
                args.run,
                os.path.join(args.work_dir, "export_rvc"),
                args.rvc_repo,
                os.path.join(args.work_dir, "rvc_exp"),
            )
        )
    if args.f5_repo:
        results.append(
            verify_f5_tts(
                args.benchmark,
                args.run,
                os.path.join(args.work_dir, "export_f5_tts"),
                args.f5_repo,
                os.path.join(args.work_dir, "f5_work"),
            )
        )

    report = {
        "verified_at": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch_ver,
        },
        "results": results,
        "all_passed": bool(results) and all(r.get("passed") for r in results),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
        f.write("\n")

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
