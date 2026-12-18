#!/usr/bin/env python3
"""
Single-process-per-arm batch inference runner for Plachtaa/seed-vc (Phase 3).

Loads Seed-VC models ONCE per arm via upstream `inference.load_models(args)` instead of
spawning 96 separate subprocesses, seeds Python/NumPy/Torch identically per source utterance
across arms, validates every generated WAV (single fresh output, finite, non-empty,
non-silent), and writes canonical PCM16 WAVs via soundfile.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import shutil
import sys
import tempfile
from typing import Optional, Sequence

import numpy as np


def _seed_all(seed: int) -> None:
    import torch  # type: ignore[import-not-found]

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _patch_torchaudio_save_if_needed() -> None:
    """Ensure torchaudio.save succeeds via soundfile if TorchCodec save fails in torchaudio >= 2.9."""
    import soundfile as sf  # type: ignore[import-not-found]
    import torch  # type: ignore[import-not-found]
    import torchaudio  # type: ignore[import-not-found]

    with tempfile.TemporaryDirectory() as td:
        probe_wav = os.path.join(td, "probe.wav")
        try:
            torchaudio.save(probe_wav, torch.zeros((1, 1600), dtype=torch.float32), 16000)
            return
        except Exception:
            pass

    def _sf_save(uri, src, sample_rate, *args, **kwargs):
        arr = src.detach().cpu().float().numpy()
        if arr.ndim == 2:
            arr = arr.T
        sf.write(os.fspath(uri), arr, int(sample_rate), subtype="PCM_16")

    torchaudio.save = _sf_save  # type: ignore[assignment]


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run single-process Seed-VC inference for one Phase 3 arm.")
    parser.add_argument("--seed-vc-repo", required=True, help="Path to cloned Plachtaa/seed-vc repository")
    parser.add_argument("--benchmark", required=True, help="Path to benchmark_manifest.json")
    parser.add_argument("--out-dir", required=True, help="Output directory for converted <src_stem>.wav files")
    parser.add_argument("--checkpoint", default=None, help="Path to validated ft_model.pth (omit for zero_shot)")
    parser.add_argument("--config", default=None, help="Config YAML path relative to seed-vc repo (required with --checkpoint)")
    parser.add_argument("--diffusion-steps", type=int, default=25)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on number of eval sources (for smoke test)")
    args = parser.parse_args(argv)

    repo_dir = os.path.abspath(args.seed_vc_repo)
    out_dir = os.path.abspath(args.out_dir)
    if args.checkpoint is not None:
        ckpt_path = os.path.abspath(args.checkpoint)
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(f"Validated Seed-VC checkpoint missing: {ckpt_path}")
        if not args.config:
            raise ValueError("--config is required when --checkpoint is specified")
    else:
        ckpt_path = None

    with open(args.benchmark, "r", encoding="utf-8") as f:
        bench = json.load(f)
    vc_prompt = os.path.abspath(bench["vc_prompt"]["path"])
    sources = list(bench["eval_sources"])
    if args.limit > 0:
        sources = sources[: args.limit]
    if not sources:
        raise RuntimeError("No eval_sources found in benchmark manifest.")

    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    import soundfile as sf  # type: ignore[import-not-found]

    _patch_torchaudio_save_if_needed()

    os.chdir(repo_dir)
    if repo_dir not in sys.path:
        sys.path.insert(0, repo_dir)
    import inference  # type: ignore[import-not-found]

    base_ns = argparse.Namespace(
        source=os.path.abspath(sources[0]["path"]),
        target=vc_prompt,
        output=out_dir,
        diffusion_steps=int(args.diffusion_steps),
        length_adjust=1.0,
        inference_cfg_rate=0.7,
        f0_condition=False,
        auto_f0_adjust=False,
        semi_tone_shift=0,
        checkpoint=ckpt_path,
        config=args.config if ckpt_path is not None else None,
        fp16=True,
    )
    print(f"[batch-infer] Loading Seed-VC models once (checkpoint={ckpt_path or 'zero_shot'})...", flush=True)
    cached_models = inference.load_models(base_ns)
    inference.load_models = lambda _a: cached_models

    for idx, src in enumerate(sources):
        src_path = os.path.abspath(src["path"])
        stem = os.path.splitext(src["filename"])[0]
        final_wav = os.path.join(out_dir, f"{stem}.wav")
        with tempfile.TemporaryDirectory(prefix=f"seedvc_infer_{idx:02d}_") as tmp_dir:
            _seed_all(int(args.seed) + idx)
            utt_ns = argparse.Namespace(**vars(base_ns))
            utt_ns.source = src_path
            utt_ns.output = tmp_dir
            inference.main(utt_ns)

            wavs = sorted(glob.glob(os.path.join(tmp_dir, "*.wav")))
            if len(wavs) != 1:
                raise RuntimeError(
                    f"Expected exactly 1 fresh output WAV for {stem}, got {len(wavs)}: {wavs}"
                )
            y, sr = sf.read(wavs[0], dtype="float32", always_2d=True)
            mono = np.mean(y, axis=1)
            if mono.size == 0 or not np.isfinite(mono).all():
                raise RuntimeError(f"Non-finite or empty inference audio for {stem}")
            rms = float(np.sqrt(np.mean(mono.astype(np.float64) ** 2)))
            if rms < 1e-5:
                raise RuntimeError(f"Near-silent inference audio for {stem} (rms={rms:.2e})")
            sf.write(final_wav, np.clip(mono, -1.0, 1.0), int(sr), subtype="PCM_16")
            print(
                f"  [{idx + 1}/{len(sources)}] {stem}.wav ({len(mono)/float(sr):.2f}s @ {sr}Hz, rms={rms:.4f})",
                flush=True,
            )

    print(f"[batch-infer] Complete: {len(sources)} validated WAVs written to {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
