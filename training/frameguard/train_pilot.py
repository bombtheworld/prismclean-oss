"""
Resumable Colab Pro L4 Pilot Trainer for PrismClean-FrameGuard v2.0.

Key engineering guardrails (Codex Round 2 P0/P1 hardened):
1. Module-scope Dataset & deterministic `ResumableBatchSampler` (pickle-safe under
   spawn/fork; mid-epoch checkpoints resume from the EXACT next batch without
   replaying shuffled epochs or desyncing the LR scheduler).
2. Strict CPU checkpoint loading (`map_location='cpu'`) with separate CPU & CUDA
   RNG restoration (`P0-2`), config/manifest SHA-256 validation (`P0-3`), compact
   trainable-only weights when WavLM is frozen (~6 MB vs ~380 MB), Drive SHA-256
   verification, and automatic fallback to `previous_good.json`.
3. True fresh-model + fresh-optimizer interrupt/resume parity test inside
   `--smoke-only` (3 steps -> save -> brand-new model/optimizer/scheduler -> step 4
   exact parity vs uninterrupted step 4, plus 35-step memorization loss-drop gate).
4. Memory-bounded noise/music pool loader (`max_clip_sec=15.0` per clip) and
   step-based CU projection (`sec_per_step * len(train_loader) * epochs * 1.15`).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple
import numpy as np

from prismclean.frameguard.contract import (
    CANONICAL_FPS,
    PHYSICS_SR,
    TARGET_NAMES,
    WAVLM_CONV_RF,
    WAVLM_CONV_STRIDE,
)
from training.frameguard.corruptions import synthesize_training_example
from training.frameguard.metrics import evaluate_multitask_frames
from training.frameguard.models import (
    MODEL_MODES,
    build_frameguard_model,
    masked_multilabel_bce_loss,
    prepare_dual_stream_inputs,
)
from training.frameguard.silver_labels import SilverActivityLabels


def _read_wav_stereo(path: str) -> Tuple[np.ndarray, int]:
    """Read WAV via soundfile first (supports float32/24-bit), falling back to stdlib wave."""
    try:
        import soundfile as sf

        data, sr = sf.read(path, dtype="float32", always_2d=True)
        if data.shape[1] == 1:
            data = np.repeat(data, 2, axis=1)
        return np.ascontiguousarray(data[:, :2], dtype=np.float32), int(sr)
    except ImportError:
        import wave

        with wave.open(path, "rb") as w:
            nch = w.getnchannels()
            sr = w.getframerate()
            sw = w.getsampwidth()
            raw = w.readframes(w.getnframes())
        if sw == 2:
            pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        elif sw == 4:
            pcm = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
        else:
            raise ValueError(f"Unsupported WAV width {sw} for {path}")
        if nch == 1:
            return np.stack([pcm, pcm], axis=1), sr
        return np.ascontiguousarray(pcm.reshape(-1, nch)[:, :2], dtype=np.float32), sr


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_dict(d: Dict[str, Any]) -> str:
    blob = json.dumps(d, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_cached_silver_activity(npz_path: Optional[str]) -> Optional[SilverActivityLabels]:
    """Load and validate a cached silver activity .npz file."""
    if not npz_path or not os.path.isfile(npz_path):
        return None
    z = np.load(npz_path)
    y_v = z["y_vocal"].astype(np.float32)
    m_v = z["m_vocal"].astype(np.float32)
    if y_v.ndim != 1 or m_v.shape != y_v.shape:
        raise ValueError(f"Corrupt silver cache shape in {npz_path}: {y_v.shape} vs {m_v.shape}")
    return SilverActivityLabels(
        y_vocal=y_v,
        m_vocal=m_v,
        source=str(z["source"]) if "source" in z else "cached_silver",
        onset_frame=int(z["onset_frame"]),
        offset_frame_exclusive=int(z["offset_frame_exclusive"]),
    )


def _crop_or_pad_item(
    wav16_padded: np.ndarray,
    physics: np.ndarray,
    targets: np.ndarray,
    validity: np.ndarray,
    crop_frames: int,
    rng: np.random.Generator,
    deterministic: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Slice or right-pad a sample cleanly to exactly `crop_frames` canonical 50 Hz
    bins while preserving exact WavLM alignment:
      wav16 length = (crop_frames - 1) * 320 + 400
    """
    T = len(physics)
    req_w16 = (crop_frames - 1) * WAVLM_CONV_STRIDE + WAVLM_CONV_RF

    if T >= crop_frames:
        start_f = 0 if deterministic else int(rng.integers(0, T - crop_frames + 1))
        end_f = start_f + crop_frames
        w_start = start_f * WAVLM_CONV_STRIDE
        w_end = w_start + req_w16
        w_slice = wav16_padded[w_start:w_end]
        if len(w_slice) < req_w16:
            w_slice = np.pad(w_slice, (0, req_w16 - len(w_slice)), mode="constant")
        return (
            w_slice.astype(np.float32),
            physics[start_f:end_f].astype(np.float32),
            targets[start_f:end_f].astype(np.float32),
            validity[start_f:end_f].astype(np.float32),
        )

    pad_f = crop_frames - T
    phys_p = np.pad(physics, ((0, pad_f), (0, 0)), mode="constant").astype(np.float32)
    targ_p = np.pad(targets, ((0, pad_f), (0, 0)), mode="constant").astype(np.float32)
    val_p = np.pad(validity, ((0, pad_f), (0, 0)), mode="constant").astype(np.float32)
    if len(wav16_padded) < req_w16:
        w_p = np.pad(wav16_padded, (0, req_w16 - len(wav16_padded)), mode="constant").astype(np.float32)
    else:
        w_p = wav16_padded[:req_w16].astype(np.float32)
    return w_p, phys_p, targ_p, val_p


def _load_audio_pool(
    paths: List[str],
    max_items: int = 128,
    max_clip_sec: float = 15.0,
    seed: int = 2026,
) -> List[np.ndarray]:
    """
    Preload a RAM-bounded pool of 24 kHz stereo noise/interference excerpts.
    Capping each clip at `max_clip_sec` (default 15 s) bounds 128 clips to
    ~350 MB RAM instead of >4 GB for full-length MUSAN music tracks.
    """
    from prismclean.frameguard.features import linear_resample_stereo

    rng = np.random.default_rng(seed)
    pool: List[np.ndarray] = []
    max_samps_24k = int(round(max_clip_sec * PHYSICS_SR))
    for p in paths[:max_items]:
        if not os.path.isfile(p):
            continue
        try:
            st, sr = _read_wav_stereo(p)
            if len(st) < int(0.5 * sr):
                continue
            max_native = int(round(max_clip_sec * sr))
            if len(st) > max_native:
                start = int(rng.integers(0, len(st) - max_native + 1))
                st = st[start : start + max_native]
            res = linear_resample_stereo(st, sr, PHYSICS_SR)
            if len(res) > max_samps_24k:
                res = res[:max_samps_24k]
            pool.append(res)
        except Exception:
            continue
    return pool


class FrameGuardPilotDataset:
    """
    Module-scope Dataset (pickle-safe under both `spawn` and `fork` DataLoader
    workers). Deterministic per-(seed, epoch, idx) online synthesis guarantees
    exact reproducibility across checkpoint resumes.
    """

    def __init__(
        self,
        rows: List[Dict[str, Any]],
        split: str,
        noise_pool: List[np.ndarray],
        inter_pool: List[np.ndarray],
        crop_frames: int,
        seed: int = 2026,
    ):
        self.rows = rows
        self.split = split
        self.noise_pool = noise_pool
        self.inter_pool = inter_pool
        self.crop_frames = int(crop_frames)
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, ep: int) -> None:
        self.epoch = int(ep)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        ep_tag = self.epoch if self.split == "train" else 99991
        seed_val = (self.seed * 1000003 + ep_tag * 10007 + idx) & 0x7FFFFFFF
        rng = np.random.default_rng(seed_val)
        stereo, sr = _read_wav_stereo(row["path"])
        silver = load_cached_silver_activity(row.get("silver_npz"))

        sample = synthesize_training_example(
            stereo,
            sr,
            rng=rng,
            silver_activity=silver,
            noise_pool=self.noise_pool,
            interference_pool=self.inter_pool,
            recipe_split="val" if self.split != "train" else "train",
        )
        prep = prepare_dual_stream_inputs(sample.stereo, sample.sr, num_frames=len(sample.targets))
        return _crop_or_pad_item(
            prep["wav16_padded"],
            prep["physics"],
            sample.targets,
            sample.validity_mask,
            crop_frames=self.crop_frames,
            rng=rng,
            deterministic=(self.split != "train"),
        )


class ResumableBatchSampler:
    """
    Deterministic per-epoch batch sampler with exact `start_batch` cursor so a
    mid-epoch periodic checkpoint resumes from the EXACT next batch (zero epoch
    replay, zero scheduler drift).
    """

    def __init__(
        self,
        n_items: int,
        batch_size: int,
        *,
        seed: int,
        epoch: int,
        shuffle: bool = True,
        start_batch: int = 0,
    ):
        self.n_items = int(n_items)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.epoch = int(epoch)
        self.shuffle = bool(shuffle)
        self.start_batch = max(0, int(start_batch))

        indices = np.arange(self.n_items, dtype=np.int64)
        if self.shuffle:
            rng = np.random.default_rng((self.seed * 7919 + self.epoch * 104729) & 0x7FFFFFFF)
            rng.shuffle(indices)
        self.batches: List[List[int]] = [
            indices[i : i + self.batch_size].tolist()
            for i in range(0, self.n_items, self.batch_size)
        ]

    def __len__(self) -> int:
        return max(0, len(self.batches) - self.start_batch)

    def total_batches(self) -> int:
        return len(self.batches)

    def __iter__(self) -> Iterator[List[int]]:
        for b in self.batches[self.start_batch :]:
            yield b


def _extract_compact_model_state(model) -> Tuple[Dict[str, Any], bool]:
    """
    When WavLM backbone is frozen, save ONLY trainable parameters + non-WavLM
    buffers (~6 MB instead of ~380 MB) so Drive checkpoints sync 60x faster.
    """
    wavlm_frozen = getattr(model, "use_wavlm", False) and not any(
        p.requires_grad for p in model.wavlm.parameters()
    )
    full_sd = model.state_dict()
    if not wavlm_frozen:
        return full_sd, False
    compact = {k: v.detach().cpu() for k, v in full_sd.items() if not k.startswith("wavlm.")}
    return compact, True


def load_model_state_compat(model, ckpt: Dict[str, Any]) -> None:
    """Load either compact trainable-only checkpoint or full model_state cleanly."""
    sd = ckpt["model_state"]
    if ckpt.get("compact_trainable_only", False):
        missing, unexpected = model.load_state_dict(sd, strict=False)
        bad_missing = [k for k in missing if not k.startswith("wavlm.")]
        if bad_missing or unexpected:
            raise RuntimeError(
                f"Compact checkpoint key mismatch: missing={bad_missing[:5]}, unexpected={unexpected[:5]}"
            )
    else:
        model.load_state_dict(sd, strict=True)


def save_checkpoint_atomic(
    state: Dict[str, Any],
    local_dir: str,
    drive_dir: Optional[str],
    tag: str,
    *,
    is_best: bool = False,
    max_keep_periodic: int = 3,
) -> str:
    """
    Write checkpoint locally, verify torch.load + SHA-256, atomically mirror to
    Google Drive with verified SHA-256 match, maintain `previous_good.json`, and
    prune old periodic checkpoints to conserve Drive space.
    """
    import torch

    os.makedirs(local_dir, exist_ok=True)
    fname = f"ckpt_{tag}.pt"
    local_tmp = os.path.join(local_dir, f".tmp_{fname}")
    local_path = os.path.join(local_dir, fname)

    torch.save(state, local_tmp)
    _ = torch.load(local_tmp, map_location="cpu", weights_only=False)
    os.replace(local_tmp, local_path)
    ckpt_sha = _sha256_file(local_path)

    latest_meta = {
        "latest_file": fname,
        "sha256": ckpt_sha,
        "epoch": state["epoch"],
        "batch_cursor": state.get("batch_cursor", 0),
        "global_step": state["global_step"],
        "best_val_macro_f1": state.get("best_val_macro_f1", 0.0),
        "config_hash": state.get("config_hash"),
        "manifest_hash": state.get("manifest_hash"),
        "saved_at_unix": time.time(),
    }

    for target_dir, is_drive in ((local_dir, False), (drive_dir, True)):
        if not target_dir:
            continue
        os.makedirs(target_dir, exist_ok=True)
        dest_ckpt = os.path.join(target_dir, fname)
        if is_drive:
            dest_tmp = os.path.join(target_dir, f".tmp_{fname}")
            shutil.copy2(local_path, dest_tmp)
            if _sha256_file(dest_tmp) != ckpt_sha:
                os.unlink(dest_tmp)
                raise IOError(f"Drive checkpoint SHA-256 verification failed for {dest_ckpt}")
            os.replace(dest_tmp, dest_ckpt)

        if not is_best:
            latest_json = os.path.join(target_dir, "latest.json")
            prev_json = os.path.join(target_dir, "previous_good.json")
            if os.path.isfile(latest_json):
                shutil.copy2(latest_json, prev_json)
            tmp_json = os.path.join(target_dir, ".tmp_latest.json")
            with open(tmp_json, "w", encoding="utf-8") as f:
                json.dump(latest_meta, f, indent=2)
                f.write("\n")
            os.replace(tmp_json, latest_json)

            # Retention cap on periodic checkpoints (never delete *_best.pt)
            periodic = sorted(
                [
                    os.path.join(target_dir, x)
                    for x in os.listdir(target_dir)
                    if x.startswith("ckpt_") and x.endswith(".pt") and "_best" not in x
                ],
                key=lambda p: os.path.getmtime(p),
            )
            protected = {dest_ckpt}
            for ptr in (latest_json, prev_json):
                if os.path.isfile(ptr):
                    try:
                        m = json.loads(Path(ptr).read_text(encoding="utf-8"))
                        protected.add(os.path.join(target_dir, m["latest_file"]))
                    except Exception:
                        pass
            while len(periodic) > max_keep_periodic:
                victim = periodic.pop(0)
                if victim not in protected and os.path.isfile(victim):
                    try:
                        os.unlink(victim)
                    except OSError:
                        pass

    return local_path


def find_latest_checkpoint(local_dir: str, drive_dir: Optional[str]) -> Optional[str]:
    """
    Locate most recent SHA-256-verified checkpoint across Drive and local dirs,
    automatically falling back to `previous_good.json` if `latest.json` is damaged.
    """
    candidates: List[Tuple[float, str, Optional[str]]] = []
    for d in (drive_dir, local_dir):
        if not d:
            continue
        for ptr_name in ("latest.json", "previous_good.json"):
            ptr = os.path.join(d, ptr_name)
            if not os.path.isfile(ptr):
                continue
            try:
                meta = json.loads(Path(ptr).read_text(encoding="utf-8"))
                p = os.path.join(d, meta["latest_file"])
                if os.path.isfile(p):
                    candidates.append((float(meta.get("saved_at_unix", 0.0)), p, meta.get("sha256")))
            except Exception:
                continue

    candidates.sort(key=lambda x: x[0], reverse=True)
    for _, path, expected_sha in candidates:
        if expected_sha and _sha256_file(path) != expected_sha:
            print(f"[Resume Warning] SHA-256 mismatch on {path}; falling back to previous_good...")
            continue
        return path
    return None


def _pack_rng_states(device_type: str) -> Dict[str, Any]:
    import torch

    out: Dict[str, Any] = {
        "py_rng": random.getstate(),
        "np_rng": np.random.get_state(),
        "torch_rng": torch.get_rng_state().cpu(),
    }
    if device_type == "cuda" and torch.cuda.is_available():
        out["cuda_rng_all"] = [s.cpu() for s in torch.cuda.get_rng_state_all()]
    return out


def _restore_rng_states(ckpt: Dict[str, Any], device_type: str) -> None:
    import torch

    if "py_rng" in ckpt:
        random.setstate(ckpt["py_rng"])
    if "np_rng" in ckpt:
        np.random.set_state(ckpt["np_rng"])
    if "torch_rng" in ckpt:
        # P0-2 fix: torch.set_rng_state strictly requires a CPU ByteTensor!
        torch.set_rng_state(ckpt["torch_rng"].detach().to(device="cpu", dtype=torch.uint8))
    if device_type == "cuda" and torch.cuda.is_available() and "cuda_rng_all" in ckpt:
        states = [s.detach().to(device="cpu", dtype=torch.uint8) for s in ckpt["cuda_rng_all"]]
        if len(states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(states)


def run_training(args: argparse.Namespace) -> Dict[str, Any]:
    import torch
    from torch.utils.data import DataLoader

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    use_bf16 = bool(args.bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported())

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    manifest_rows = _load_jsonl(args.manifest)
    manifest_hash = _sha256_file(args.manifest)

    train_rows = [r for r in manifest_rows if r.get("split") == "train"]
    val_rows = [r for r in manifest_rows if r.get("split") == "val"]
    if not train_rows or not val_rows:
        raise RuntimeError(
            f"Manifest must contain both 'train' and 'val' rows; got train={len(train_rows)}, val={len(val_rows)}"
        )

    noise_pool_train: List[np.ndarray] = []
    inter_pool_train: List[np.ndarray] = []
    noise_pool_val: List[np.ndarray] = []
    inter_pool_val: List[np.ndarray] = []
    if args.aux_manifest and os.path.isfile(args.aux_manifest):
        aux_rows = _load_jsonl(args.aux_manifest)
        noise_pool_train = _load_audio_pool(
            [r["path"] for r in aux_rows if r.get("split") == "train" and r.get("kind") == "noise"],
            max_items=args.max_pool_clips,
            seed=args.seed,
        )
        inter_pool_train = _load_audio_pool(
            [r["path"] for r in aux_rows if r.get("split") == "train" and r.get("kind") in ("music", "interference")],
            max_items=args.max_pool_clips,
            seed=args.seed + 1,
        )
        noise_pool_val = _load_audio_pool(
            [r["path"] for r in aux_rows if r.get("split") == "val" and r.get("kind") == "noise"],
            max_items=max(16, args.max_pool_clips // 4),
            seed=args.seed + 2,
        )
        inter_pool_val = _load_audio_pool(
            [r["path"] for r in aux_rows if r.get("split") == "val" and r.get("kind") in ("music", "interference")],
            max_items=max(16, args.max_pool_clips // 4),
            seed=args.seed + 3,
        )

    crop_frames = int(round(args.crop_sec * CANONICAL_FPS))
    train_ds = FrameGuardPilotDataset(train_rows, "train", noise_pool_train, inter_pool_train, crop_frames, args.seed)
    val_ds = FrameGuardPilotDataset(val_rows, "val", noise_pool_val, inter_pool_val, crop_frames, args.seed)

    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    def _make_model_and_optim():
        mdl = build_frameguard_model(
            mode=args.mode,
            wavlm_model_id=args.wavlm_model_id,
            hidden_dim=args.hidden_dim,
            num_blocks=args.num_blocks,
            dropout=args.dropout,
            unfreeze_top_k=args.unfreeze_top_k,
            use_dummy_wavlm=args.dummy_wavlm,
        ).to(device)
        t_params = [p for p in mdl.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(t_params, lr=args.lr, weight_decay=args.weight_decay)
        n_batches_ep = max(1, math.ceil(len(train_rows) / float(args.batch_size)))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(1, n_batches_ep * args.epochs), eta_min=args.lr * 0.05
        )
        return mdl, t_params, opt, sched

    model, trainable_params, optimizer, scheduler = _make_model_and_optim()
    param_summary = model.parameter_summary()
    pos_weight = torch.tensor([1.0, 4.0, 2.0, 3.0, 2.5], dtype=torch.float32, device=device)

    exp_config = {
        "mode": args.mode,
        "wavlm_model_id": args.wavlm_model_id,
        "hidden_dim": args.hidden_dim,
        "num_blocks": args.num_blocks,
        "crop_sec": args.crop_sec,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "epochs": args.epochs,
        "unfreeze_top_k": args.unfreeze_top_k,
        "seed": args.seed,
    }
    config_hash = _sha256_dict(exp_config)

    # --- P0-3 Hardened Smoke Gate: Fresh-model/optimizer 3-step interrupt/resume parity + 35-step overfit ---
    if args.smoke_only:
        print(f"[Smoke] Running true 3-step interrupt/resume optimizer parity + 35-step overfit ({args.mode}, device={device})...")
        sampler0 = ResumableBatchSampler(len(train_ds), args.batch_size, seed=args.seed, epoch=0, shuffle=True, start_batch=0)
        smoke_loader = DataLoader(train_ds, batch_sampler=sampler0, num_workers=0)
        batch_iter = iter(smoke_loader)
        fixed_batches = [next(batch_iter) for _ in range(min(4, len(sampler0)))]
        while len(fixed_batches) < 4:
            fixed_batches.append(fixed_batches[0])

        # Disable dropout strictly during exact step-4 resume parity comparison
        def _set_zero_dropout(m):
            for mod in m.modules():
                if isinstance(mod, torch.nn.Dropout):
                    mod.p = 0.0

        _set_zero_dropout(model)
        ref_init_sd = copy.deepcopy(model.state_dict())

        # Uninterrupted steps 1..3 -> snapshot checkpoint -> uninterrupted step 4
        model.train()
        for step_i in range(3):
            w16, phys, targ, val_m = [x.to(device) for x in fixed_batches[step_i]]
            optimizer.zero_grad(set_to_none=True)
            logits = model(w16, phys)
            loss = masked_multilabel_bce_loss(logits, targ, val_m, pos_weight=pos_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            scheduler.step()

        compact_sd, is_compact = _extract_compact_model_state(model)
        snap = {
            "model_state": compact_sd,
            "compact_trainable_only": is_compact,
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "epoch": 0,
            "batch_cursor": 3,
            "global_step": 3,
            "config_hash": config_hash,
            "manifest_hash": manifest_hash,
            "best_val_macro_f1": 0.0,
            **_pack_rng_states(device.type),
        }
        ckpt_path = save_checkpoint_atomic(snap, args.local_dir, args.drive_dir, tag="smoke_resume_test")

        # Uninterrupted step 4
        w4, p4, t4, m4 = [x.to(device) for x in fixed_batches[3]]
        optimizer.zero_grad(set_to_none=True)
        logits_unint = model(w4, p4)
        loss_unint = masked_multilabel_bce_loss(logits_unint, t4, m4, pos_weight=pos_weight)
        loss_unint.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        optimizer.step()
        scheduler.step()
        model.eval()
        with torch.no_grad():
            post4_unint = model(w4, p4).cpu().numpy()

        # Brand-new model + fresh optimizer + fresh scheduler loaded strictly from CPU checkpoint!
        model2, params2, opt2, sched2 = _make_model_and_optim()
        _set_zero_dropout(model2)
        loaded = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        assert loaded["config_hash"] == config_hash and loaded["manifest_hash"] == manifest_hash
        load_model_state_compat(model2, loaded)
        opt2.load_state_dict(loaded["optimizer_state"])
        sched2.load_state_dict(loaded["scheduler_state"])
        _restore_rng_states(loaded, device.type)

        model2.train()
        opt2.zero_grad(set_to_none=True)
        logits_res = model2(w4, p4)
        loss_res = masked_multilabel_bce_loss(logits_res, t4, m4, pos_weight=pos_weight)
        loss_res.backward()
        torch.nn.utils.clip_grad_norm_(params2, 1.0)
        opt2.step()
        sched2.step()
        model2.eval()
        with torch.no_grad():
            post4_res = model2(w4, p4).cpu().numpy()

        step4_loss_diff = abs(float(loss_unint.item()) - float(loss_res.item()))
        step4_post_logits_diff = float(np.max(np.abs(post4_unint - post4_res)))

        # 35-step memorization loss-drop check on batch 0
        model.load_state_dict(ref_init_sd)
        opt_mem = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
        w0, p0, t0, m0 = [x.to(device) for x in fixed_batches[0]]
        losses = []
        model.train()
        for step in range(35):
            opt_mem.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                lg = model(w0, p0)
                ls = masked_multilabel_bce_loss(lg, t0, m0, pos_weight=pos_weight)
            if not torch.isfinite(ls):
                raise RuntimeError(f"Smoke test failed: non-finite loss {ls.item()} at step {step}")
            ls.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt_mem.step()
            losses.append(float(ls.item()))

        drop_ratio = (losses[0] - losses[-1]) / max(losses[0], 1e-9)
        result = {
            "smoke_passed": bool(drop_ratio >= 0.25 and step4_loss_diff < 1e-4 and step4_post_logits_diff < 1e-4),
            "mode": args.mode,
            "param_summary": param_summary,
            "loss_start": round(losses[0], 5),
            "loss_end": round(losses[-1], 5),
            "loss_drop_ratio": round(drop_ratio, 4),
            "step4_resume_loss_diff": step4_loss_diff,
            "step4_resume_post_update_max_diff": step4_post_logits_diff,
            "compact_ckpt_bytes": os.path.getsize(ckpt_path),
            "batch_shape_logits": list(post4_res.shape),
        }
        print(json.dumps(result, indent=2))
        if not result["smoke_passed"]:
            raise RuntimeError(f"Smoke gate FAILED: {result}")
        return result

    # --- Resume from verified checkpoint (P0-2 & P0-3 hardened) ---
    start_epoch = 0
    resume_batch_cursor = 0
    global_step = 0
    best_val_macro_f1 = -1.0
    history: List[Dict[str, Any]] = []

    if args.resume != "none":
        ckpt_path = args.resume if os.path.isfile(args.resume) else find_latest_checkpoint(args.local_dir, args.drive_dir)
        if ckpt_path:
            print(f"[Resume] Loading verified CPU checkpoint from {ckpt_path}")
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            if ckpt.get("config_hash") != config_hash:
                raise RuntimeError(
                    f"Checkpoint config_hash mismatch ({ckpt.get('config_hash')} != {config_hash}). "
                    "Pass --resume none to start a new run with different hyperparameters."
                )
            if ckpt.get("manifest_hash") != manifest_hash:
                raise RuntimeError(
                    f"Checkpoint manifest_hash mismatch ({ckpt.get('manifest_hash')} != {manifest_hash}). "
                    "Refusing to resume on a modified dataset manifest!"
                )
            load_model_state_compat(model, ckpt)
            optimizer.load_state_dict(ckpt["optimizer_state"])
            scheduler.load_state_dict(ckpt["scheduler_state"])
            start_epoch = int(ckpt["epoch"])
            resume_batch_cursor = int(ckpt.get("batch_cursor", 0))
            global_step = int(ckpt["global_step"])
            best_val_macro_f1 = float(ckpt.get("best_val_macro_f1", -1.0))
            history = list(ckpt.get("history", []))
            _restore_rng_states(ckpt, device.type)
            print(f"[Resume] Restored epoch={start_epoch}, batch_cursor={resume_batch_cursor}, global_step={global_step}")

    def _evaluate_val() -> Dict[str, Any]:
        model.eval()
        all_t, all_p, all_m = [], [], []
        val_losses = []
        with torch.no_grad():
            for w16, phys, targ, val_m in val_loader:
                w16 = w16.to(device, non_blocking=True)
                phys = phys.to(device, non_blocking=True)
                targ = targ.to(device, non_blocking=True)
                val_m = val_m.to(device, non_blocking=True)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    logits = model(w16, phys)
                    vloss = masked_multilabel_bce_loss(logits, targ, val_m, pos_weight=pos_weight)
                val_losses.append(float(vloss.item()))
                probs = torch.sigmoid(logits.float()).cpu().numpy()
                all_p.append(probs.reshape(-1, len(TARGET_NAMES)))
                all_t.append(targ.cpu().numpy().reshape(-1, len(TARGET_NAMES)))
                all_m.append(val_m.cpu().numpy().reshape(-1, len(TARGET_NAMES)))

        yt = np.concatenate(all_t, axis=0)
        yp = np.concatenate(all_p, axis=0)
        ym = np.concatenate(all_m, axis=0)
        metrics = evaluate_multitask_frames(yt, yp, ym)
        metrics["val_loss"] = round(float(np.mean(val_losses)), 5) if val_losses else float("nan")
        return metrics

    def _pack_state(ep: int, batch_cursor: int, step: int, val_metrics: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        compact_sd, is_compact = _extract_compact_model_state(model)
        return {
            "model_state": compact_sd,
            "compact_trainable_only": is_compact,
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "epoch": ep,
            "batch_cursor": batch_cursor,
            "global_step": step,
            "best_val_macro_f1": best_val_macro_f1,
            "val_metrics": val_metrics,
            "history": history,
            "exp_config": exp_config,
            "config_hash": config_hash,
            "manifest_hash": manifest_hash,
            **_pack_rng_states(device.type),
        }

    # --- Training loop with exact cursor resume, real step-based profiling & periodic Drive checkpoints ---
    last_ckpt_time = time.time()
    prof_start_time = time.time()
    prof_steps = 0

    for ep in range(start_epoch, args.epochs):
        train_ds.set_epoch(ep)
        cur_start_batch = resume_batch_cursor if ep == start_epoch else 0
        sampler = ResumableBatchSampler(
            len(train_ds),
            args.batch_size,
            seed=args.seed,
            epoch=ep,
            shuffle=True,
            start_batch=cur_start_batch,
        )
        steps_per_epoch = sampler.total_batches()
        train_loader = DataLoader(
            train_ds,
            batch_sampler=sampler,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
        )

        model.train()
        ep_losses = []
        ep_t0 = time.time()

        for offset_idx, (w16, phys, targ, val_m) in enumerate(train_loader):
            batch_cursor_next = cur_start_batch + offset_idx + 1
            w16 = w16.to(device, non_blocking=True)
            phys = phys.to(device, non_blocking=True)
            targ = targ.to(device, non_blocking=True)
            val_m = val_m.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(w16, phys)
                loss = masked_multilabel_bce_loss(logits, targ, val_m, pos_weight=pos_weight)

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at epoch {ep} step {global_step}")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            scheduler.step()

            global_step += 1
            prof_steps += 1
            ep_losses.append(float(loss.item()))

            if args.profile_steps > 0 and prof_steps >= args.profile_steps:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                wall = max(1e-6, time.time() - prof_start_time)
                sec_per_step = wall / float(prof_steps)
                # Real step-based projection: sec/step * actual steps/epoch * epochs * 1.15 (val + ckpt overhead)
                proj_hrs = (sec_per_step * steps_per_epoch * args.epochs * 1.15) / 3600.0
                peak_vram_mb = (
                    float(torch.cuda.max_memory_allocated(device)) / (1024 ** 2)
                    if device.type == "cuda"
                    else 0.0
                )
                prof_report = {
                    "mode": args.mode,
                    "steps_profiled": prof_steps,
                    "steps_per_epoch": steps_per_epoch,
                    "epochs_planned": args.epochs,
                    "wall_sec": round(wall, 2),
                    "sec_per_step": round(sec_per_step, 4),
                    "peak_vram_mb": round(peak_vram_mb, 1),
                    "projected_run_hours_incl_15pct_overhead": round(proj_hrs, 2),
                    "projected_run_cu_at_2_73": round(proj_hrs * 2.73, 2),
                }
                print("[Profile]", json.dumps(prof_report, indent=2))
                return prof_report

            if (time.time() - last_ckpt_time) >= (args.ckpt_every_minutes * 60.0):
                save_checkpoint_atomic(
                    _pack_state(ep, batch_cursor_next, global_step),
                    args.local_dir,
                    args.drive_dir,
                    tag=f"{args.mode}_ep{ep}_step{global_step}",
                )
                last_ckpt_time = time.time()
                print(f"[Checkpoint] Periodic save at epoch={ep} batch={batch_cursor_next}/{steps_per_epoch} step={global_step}")

        resume_batch_cursor = 0
        val_metrics = _evaluate_val()
        ep_wall = time.time() - ep_t0
        macro_f1 = float(val_metrics.get("defect_macro_f1", 0.0))
        if math.isnan(macro_f1):
            macro_f1 = 0.0

        ep_record = {
            "epoch": ep,
            "global_step": global_step,
            "train_loss": round(float(np.mean(ep_losses)), 5) if ep_losses else float("nan"),
            "val_loss": val_metrics["val_loss"],
            "val_defect_macro_f1": macro_f1,
            "val_defect_macro_ap": val_metrics.get("defect_macro_ap"),
            "val_vocal_activity_f1": val_metrics.get("vocal_activity_f1"),
            "epoch_wall_sec": round(ep_wall, 1),
        }
        history.append(ep_record)
        print(f"[Epoch {ep + 1}/{args.epochs}]", json.dumps(ep_record))

        if macro_f1 > best_val_macro_f1:
            best_val_macro_f1 = macro_f1
            save_checkpoint_atomic(
                _pack_state(ep + 1, 0, global_step, val_metrics),
                args.local_dir,
                args.drive_dir,
                tag=f"{args.mode}_best",
                is_best=True,
            )
        save_checkpoint_atomic(
            _pack_state(ep + 1, 0, global_step, val_metrics),
            args.local_dir,
            args.drive_dir,
            tag=f"{args.mode}_ep{ep + 1}",
        )
        last_ckpt_time = time.time()

    summary = {
        "mode": args.mode,
        "param_summary": param_summary,
        "best_val_defect_macro_f1": round(best_val_macro_f1, 4),
        "history": history,
        "exp_config": exp_config,
    }
    summary_path = os.path.join(args.local_dir, f"{args.mode}_train_summary.json")
    Path(summary_path).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if args.drive_dir:
        os.makedirs(args.drive_dir, exist_ok=True)
        shutil.copy2(summary_path, os.path.join(args.drive_dir, f"{args.mode}_train_summary.json"))
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="PrismClean-FrameGuard v2.0 Resumable Pilot Trainer")
    p.add_argument("--manifest", required=True, help="Path to grouped JSONL vocal manifest")
    p.add_argument("--aux-manifest", default=None, help="Optional JSONL noise/interference pool manifest")
    p.add_argument("--mode", choices=MODEL_MODES, default="dual_stream")
    p.add_argument("--wavlm-model-id", default="microsoft/wavlm-base-plus")
    p.add_argument("--local-dir", required=True, help="Fast local SSD checkpoint directory")
    p.add_argument("--drive-dir", default=None, help="Google Drive persistent checkpoint mirror directory")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--crop-sec", type=float, default=4.0)
    p.add_argument("--hidden-dim", type=int, default=192)
    p.add_argument("--num-blocks", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.15)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--unfreeze-top-k", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--max-pool-clips", type=int, default=128)
    p.add_argument("--ckpt-every-minutes", type=float, default=15.0)
    p.add_argument("--resume", default="auto", help="'auto', 'none', or explicit checkpoint path")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--bf16", action="store_true", help="Enable BF16 autocast on L4/Ampere+ GPUs")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--dummy-wavlm", action="store_true", help="Use mock RF=400/S=320 WavLM for offline smoke tests")
    p.add_argument("--smoke-only", action="store_true", help="Run 3-step fresh-resume parity + 35-step overfit gate")
    p.add_argument("--profile-steps", type=int, default=0, help="Profile N steps and project L4 run CU cost")
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    run_training(args)


if __name__ == "__main__":
    main()
