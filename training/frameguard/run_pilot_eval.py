"""
Suite E1 (Unseen Recipes + Paired Bandwidth Counterfactual Speech), Suite E2
(Untouched VocalSet Singing OOD), and Suite E3 (Real Separated Vocals via
TorchCodec-free Demucs / Open-Unmix on CC BY 4.0 mixtures) Pilot Evaluator
for PrismClean-FrameGuard v2.0 (Codex Round 2 P0/P1 hardened).
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from prismclean.frameguard.boundaries import calibrate_risk_controlled_thresholds
from prismclean.frameguard.contract import (
    CANONICAL_FPS,
    DEFECT_HEAD_INDICES,
    PHYSICS_SR,
    TARGET_NAMES,
    canonical_num_frames,
    frame_index_to_sample_span,
)
from prismclean.frameguard.features import linear_resample_stereo
from training.frameguard.corruptions import (
    _fit_clip_to_length,
    apply_post_bandwidth_counterfactual,
    synthesize_training_example,
)
from training.frameguard.eval_baselines import (
    evaluate_pilot_go_nogo,
    predict_neural_50hz,
    predict_silero_vad_50hz,
    predict_v1_1_dsp_50hz,
)
from training.frameguard.metrics import (
    evaluate_boundary_preservation,
    evaluate_multitask_frames,
    paired_cluster_bootstrap_pooled_defect_f1_diff,
)
from training.frameguard.models import build_frameguard_model
from training.frameguard.prepare_pilot_data import stratified_round_robin_cap
from training.frameguard.silver_labels import generate_clean_acoustic_activity
from training.frameguard.train_pilot import (
    _load_audio_pool,
    _load_jsonl,
    _read_wav_stereo,
    load_cached_silver_activity,
    load_model_state_compat,
)


def _write_wav_float(path: str, stereo: np.ndarray, sr: int) -> None:
    import soundfile as sf

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    sf.write(path, np.clip(stereo, -1.0, 1.0).astype(np.float32), sr, subtype="PCM_16")


def _align_separated_to_reference(
    sep_stereo: np.ndarray,
    ref_stereo: np.ndarray,
    sr: int,
    max_lag_ms: float = 20.0,
) -> Tuple[np.ndarray, int, float]:
    """
    Exact 1-sample-resolution FFT cross-correlation alignment (+/- max_lag_ms)
    plus least-squares gain alignment between separated vocal and clean reference.
    Returns (aligned_sep, lag_samples, optimal_gain).
    """
    n = min(len(sep_stereo), len(ref_stereo))
    if n == 0:
        return np.zeros((0, 2), dtype=np.float32), 0, 1.0

    sep = sep_stereo[:n].astype(np.float64)
    ref = ref_stereo[:n].astype(np.float64)
    s_m = 0.5 * (sep[:, 0] + sep[:, 1])
    r_m = 0.5 * (ref[:, 0] + ref[:, 1])

    max_lag = min(n // 4, int(round(max_lag_ms * sr / 1000.0)))
    # Fast exact O(N log N) cross-correlation over EVERY integer lag in [-max_lag, +max_lag]
    n_fft = 1 << int(math.ceil(math.log2(max(2, 2 * n))))
    S = np.fft.rfft(s_m, n=n_fft)
    R = np.fft.rfft(r_m, n=n_fft)
    cc = np.fft.irfft(S * np.conj(R), n=n_fft)

    best_lag = 0
    best_corr = -1e30
    for lag in range(-max_lag, max_lag + 1):
        val = float(cc[lag % n_fft])
        if val > best_corr:
            best_corr = val
            best_lag = lag

    aligned = np.zeros_like(sep)
    if best_lag >= 0:
        aligned[: n - best_lag] = sep[best_lag:]
    else:
        aligned[-best_lag:] = sep[: n + best_lag]

    num = float(np.sum(aligned * ref))
    den = float(np.sum(aligned * aligned)) + 1e-12
    gain = float(np.clip(num / den, 0.2, 5.0))
    return (aligned * gain).astype(np.float32), int(best_lag), gain


def _derive_e3_stem_proxy_targets(
    aligned_sep_stereo: np.ndarray,
    ref_vocal_stereo: np.ndarray,
    sr: int,
) -> Tuple[np.ndarray, np.ndarray, Tuple[float, float]]:
    """
    Derive transparent stem-aligned accompaniment-leakage proxy labels on an
    ALREADY temporally aligned separated vocal (`aligned_sep_stereo`).
    Both labels and model predictions consume the EXACT same aligned waveform!

    Note: Supervises ONLY Head 0 (vocal_activity) and Head 4 (interference /
    accompaniment leakage); heads 1..3 have validity_mask=0 and are excluded.
    """
    n = min(len(aligned_sep_stereo), len(ref_vocal_stereo))
    ref = ref_vocal_stereo[:n]
    sep = aligned_sep_stereo[:n]
    residual = sep - ref

    silver = generate_clean_acoustic_activity(ref, sr)
    T = canonical_num_frames(n, sr)
    targets = np.zeros((T, len(TARGET_NAMES)), dtype=np.float32)
    validity = np.zeros((T, len(TARGET_NAMES)), dtype=np.float32)

    copy_t = min(T, len(silver.y_vocal))
    targets[:copy_t, 0] = silver.y_vocal[:copy_t]
    validity[:copy_t, 0] = silver.m_vocal[:copy_t]

    for fi in range(T):
        s, e = frame_index_to_sample_span(fi, sr, n)
        if e <= s:
            continue
        r_rms = math.sqrt(float(np.mean(ref[s:e].astype(np.float64) ** 2)))
        e_rms = math.sqrt(float(np.mean(residual[s:e].astype(np.float64) ** 2)))
        e_db = 20.0 * math.log10(e_rms + 1e-9)
        if targets[fi, 0] < 0.5:
            if e_db > -36.0:
                targets[fi, 4] = 1.0
                validity[fi, 4] = 1.0
            elif e_db < -48.0:
                targets[fi, 4] = 0.0
                validity[fi, 4] = 1.0
        else:
            sir_db = 20.0 * math.log10((r_rms + 1e-9) / (e_rms + 1e-9))
            if sir_db < 9.0 and e_db > -36.0:
                targets[fi, 4] = 1.0
                validity[fi, 4] = 1.0
            elif sir_db > 16.0:
                targets[fi, 4] = 0.0
                validity[fi, 4] = 1.0

    gt_span = (
        round(silver.onset_frame / float(CANONICAL_FPS), 4),
        round(silver.offset_frame_exclusive / float(CANONICAL_FPS), 4),
    )
    return targets, validity, gt_span


def separate_with_demucs_soundfile(
    mix_stereo: np.ndarray,
    sr: int,
    *,
    model=None,
    device: str = "cuda",
) -> np.ndarray:
    """
    Run Demucs `htdemucs` directly via Python API (`demucs.apply.apply_model`)
    WITHOUT invoking `torchaudio.save` / TorchCodec (Colab PyTorch 2.14 /
    TorchAudio 2.9 safe!). Returns stereo float32 vocal stem at `sr`.
    """
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    if model is None:
        model = get_model("htdemucs").to(device).eval()

    model_sr = int(getattr(model, "samplerate", 44100))
    mix_in = linear_resample_stereo(mix_stereo, sr, model_sr)
    wav_t = torch.from_numpy(mix_in.T).unsqueeze(0).to(device)  # [1, 2, N]
    with torch.no_grad():
        sources = apply_model(model, wav_t, shifts=1, split=True, overlap=0.25, progress=False)[0]
    vocal_idx = list(model.sources).index("vocals")
    voc_np = sources[vocal_idx].cpu().numpy().T.astype(np.float32)  # [N, 2]
    return linear_resample_stereo(voc_np, model_sr, sr, target_len=len(mix_stereo))


def build_real_separator_suite_e3(
    test_vocals: List[Dict[str, Any]],
    test_music_pool: List[np.ndarray],
    out_dir: str,
    *,
    separator: str = "demucs",
    max_clips: int = 30,
    seed: int = 2026,
    device: str = "cuda",
) -> List[Dict[str, Any]]:
    """
    Create legally clean authorized mixtures (CC BY 4.0 speaker-stratified test
    vocals + held-out MUSAN music) and run a real open-source neural separator
    (`demucs` htdemucs via TorchCodec-free Python API, or `openunmix` umxhq).
    """
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    items: List[Dict[str, Any]] = []
    mix_dir = os.path.join(out_dir, "mixtures")
    ref_dir = os.path.join(out_dir, "ref_vocals")
    sep_out = os.path.join(out_dir, f"sep_{separator}")
    os.makedirs(mix_dir, exist_ok=True)
    os.makedirs(ref_dir, exist_ok=True)
    os.makedirs(sep_out, exist_ok=True)

    chosen = stratified_round_robin_cap(test_vocals, group_key="speaker_id", max_items=max_clips, seed=seed)
    if not test_music_pool or not chosen:
        return []

    demucs_model = None
    umx_model = None
    if separator == "demucs":
        from demucs.pretrained import get_model
        demucs_model = get_model("htdemucs").to(device).eval()
    elif separator == "openunmix":
        import torch
        umx_model = torch.hub.load("sigsep/open-unmix-pytorch", "umxhq").to(device).eval()
    else:
        raise ValueError(f"Unsupported separator={separator!r}")

    for idx, row in enumerate(chosen):
        st, sr = _read_wav_stereo(row["path"])
        v24 = linear_resample_stereo(st, sr, PHYSICS_SR)
        pad_s = int(0.4 * PHYSICS_SR)
        v_pad = np.pad(v24, ((pad_s, pad_s), (0, 0)), mode="constant")
        mus = _fit_clip_to_length(test_music_pool[idx % len(test_music_pool)], len(v_pad), rng)

        v_rms = float(np.sqrt(np.mean(v_pad[pad_s:-pad_s].astype(np.float64) ** 2))) + 1e-9
        m_rms = float(np.sqrt(np.mean(mus.astype(np.float64) ** 2))) + 1e-9
        snr_db = float(rng.uniform(-1.0, 6.0))
        mus_scaled = mus * ((v_rms * (10.0 ** (-snr_db / 20.0))) / m_rms)
        mix = v_pad + mus_scaled
        pk = float(np.max(np.abs(mix)))
        if pk > 0.96:
            scale = 0.96 / pk
            mix = mix * scale
            v_pad = v_pad * scale

        cid = f"e3_{idx:03d}_{row['id']}"
        mp = os.path.join(mix_dir, f"{cid}.wav")
        rp = os.path.join(ref_dir, f"{cid}.wav")
        _write_wav_float(mp, mix, PHYSICS_SR)
        _write_wav_float(rp, v_pad, PHYSICS_SR)

        if separator == "demucs":
            est24 = separate_with_demucs_soundfile(mix, PHYSICS_SR, model=demucs_model, device=device)
            sep_tag = "htdemucs"
        else:
            import torch
            m44 = linear_resample_stereo(mix, PHYSICS_SR, 44100)
            x = torch.from_numpy(m44.T).unsqueeze(0).to(device)
            with torch.no_grad():
                est = umx_model(x)[0, 0].cpu().numpy().T
            est24 = linear_resample_stereo(est, 44100, PHYSICS_SR, target_len=len(mix))
            sep_tag = "umxhq"

        voc_path = os.path.join(sep_out, f"{cid}_vocals.wav")
        _write_wav_float(voc_path, est24, PHYSICS_SR)
        items.append(
            {
                **row,
                "ref_path": rp,
                "mix_path": mp,
                "sep_path": voc_path,
                "separator": sep_tag,
                "mix_snr_db": round(snr_db, 2),
            }
        )

    queue_path = os.path.join(out_dir, f"e3_{separator}_human_annotation_queue.json")
    Path(queue_path).write_text(json.dumps(items, indent=2) + "\n", encoding="utf-8")
    return items


def _load_trained_checkpoint(ckpt_path: str, device: str, dummy_wavlm: bool = False):
    import torch

    # P0-2 safety: ALWAYS load checkpoint onto CPU first!
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["exp_config"]
    model = build_frameguard_model(
        mode=cfg["mode"],
        wavlm_model_id=cfg.get("wavlm_model_id", "microsoft/wavlm-base-plus"),
        hidden_dim=int(cfg.get("hidden_dim", 192)),
        num_blocks=int(cfg.get("num_blocks", 4)),
        dropout=0.0,
        unfreeze_top_k=0,
        use_dummy_wavlm=dummy_wavlm,
    )
    load_model_state_compat(model, ckpt)
    model = model.to(device).eval()
    return model, cfg["mode"]


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate FrameGuard v2.0 Pilot on Suites E1, E2, E3")
    p.add_argument("--manifest", required=True, help="manifest_vocals.jsonl")
    p.add_argument("--aux-manifest", default=None, help="manifest_aux.jsonl")
    p.add_argument("--vocalset-manifest", default=None, help="manifest_vocalset.jsonl (Suite E2)")
    p.add_argument("--checkpoints", nargs="*", default=[], help="List of name=path.pt checkpoint specs")
    p.add_argument("--include-silero", action="store_true", help="Include Silero VAD vocal-activity baseline")
    p.add_argument("--run-e3-separator", choices=["none", "demucs", "openunmix"], default="none")
    p.add_argument("--e3-dir", default="/tmp/frameguard_e3")
    p.add_argument("--max-e1-clips", type=int, default=80)
    p.add_argument("--max-e2-clips", type=int, default=60)
    p.add_argument("--max-e3-clips", type=int, default=25)
    p.add_argument("--out-json", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--dummy-wavlm", action="store_true")
    args = p.parse_args()

    vocals = _load_jsonl(args.manifest)
    val_rows = stratified_round_robin_cap(
        [r for r in vocals if r.get("split") == "val"],
        group_key="speaker_id",
        max_items=max(20, args.max_e1_clips // 2),
        seed=args.seed,
    )
    test_rows = stratified_round_robin_cap(
        [r for r in vocals if r.get("split") == "test"],
        group_key="speaker_id",
        max_items=args.max_e1_clips,
        seed=args.seed + 1,
    )

    # P0-4 FIX: Strictly separate VAL and TEST aux noise/music pools (ZERO test leakage!)
    noise_val: List[np.ndarray] = []
    music_val: List[np.ndarray] = []
    noise_test: List[np.ndarray] = []
    music_test: List[np.ndarray] = []
    if args.aux_manifest and os.path.isfile(args.aux_manifest):
        aux = _load_jsonl(args.aux_manifest)
        noise_val = _load_audio_pool([r["path"] for r in aux if r.get("split") == "val" and r.get("kind") == "noise"], 64, seed=args.seed)
        music_val = _load_audio_pool([r["path"] for r in aux if r.get("split") == "val" and r.get("kind") == "music"], 64, seed=args.seed + 1)
        noise_test = _load_audio_pool([r["path"] for r in aux if r.get("split") == "test" and r.get("kind") == "noise"], 64, seed=args.seed + 2)
        music_test = _load_audio_pool([r["path"] for r in aux if r.get("split") == "test" and r.get("kind") == "music"], 64, seed=args.seed + 3)

    predictors: Dict[str, Any] = {"v1_1_frame_dsp_proxy": ("dsp", None)}
    if args.include_silero:
        from silero_vad import load_silero_vad
        predictors["silero_vad"] = ("silero", load_silero_vad())
    for spec in args.checkpoints:
        name, ckpt_path = spec.split("=", 1)
        mdl, _ = _load_trained_checkpoint(ckpt_path, args.device, dummy_wavlm=args.dummy_wavlm)
        predictors[name] = ("neural", mdl)

    def _run_pred(kind: str, obj: Any, stereo: np.ndarray, sr: int) -> np.ndarray:
        if kind == "dsp":
            return predict_v1_1_dsp_50hz(stereo, sr)
        if kind == "silero":
            pv = predict_silero_vad_50hz(stereo, sr, obj)
            out = np.zeros((len(pv), len(TARGET_NAMES)), dtype=np.float32)
            out[:, 0] = pv
            return out
        return predict_neural_50hz(obj, stereo, sr, device=args.device)

    # Validation synthesis STRICTLY uses noise_val & music_val + cached silver labels!
    rng_val = np.random.default_rng(args.seed + 101)
    val_samples = []
    for r in val_rows:
        st, sr = _read_wav_stereo(r["path"])
        silver = load_cached_silver_activity(r.get("silver_npz"))
        val_samples.append(
            (r, synthesize_training_example(st, sr, rng=rng_val, silver_activity=silver, noise_pool=noise_val, interference_pool=music_val, recipe_split="val"))
        )

    # E1 Test synthesis STRICTLY uses noise_test & music_test + cached silver labels + PAIRED bandwidth counterfactual!
    rng_e1 = np.random.default_rng(args.seed + 202)
    e1_full_samples = []
    e1_bw_counterfactual_samples = []
    for r in test_rows:
        st, sr = _read_wav_stereo(r["path"])
        silver = load_cached_silver_activity(r.get("silver_npz"))
        s_full = synthesize_training_example(st, sr, rng=rng_e1, silver_activity=silver, noise_pool=noise_test, interference_pool=music_test, recipe_split="test_unseen")
        e1_full_samples.append((r, s_full))
        # Exact paired counterfactual: low-pass AFTER clipping/corruptions, identical labels & RNG!
        e1_bw_counterfactual_samples.append((r, apply_post_bandwidth_counterfactual(s_full, cutoff_hz=7600.0)))

    # Suite E2 (Singer-stratified VocalSet)
    e2_rows: List[Dict[str, Any]] = []
    if args.vocalset_manifest and os.path.isfile(args.vocalset_manifest):
        e2_rows = stratified_round_robin_cap(
            _load_jsonl(args.vocalset_manifest),
            group_key="singer_id",
            max_items=args.max_e2_clips,
            seed=args.seed,
        )

    # Suite E3 (Real Separated Vocals, aligned ONCE and shared by targets + all predictors!)
    e3_aligned_items: List[Dict[str, Any]] = []
    if args.run_e3_separator != "none" and music_test:
        raw_e3 = build_real_separator_suite_e3(
            test_rows,
            music_test,
            args.e3_dir,
            separator=args.run_e3_separator,
            max_clips=args.max_e3_clips,
            seed=args.seed,
            device=args.device,
        )
        for it in raw_e3:
            sep_st, sep_sr = _read_wav_stereo(it["sep_path"])
            ref_st, ref_sr = _read_wav_stereo(it["ref_path"])
            sep24 = linear_resample_stereo(sep_st, sep_sr, PHYSICS_SR)
            ref24 = linear_resample_stereo(ref_st, ref_sr, PHYSICS_SR, target_len=len(sep24))
            aligned_sep, lag_samps, gain = _align_separated_to_reference(sep24, ref24, PHYSICS_SR)
            yt, ym, gspan = _derive_e3_stem_proxy_targets(aligned_sep, ref24, PHYSICS_SR)
            e3_aligned_items.append(
                {
                    "meta": it,
                    "aligned_sep": aligned_sep,
                    "targets": yt,
                    "validity": ym,
                    "gt_span": gspan,
                    "lag_samples": lag_samps,
                    "gain": round(gain, 4),
                }
            )

    results: Dict[str, Any] = {
        "eval_coverage": {
            "val_clips": len(val_samples),
            "val_unique_speakers": len({r["speaker_id"] for r, _ in val_samples}),
            "e1_clips": len(e1_full_samples),
            "e1_unique_speakers": len({r["speaker_id"] for r, _ in e1_full_samples}),
            "e2_clips": len(e2_rows),
            "e2_unique_singers": len({r["singer_id"] for r in e2_rows}),
            "e3_clips": len(e3_aligned_items),
            "e3_unique_speakers": len({it["meta"]["speaker_id"] for it in e3_aligned_items}),
        },
        "models": {},
    }

    e1_groups = [r["speaker_id"] for r, _ in e1_full_samples]
    e3_groups = [it["meta"]["speaker_id"] for it in e3_aligned_items]
    e1_preds_per_model: Dict[str, List[np.ndarray]] = {}
    e3_preds_per_model: Dict[str, List[np.ndarray]] = {}

    for mname, (mkind, mobj) in predictors.items():
        val_pvs = [_run_pred(mkind, mobj, s.stereo, s.sr)[:, 0] for _, s in val_samples]
        val_spans = [s.gt_vocal_span_sec for _, s in val_samples]
        val_durs = [len(s.stereo) / float(s.sr) for _, s in val_samples]
        cal = calibrate_risk_controlled_thresholds(val_pvs, val_spans, val_durs, max_vocal_loss_rate=0.01)

        def _eval_e1_list(slist):
            all_t, all_p, all_m, clip_preds = [], [], [], []
            pvs, spans, durs = [], [], []
            for _, s in slist:
                pr = _run_pred(mkind, mobj, s.stereo, s.sr)
                T = min(len(pr), len(s.targets))
                pr, yt, ym = pr[:T], s.targets[:T], s.validity_mask[:T]
                all_p.append(pr)
                all_t.append(yt)
                all_m.append(ym)
                clip_preds.append(pr)
                pvs.append(pr[:, 0])
                spans.append(s.gt_vocal_span_sec)
                durs.append(len(s.stereo) / float(s.sr))
            frame_m = evaluate_multitask_frames(
                np.concatenate(all_t, axis=0),
                np.concatenate(all_p, axis=0),
                np.concatenate(all_m, axis=0),
            )
            bnd_m = evaluate_boundary_preservation(
                pvs, spans, durs, enter_thresh=cal.enter_thresh, exit_thresh=cal.exit_thresh
            )
            return frame_m, bnd_m, clip_preds

        e1_frame, e1_bnd, e1_clip_preds = _eval_e1_list(e1_full_samples)
        e1_bw_frame, _, _ = _eval_e1_list(e1_bw_counterfactual_samples)
        e1_preds_per_model[mname] = e1_clip_preds

        e2_report: Dict[str, Any] = {"complete": False, "skipped": True}
        if e2_rows and mkind != "silero":
            fp_frames = 0
            tot_frames = 0
            for r in e2_rows:
                st, sr = _read_wav_stereo(r["path"])
                pr = _run_pred(mkind, mobj, st, sr)
                any_defect = np.any(pr[:, list(DEFECT_HEAD_INDICES)] >= 0.5, axis=1)
                fp_frames += int(np.sum(any_defect))
                tot_frames += len(any_defect)
            e2_report = {
                "complete": True,
                "n_clips": len(e2_rows),
                "unique_singers": len({r["singer_id"] for r in e2_rows}),
                "clean_singing_any_defect_fp_rate": round(fp_frames / max(1.0, float(tot_frames)), 4),
            }

        e3_report: Dict[str, Any] = {"complete": False, "skipped": True}
        e3_clip_preds: List[np.ndarray] = []
        if e3_aligned_items:
            t_list, p_list, m_list, pv_list, sp_list, du_list = [], [], [], [], [], []
            for it in e3_aligned_items:
                aligned_sep = it["aligned_sep"]
                yt, ym, gspan = it["targets"], it["validity"], it["gt_span"]
                # Run prediction on the EXACT same lag-aligned waveform used for labels!
                pr = _run_pred(mkind, mobj, aligned_sep, PHYSICS_SR)
                T = min(len(pr), len(yt))
                t_list.append(yt[:T])
                p_list.append(pr[:T])
                m_list.append(ym[:T])
                e3_clip_preds.append(pr[:T])
                pv_list.append(pr[:T, 0])
                sp_list.append(gspan)
                du_list.append(len(aligned_sep) / float(PHYSICS_SR))

            e3_frames = evaluate_multitask_frames(
                np.concatenate(t_list, axis=0),
                np.concatenate(p_list, axis=0),
                np.concatenate(m_list, axis=0),
            )
            inter_head = e3_frames["per_head"]["interference"]
            e3_report = {
                "complete": True,
                "label_type": "proxy_stem_aligned_e3_accompaniment_leakage_only",
                "separator": args.run_e3_separator,
                "n_clips": len(e3_aligned_items),
                "e3_accompaniment_leakage_f1": inter_head["f1"],
                "e3_accompaniment_leakage_ap": inter_head["ap"],
                "e3_accompaniment_leakage_n_pos": inter_head["n_pos"],
                "e3_vocal_activity_f1": e3_frames["vocal_activity_f1"],
                "boundaries": evaluate_boundary_preservation(
                    pv_list, sp_list, du_list, enter_thresh=cal.enter_thresh, exit_thresh=cal.exit_thresh
                ),
            }
        e3_preds_per_model[mname] = e3_clip_preds

        results["models"][mname] = {
            "calibrated_operating_point": {
                "enter_thresh": cal.enter_thresh,
                "exit_thresh": cal.exit_thresh,
                "val_feasible_1pct_risk": cal.feasible,
                "val_vocal_loss_rate": round(cal.achieved_vocal_loss_rate, 5),
                "val_contamination_removed_rate": round(cal.achieved_contamination_removed_rate, 4),
            },
            "e1_unseen_recipes": {"frames": e1_frame, "boundaries": e1_bnd},
            "e1_paired_bw_counterfactual_7600hz": {"frames": e1_bw_frame},
            "e2_vocalset_singing_ood": e2_report,
            "e3_real_separator": e3_report,
        }

    # Exact pooled-frame speaker-cluster bootstrap & P0-5 fail-closed Go/No-Go gate
    if "wavlm_only" in results["models"] and "dual_stream" in results["models"]:
        e1_yt_list = [s.targets[: len(p)] for (_, s), p in zip(e1_full_samples, e1_preds_per_model["dual_stream"])]
        e1_ym_list = [s.validity_mask[: len(p)] for (_, s), p in zip(e1_full_samples, e1_preds_per_model["dual_stream"])]
        results["paired_bootstrap_dual_minus_mono_e1_pooled_macro_f1"] = paired_cluster_bootstrap_pooled_defect_f1_diff(
            e1_yt_list,
            e1_preds_per_model["wavlm_only"],
            e1_preds_per_model["dual_stream"],
            e1_ym_list,
            e1_groups,
            head_indices=DEFECT_HEAD_INDICES,
        )

        if e3_aligned_items:
            e3_yt_list = [it["targets"][: len(p)] for it, p in zip(e3_aligned_items, e3_preds_per_model["dual_stream"])]
            e3_ym_list = [it["validity"][: len(p)] for it, p in zip(e3_aligned_items, e3_preds_per_model["dual_stream"])]
            results["paired_bootstrap_dual_minus_mono_e3_leakage_f1"] = paired_cluster_bootstrap_pooled_defect_f1_diff(
                e3_yt_list,
                e3_preds_per_model["wavlm_only"],
                e3_preds_per_model["dual_stream"],
                e3_ym_list,
                e3_groups,
                head_indices=(4,),
            )

        m_mono = results["models"]["wavlm_only"]
        m_dual = results["models"]["dual_stream"]
        m_dsp = results["models"]["v1_1_frame_dsp_proxy"]

        e2_ok = bool(m_dual["e2_vocalset_singing_ood"].get("complete", False))
        e3_ok = bool(m_dual["e3_real_separator"].get("complete", False))
        cal_ok = bool(m_dual["calibrated_operating_point"].get("val_feasible_1pct_risk", False))

        results["pilot_go_nogo_gate"] = evaluate_pilot_go_nogo(
            mono_wavlm_e3_f1=m_mono["e3_real_separator"].get("e3_accompaniment_leakage_f1") if e3_ok else None,
            dual_stream_e3_f1=m_dual["e3_real_separator"].get("e3_accompaniment_leakage_f1") if e3_ok else None,
            v1_1_vocal_loss_rate=m_dsp["e1_unseen_recipes"]["boundaries"]["padded_post_collar"].get("vocal_loss_rate"),
            dual_stream_vocal_loss_rate=m_dual["e1_unseen_recipes"]["boundaries"]["padded_post_collar"].get("vocal_loss_rate"),
            vocalset_e2_clean_fp_rate=m_dual["e2_vocalset_singing_ood"].get("clean_singing_any_defect_fp_rate") if e2_ok else None,
            e1_fullband_f1=m_dual["e1_unseen_recipes"]["frames"].get("defect_macro_f1"),
            e1_bw_balanced_f1=m_dual["e1_paired_bw_counterfactual_7600hz"]["frames"].get("defect_macro_f1"),
            e2_complete=e2_ok,
            e3_complete=e3_ok,
            val_calibration_feasible=cal_ok,
            e3_positive_frames=int(m_dual["e3_real_separator"].get("e3_accompaniment_leakage_n_pos", 0)) if e3_ok else 0,
        )

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    Path(args.out_json).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
