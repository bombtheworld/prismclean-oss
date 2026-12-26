# PrismClean · Voice Training Data Quality Gate & Non-Destructive Auto-Cutter

<p align="center">
  <strong>English</strong> · <a href="./README_ZH.md">简体中文</a> · <a href="https://bombtheworld.github.io/prismclean-oss/">Interactive Showcase</a> · <a href="./ARCHITECTURE.md">Architecture & Roadmap</a> · <a href="./benchmarks/phase3_ablation/README.md">Phase 3 Benchmark</a>
</p>

> **Stop wasting GPU training runs on dirty audio slices.**  
> The `pre-commit` quality gate and sample-exact reversible auto-cutter right before TTS, Voice Cloning, and Singing Voice Conversion training.

**PrismClean** is a lightweight, zero-heavy-dependency (`numpy` only for core) data quality gate, explainable anomaly detector, non-destructive head/tail trimmer, local Before/After audit studio, and upstream-verified exporter for **Seed-VC**, **RVC**, and **F5-TTS** datasets.

> **Where PrismClean fits in your pipeline**: PrismClean is **not** a full-track vocal separator like UVR5 or Demucs. If your raw audio contains full backing music, separate vocals first, then run PrismClean right before training to catch residual harmony/reverb bleed, clipping, rumble, broadband hiss, off-speaker contamination, and noisy slice edges.

---

## Why PrismClean?

Fine-tuning speech and singing models regularly fails not because the base model is weak, but because training folders silently contain:
- **0 dBFS hard clipping** and wildly inconsistent loudness across files
- **Wide stereo harmony / reverb bleed** masquerading as dry lead vocals
- **Noisy, breathy, or silent slice heads & tails** (e.g. a 5 s clip where only 2.0–4.3 s is clean)
- **Low-mid backing rumble** or **off-speaker / wrong-channel contamination**
- **Subtle framework format traps** (non-flat RVC folders, hidden dotfiles, bad F5-TTS `metadata.csv` quoting, or out-of-range durations)

PrismClean audits your folder, learns the clean acoustic manifold via a self-supervised Robust Masked Denoising Autoencoder (**`PrismCleanNet`**), applies optional timbre/speaker consistency filtering, trims noisy edges **non-destructively** (preserving a configurable safety collar and exact integer sample offsets for deterministic rollback), lets you A/B audit every slice in **`prismclean studio`**, and exports verified framework-ready datasets.

## Key Design Principles
1. **Non-Destructive & Sample-Exact Reversible**: Source audio is never overwritten. Every slice records exact integer sample offsets (`raw_start_samp`, `raw_end_samp`, `trim_head_samp`, `trim_tail_samp`, `trimmed_start_samp`, `trimmed_end_samp`, `trim_detected_start_samp`, `trim_detected_end_samp`, `sample_rate`), `source_sha256`, and `trim_pad_sec` (default `60 ms`) in `manifest.json`.
2. **Transparent & Configurable Scoring**: No black-box "magic score" claims — every acoustic feature formula, guardrail threshold, speaker-filter DSP parameter, and known limitation is documented in `manifest.json` and overridable via CLI flags.
3. **Zero Heavy Core Dependencies**: Core cleaning, VAD slicing, STFT center-channel isolation, `PrismCleanNet`, pure-NumPy liftered-MFCC timbre consistency filtering, verified exporters, and `prismclean studio` run on pure Python + `numpy`. (Pure `.wav` inputs need zero external binaries on macOS/Linux/Windows; compressed formats like `.mp3`/`.m4a`/`.flac` use native macOS `afconvert` or `ffmpeg` in `PATH`.)

---

## Quick Start

```bash
git clone https://github.com/bombtheworld/prismclean-oss.git
cd prismclean-oss
pip install -e .

# 1. Clean a single-speaker raw vocal/speech folder (strongly recommend --speaker-filter!)
prismclean clean ./raw_audio --out ./outputs/run_01 --speaker-filter

# 2. Visually inspect Before/After audio, trim collars & override keep/quarantine decisions
#    Pass --source-root to authorize external raw-source playback for Before A/B comparison
prismclean studio ./outputs/run_01 --source-root ./raw_audio

# 3. Export verified framework-ready datasets (honors review_overrides.json automatically)
prismclean export ./outputs/run_01 --format seed-vc --sr 44100 --out ./exports/seed_vc
prismclean export ./outputs/run_01 --format rvc     --sr 40000 --out ./exports/rvc
prismclean export ./outputs/run_01 --format f5-tts  --transcripts ./tx.json --out ./exports/f5_tts
```

### Speaker / Timbre Consistency Filtering (Recommended for Single-Speaker Datasets)

```bash
# Built-in zero-dependency pure-NumPy liftered-MFCC timbre/channel proxy
prismclean clean ./raw_audio --out ./outputs/run_01 --speaker-filter

# Supply a trusted target reference clip (recommended when contamination may exceed 50%)
prismclean clean ./raw_audio --out ./outputs/run_01 --speaker-filter --speaker-ref ./target_ref.wav

# Optional neural backends (require user-installed packages; fail fast if missing, never fall back silently)
prismclean clean ./raw_audio --out ./outputs/run_01 --speaker-backend resemblyzer
prismclean clean ./raw_audio --out ./outputs/run_01 --speaker-backend speechbrain --speaker-model-dir ./ecapa_local
```

> **Honest Limitation**: The built-in `mfcc` backend is a **pure-NumPy acoustic timbre & channel consistency proxy**, NOT neural speaker verification. Microphone/EQ/room-reverb changes on the same speaker can lower MFCC cosine similarity, while two acoustically similar voices may remain above threshold. Dataset-centroid scoring also assumes the target speaker forms the strict majority (`>50%`) of acoustically clean slices unless `--speaker-ref` is supplied.

---

## Verified Framework Exporters (Upstream Runtime Tested)

Every exporter enforces its target framework's upstream file and loader contract, validates every resampled WAV on disk (headers, exact frame count, non-silence), stages transactionally with atomic rollback, and writes an auditable `export_receipt.json`. All three exporters passed **real upstream loader ingestion on Colab Pro L4** (`Python 3.13.18`, `PyTorch 2.14.1+cu130`, see [upstream_verification_report.json](./benchmarks/phase3_ablation/results/upstream_verification_report.json)):

| Format | Upstream Repository & Verified Commit | Real Loader Tested | Output Profile | Runtime Result |
| :--- | :--- | :--- | :--- | :--- |
| `seed-vc` | `Plachtaa/seed-vc` @ `51383efd` | `data/ft_dataset.py` (`FT_Dataset`, silent fallback retry disabled) + 400-step fine-tuning | `<out>/dataset/*.wav`, PCM16 mono @ `22050`/`44100` Hz, inclusive `1.0–30.0 s` | **19/19 passed** (`rc=0`) + full fine-tuning & inference verified |
| `rvc` | `RVC-Project/Retrieval-based-Voice-Conversion-WebUI` @ `81eed5e8` | `python -m train.preprocess` (strict per-input `0..N-1` coverage in `0_gt_wavs/` & `1_16k_wavs/`) | Strict flat `<out>/trainset/*.wav` (ASCII-safe names, zero dotfiles/non-WAVs), PCM16 mono @ `32000`/`40000`/`48000` Hz | **19/19 passed** (`34` paired chunks, `0` errors, `rc=0`) |
| `f5-tts` | `SWivid/F5-TTS` @ `aed054c8` | `src/f5_tts/train/datasets/prepare_csv_wavs.py` | `<out>/wavs/*.wav` (PCM16 mono @ `24000` Hz, `0.4–30.0 s` default / `>=0.3 s` upstream) + UTF-8 `metadata.csv` (`audio_file\|text`, absolute POSIX paths) | **19/19 passed** (`raw.arrow`, `duration.json`, `vocab.txt` verified, `rc=0`) |

- **No Fake Transcripts**: `--format f5-tts` refuses dummy or placeholder text. Supply slice-level transcripts via `--transcripts <.json|.tsv|.csv>`, or emit a clearly non-runnable template with `--emit-template`. When moving an exported F5-TTS folder, rewrite absolute paths via `prismclean export --format f5-tts --relocate <dir>`.
- **Promoted Stereo Safety**: Quarantined slices preserve original stereo channels so phase-inverted or harmony-bleed clips remain audible in Studio. If you promote a quarantined stereo clip to `keep`, exporters refuse unsafe phase-canceling downmixes by default (`--promoted-stereo refuse_unsafe`); pass `--promoted-stereo left|right` to explicitly choose a channel.

---

## Phase 3 Open-Licensed Benchmark Results (LibriTTS-R, CC BY 4.0)

Full reproducible harness and raw JSON outputs live in [benchmarks/phase3_ablation/](./benchmarks/phase3_ablation/) (run on **LibriTTS-R `dev-clean`** with chapter-disjoint, speaker-disjoint, equal-size pools and **default PrismClean thresholds — zero per-benchmark tuning**).

### Tier 1 — Data Quality Gate & Reversible Auto-Trimming Audit (`N = 36`: 20 clean/dirty-edge + 12 acoustic defects + 4 real impostors)

| Arm | Acoustic Defect Recall | Off-Speaker Recall | Overall F1 | Clean FPR | Dirty Edges Intact / Split / Drop | Injected Padding Removed | RMS Std (Before → After) | Clip Rate (Before → After) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `prismclean_core` (DSP only, speaker filter OFF) | 75.0% (9/12) | 25.0% (1/4) | **0.741** | 5.0% (1/20) | 9 / 0 / 1 | **99.4%** | `4.501 → 0.025 dB` | `3.15% → 0.000%` |
| `prismclean_mfcc` (zero-dep `--speaker-filter`) | **100.0%** (12/12) | **75.0%** (3/4) | **0.938** | 5.0% (1/20) | 9 / 0 / 1 | **99.4%** | `4.501 → 0.028 dB` | `3.15% → 0.000%` |
| `prismclean_resemblyzer` (`--speaker-backend resemblyzer`) | **100.0%** (12/12) | **100.0%** (4/4) | **0.970** | 5.0% (1/20) | 9 / 0 / 1 | **99.4%** | `4.501 → 0.001 dB` | `3.15% → 0.000%` |

- **Exact trim audit**: `prismclean_core` / `mfcc` / `resemblyzer` removed **99.39%** of injected dirty head/tail padding across `clean_dirty_edges` with **0 unwanted interior splits**, **1.44 ms** mean head encroachment into original clip bounds, and **137.2 ms** mean tail encroachment (primarily natural trailing silence in LibriTTS-R; median downstream Whisper WER stayed `0.00%`).
- **Key Discovery**: `prismclean_core` caught 100% of hard clipping (3/3), low-mid rumble (3/3), and wide stereo bleed (3/3), but missed 3/3 steady broadband hiss (`broadband_noise_breath`) and 3/4 off-speaker impostors (filter OFF). Simply enabling zero-dependency `--speaker-filter` (`mfcc`) jumped acoustic recall from **75.0% → 100.0%** and overall F1 from **0.741 → 0.938** at zero extra false positives; `resemblyzer` caught **16/16** corrupted files (`0` leaks, F1 = **0.970**).

### Tier 2 — Downstream Seed-VC Fine-Tuning Ablation (L4 GPU, 400 steps, Independent ECAPA-TDNN & Whisper `small.en`)

| Arm | Training Pool Composition | Speaker Sim (ECAPA SECS ↑) | SECS Δ vs Dirty (95% Utterance CI*) | Whisper WER ↓ | Output Clip Rate ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `zero_shot` | 0 (base checkpoint) | `0.7577 ± 0.0400` | `-0.0548 [-0.0645, -0.0447]` | `2.90%` | `0.0015%` |
| `dirty_raw` | 36 (20 clean + 16 dirty) | `0.8126 ± 0.0338` | baseline | `2.13%` | `0.0014%` |
| `prismclean_core` | 25 (19 clean + 3 hiss + 3 impostors) | `0.7917 ± 0.0375` | `-0.0209 [-0.0298, -0.0115]` | `4.02%` | `0.0002%` |
| `prismclean_resemblyzer` | **19 (19 clean + 0 dirty)** | **`0.8146 ± 0.0312`** | `+0.0020 [-0.0076, +0.0123]` | `2.36%` (med `0.00%`) | **`0.0000%`** |
| `oracle_perfect_gate` | 20 (exact clean subset) | `0.8225 ± 0.0322` | `+0.0100 [+0.0030, +0.0177]` | `2.61%` | `0.0002%` |
| `oracle_full_clean` | 36 (full clean ceiling) | `0.8276 ± 0.0260` | `+0.0151 [+0.0069, +0.0226]` | `2.99%` | `0.0002%` |

*Honest Scientific Notes & Scope*:
1. **Why `prismclean_core` degraded SECS (`-0.0209`) and WER (`4.02%`)**: Removing 9 acoustically damaged target-speaker clips while leaving 3 broadband-noise clips and 3 off-speaker impostors (because `--speaker-filter` was OFF) *concentrated* the remaining contamination to 24% of the smaller 25-clip pool. **Takeaway: on single-speaker datasets with potential impostors or steady hiss, always run with `--speaker-filter` (zero-dep MFCC) or `--speaker-backend resemblyzer`.**
2. **Modest SECS headroom on clean-speech Seed-VC**: Seed-VC starts from a strong pretrained zero-shot base (`0.7577`), and 29/36 files in `dirty_raw` still carried the target speaker's voice — so even the theoretical 20-clip `oracle_perfect_gate` gained only `+0.0100` SECS. `prismclean_resemblyzer` eliminated 100% of corrupted inputs (`16/16`), dropped output clipping to `0.0000%`, preserved `0.00%` median WER, and yielded directionally positive `+0.0020` SECS (95% CI crosses zero).
3. `*` Paired bootstrap 95% CIs capture utterance-level sampling uncertainty conditional on a single trained checkpoint and diffusion draw per arm (16 held-out utterances, 1 training seed), not cross-seed training variance. Multi-seed singing-voice ablation (OpenSinger / GTSinger + RVC) is scheduled for v1.1/v2.0.

---

## Slim Local Audit Studio (`prismclean studio`)
- Loopback-only (`127.0.0.1` by default) with Host/Origin validation, session CSRF token on `POST /api/review`, confined artifact paths (rejecting symlink escapes), explicit `--source-root` authorization for external Before source playback (never trusting manifest-declared `input_root`), and XSS-safe DOM rendering.
- **Before / After A/B Listening**: Streams exported After WAVs and slices Before audio directly on the extraction analysis timeline (`[raw_start_samp, raw_end_samp)`) with RFC 9110 `206 Partial Content` seeking and `source_sha256` staleness detection.
- **Non-Destructive Overrides**: Human `Keep` / `Quarantine` / `Reset` decisions are saved atomically to `<run_dir>/review_overrides.json` bound to `manifest_sha256` with interprocess file locking and optimistic revision checks.

## Acoustic Quality Features & Limitations

| Feature | Definition | Purpose & Known Limitation |
| :--- | :--- | :--- |
| `rms_db` / `peak_db` / `crest_factor_db` | Slice RMS, peak amplitude, and peak-to-RMS ratio (dBFS) | Detects overly quiet slices and dynamic outliers. |
| `clip_rate` | Fraction of samples with `\|x\| >= 0.998` | Flags hard digital clipping; cannot detect pre-attenuated flat-top clipping below 0.998. |
| `side_mid_ratio` & `lr_corr` | Stereo Side/Mid RMS ratio and L/R Pearson correlation | Flags wide stereo harmony/reverb bleed; naturally `0.0 / 1.0` for mono inputs. |
| `low_mid_ratio` | Spectral energy share in `120–300 Hz` | Catches bass/backing bleed on higher voices; raise `--max-low-mid-ratio` for deep bass/baritone voices. |
| `vocal_core_ratio` & `high_air_ratio` | Energy share in `300–4000 Hz` and `> 4000 Hz` | Tracks tonal balance and muffled vs bright recordings. |
| `spectral_flatness` | Median active-frame geometric-to-arithmetic mean power ratio (`400–4000 Hz`, 50 ms Hann / 25 ms hop) | Separates tonal vocals from broadband noise/breaths, including band-limited hiss (v1.1 fix); immune to brief unvoiced `/s/` consonants. |

> **Important Note**: Default thresholds are practical starting heuristics tuned for pop/speech lead vocals, not universal ground truth across all voices (e.g. deep bass voices or whisper ASMR). Always inspect `report.html` or `prismclean studio` and adjust thresholds to match your target speaker.

## Roadmap
See [ARCHITECTURE.md](./ARCHITECTURE.md) for the full design record:
- **Phase 1 (Done)**: Clean Core & Non-Destructive Quality Gate (`PrismCleanNet`, reversible trimming, 60 ms safety collar).
- **Phase 2 (Done)**: Pluggable speaker/timbre filter (`mfcc`, `resemblyzer`, `speechbrain`), verified `seed-vc` / `rvc` / `f5-tts` exporters, and zero-dependency `prismclean studio` Web Audit UI.
- **Phase 3 (Done)**: Open-licensed LibriTTS-R ablation benchmark + real upstream runtime verification for all 3 frameworks on Google Colab Pro L4 GPU.
- **Phase 4 (v1.0 → v1.1 → v2.0)**: Bilingual `v1.0.0` launch + GitHub Pages showcase (`docs/index.html`) → **`v1.1.0` (Done)**: fixed core DSP band-limited broadband-hiss blind spot via active-frame median spectral flatness (`400–4000 Hz`) → next: singing-voice RVC/OpenSinger ablation & v2.0 lightweight (`3M–8M`) frame-level neural quality & boundary model (`PrismClean-FrameGuard`).

## License & Attribution
- PrismClean source code: **MIT License** ([LICENSE](./LICENSE)).
- Phase 3 benchmark corpus: **LibriTTS-R** (CC BY 4.0, Koizumi et al., Interspeech 2023). No copyrighted audio or binary weights are stored in this repository.
