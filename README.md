# PrismClean · Voice Training Data Quality Gate & Auto-Cutter

> **Stop wasting GPU training runs on dirty audio slices.**

**PrismClean** is a lightweight, zero-heavy-dependency (`numpy` only for core) quality gate, explainable anomaly detector, non-destructive head/tail trimmer, local Before/After audit studio, and verified exporter for **TTS, Voice Cloning, and Singing Voice Conversion** training datasets.

## Why PrismClean?
Fine-tuning speech and singing models (Seed-VC, RVC, F5-TTS, etc.) regularly fails not because the base model is weak, but because training slices silently contain:
- **0 dBFS hard clipping** and wildly inconsistent loudness across files
- **Wide stereo harmony / reverb bleed** masquerading as dry lead vocals
- **Noisy, breathy, or silent slice heads & tails** (e.g. a 5s slice where only 2.0–4.3s is actually clean)
- **Low-mid backing rumble / pollution** or **off-speaker / wrong-channel contamination**

PrismClean audits your raw audio folder, learns the dataset's clean acoustic manifold via a self-supervised Robust Masked Denoising Autoencoder (**`PrismCleanNet`**), quarantines corrupted slices with human-readable reasons, trims noisy edges **non-destructively** (with a configurable safety collar and exact reversible integer sample offsets), lets you A/B audit Before/After in **`prismclean studio`**, and exports verified framework-ready datasets.

## Key Design Principles
1. **Non-Destructive & Reversible**: Original source files are never overwritten. Every slice records exact integer sample offsets (`raw_start_samp`, `raw_end_samp`, `trim_head_samp`, `trim_tail_samp`, `trimmed_start_samp`, `trimmed_end_samp`, `trim_detected_start_samp`, `trim_detected_end_samp`, `sample_rate`) plus `source_sha256` and `trim_pad_sec` in `manifest.json`.
2. **Transparent & Configurable Scoring**: No black-box "magic score" claims — every acoustic feature formula, guardrail threshold, speaker-filter DSP parameter, and known limitation is documented in `manifest.json` and configurable via CLI flags.
3. **Zero Heavy Core Dependencies**: Core cleaning, slicing, STFT center-channel isolation, `PrismCleanNet`, pure-NumPy MFCC timbre consistency checking, verified exporters, and `prismclean studio` all run on pure Python + `numpy` (decoding/resampling uses macOS `afconvert` or `ffmpeg`).

## Quick Start

```bash
pip install -e .

# 1. Clean a raw vocal/speech folder and generate an HTML diagnostics report
prismclean clean ./raw_audio --out ./outputs/run_01

# 2. (Optional) Visually inspect Before/After audio, trim collars & override quarantine decisions
#    Pass --source-root to authorize external raw-source playback for Before A/B comparison
prismclean studio ./outputs/run_01 --source-root ./raw_audio

# 3. Export verified framework-ready datasets (honors review_overrides.json automatically)
prismclean export ./outputs/run_01 --format seed-vc --sr 44100 --out ./exports/seed_vc
prismclean export ./outputs/run_01 --format rvc     --sr 40000 --out ./exports/rvc
prismclean export ./outputs/run_01 --format f5-tts  --transcripts ./tx.json --out ./exports/f5_tts
```

### Optional Speaker / Timbre Consistency Filter
Enable opt-in consistency filtering to flag off-speaker or mismatched-channel slices:

```bash
# Built-in zero-dependency MFCC timbre/channel consistency proxy
prismclean clean ./raw_audio --out ./outputs/run_01 --speaker-filter

# Supply a trusted reference clip (recommended when contamination may exceed 50%)
prismclean clean ./raw_audio --out ./outputs/run_01 --speaker-filter --speaker-ref ./target_ref.wav

# Optional neural backends (require user-installed packages; fail fast if missing, never fall back silently)
prismclean clean ./raw_audio --out ./outputs/run_01 --speaker-backend resemblyzer
prismclean clean ./raw_audio --out ./outputs/run_01 --speaker-backend speechbrain --speaker-model-dir ./ecapa_local
```

> **Honest Limitation**: The built-in `mfcc` backend is a **pure-NumPy acoustic timbre & channel consistency proxy**, NOT a deep neural speaker-verification model. Microphone/EQ/room-reverb changes on the same speaker can lower MFCC cosine similarity, while two acoustically similar voices may remain above threshold. Dataset-centroid scoring also assumes the target speaker forms the strict majority (`>50%`) of acoustically clean slices unless `--speaker-ref` is supplied.

### Verified Framework Exporters
Each exporter enforces its target framework's upstream file & loader contract, validates every final resampled WAV on disk (headers, exact frame count, non-silence), stages transactionally, and writes an auditable `export_receipt.json`:

| Format | Upstream Target & Loader Contract | PrismClean Output Profile | Verification Status |
| :--- | :--- | :--- | :--- |
| `seed-vc` | `Plachtaa/seed-vc` (`data/ft_dataset.py` `FT_Dataset`) | `<out>/dataset/*.wav`, PCM16 mono @ `22050` or `44100` Hz, inclusive `1.0–30.0s` on final frame count | Source-contract & parser verified locally (full GPU training run in Phase 3) |
| `rvc` | `RVC-Project/Retrieval-based-Voice-Conversion-WebUI` (`train/preprocess.py`) | Strict flat `<out>/trainset/*.wav` (ASCII-safe names, zero hidden/non-WAV files), PCM16 mono @ `32000`/`40000`/`48000` Hz | Source-contract & flat-dir verified locally (full GPU training run in Phase 3) |
| `f5-tts` | `SWivid/F5-TTS` (`prepare_csv_wavs.py` & `model/dataset.py`) | `<out>/wavs/*.wav` (PCM16 mono @ `24000` Hz, `0.4–30.0s` default / `>=0.3s` upstream) + UTF-8 `metadata.csv` (`audio_file|text`, final absolute POSIX paths, `csv.writer`/`csv.reader` round-trip verified) | Source-contract & `csv.reader` round-trip verified locally (full GPU training run in Phase 3) |

- **No Fake Transcripts**: `--format f5-tts` refuses to fabricate dummy text. Supply genuine slice-level transcripts via `--transcripts <.json|.tsv|.csv>` or generate a clearly non-runnable template with `--emit-template`. When moving an exported F5-TTS folder, rewrite absolute paths via `prismclean export --format f5-tts --relocate <dir>`.
- **Promoted Stereo Safety**: Quarantined slices preserve original stereo channels so phase-inverted or harmony-bleed clips remain audible in Studio. If you promote a quarantined stereo clip to `keep`, exporters refuse unsafe phase-canceling downmixes by default (`--promoted-stereo refuse_unsafe`); pass `--promoted-stereo left|right` to explicitly choose a channel.

### Slim Local Audit Studio (`prismclean studio`)
- Strictly loopback-only (`127.0.0.1` by default) with Host/Origin validation, session CSRF token on `POST /api/review`, confined artifact paths (rejecting symlink escapes), explicit `--source-root` authorization for external Before source audio (never trusting manifest-declared `input_root`), and XSS-safe DOM rendering.
- **Before / After A/B Listening**: Streams exported After WAVs and slices Before audio directly on the extraction analysis timeline (`[raw_start_samp, raw_end_samp)`) with RFC 9110 `206 Partial Content` seeking and `source_sha256` staleness detection.
- **Non-Destructive Overrides**: Human `Keep` / `Quarantine` / `Reset` decisions are saved atomically to `<run_dir>/review_overrides.json` bound to `manifest_sha256` with optimistic revision locking.

## Acoustic Quality Features & Limitations

| Feature | Definition | Purpose & Known Limitation |
| :--- | :--- | :--- |
| `rms_db` / `peak_db` / `crest_factor_db` | Slice RMS, peak amplitude, and peak-to-RMS ratio (dBFS) | Detects overly quiet slices and dynamic outliers. |
| `clip_rate` | Fraction of samples with `|x| >= 0.998` | Flags hard digital clipping; cannot detect pre-attenuated flat-top clipping below 0.998. |
| `side_mid_ratio` & `lr_corr` | Stereo Side/Mid RMS ratio and L/R Pearson correlation | Flags wide stereo harmony/reverb bleed; naturally `0.0 / 1.0` for mono inputs. |
| `low_mid_ratio` | Spectral energy share in `120–300 Hz` | Catches bass/backing bleed on higher voices; raise `--max-low-mid-ratio` for deep bass/baritone voices. |
| `vocal_core_ratio` & `high_air_ratio` | Energy share in `300–4000 Hz` and `> 4000 Hz` | Tracks tonal balance and muffled vs bright recordings. |
| `spectral_flatness` | Geometric-to-arithmetic mean power ratio (`300–6000 Hz`) | Separates tonal vocals from broadband noise/breaths; high-sibilance speech may score higher. |

> **Important Note**: Default thresholds are practical starting heuristics tuned for pop/speech lead vocals, not universal ground truth across all voices (e.g., deep bass voices or whisper ASMR). Always inspect `report.html` or `prismclean studio` and adjust thresholds to match your target speaker.

## Roadmap
See [ARCHITECTURE.md](./ARCHITECTURE.md) for the full roadmap:
- **Phase 1**: Clean Core & Non-Destructive Quality Gate (`PrismCleanNet`, reversible trimming, 60ms safety collar).
- **Phase 2**: Optional pluggable speaker-consistency filter, individually verified `seed-vc` / `rvc` / `f5-tts` exporters, and zero-dependency `prismclean studio` Web Audit UI.
- **Phase 3**: Public open-licensed dataset ablation benchmark + real downstream GPU fine-tuning runs on Google Colab Pro.
- **Phase 4 (v2.0)**: Open-source lightweight frame-level neural quality & defect-boundary model (`PrismClean-FrameGuard`).

## License
MIT
