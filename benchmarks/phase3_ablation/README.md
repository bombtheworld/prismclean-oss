# Phase 3 — Open-Licensed Ablation Proof & Upstream Runtime Verification

This directory contains the reproducible **Phase 3** benchmark harness designed to run on **Google Colab Pro (T4 / L4 GPU) + Google Drive** (with Tier 1 detection & edge-trimming audits also runnable locally on CPU/Mac).

## 1. Open-Licensed Corpus & Attribution
- **Corpus**: **LibriTTS-R (`dev-clean`)** — OpenSLR SLR141 (`https://www.openslr.org/resources/141/dev_clean.tar.gz`)
- **License**: **CC BY 4.0** (`https://creativecommons.org/licenses/by/4.0/`)
- **Citation**: Yuma Koizumi, Heiga Zen, Shigeki Karita, Yifan Ding, Kohei Yatabe, Nobuyuki Morioka, Michiel Bacchiani, Yu Zhang, Wei Han, and Ankur Bapna, *"LibriTTS-R: A Restored Multi-Speaker Text-to-Speech Corpus,"* Interspeech 2023.
- **Scope Honesty**: This Phase 3 proof evaluates **open-licensed speech** (24 kHz studio-restored English speech). Singing-voice ablation (e.g., GTSinger / OpenSinger) is separate future work and is not extrapolated from speech metrics.

## 2. Leakage-Free, Equal-Size Experimental Protocol
`prepare_benchmark.py` builds strictly disjoint, unconfounded splits with SHA-256 provenance and explicit assertions:
- **Disjoint speakers & strictly disjoint target chapters**:
  - `target_speaker`: partitioned across **strictly disjoint chapters** (`train_chapters ∩ heldout_chapters = ∅`, enforced by default) into `train_clean` (`N` utterances) vs held-out `speaker_ref` (1 clip), `vc_prompt` (1 clip), and `eval_target_refs` (10 clips).
  - `impostor_speakers`: disjoint LibriTTS-R speakers contributing **real human off-speaker contamination**.
  - `source_speakers`: disjoint LibriTTS-R speakers contributing held-out evaluation source utterances.
- **Unconfounded equal-size pools** (`len(oracle_full_clean) == len(dirty_raw) == N`):
  - `dirty_raw` replaces `K` slots of `train_clean` (including replacing `n_impostor` slots with real impostors rather than appending them), so both `dirty_raw` and `oracle_full_clean` contain **exact cardinality `N`**.
  - `oracle_perfect_gate` contains the exact `N - K` uncorrupted clean target utterances present inside `dirty_raw`, giving an unconfounded **perfect-cleaner ceiling** alongside the full-`N` `oracle_full_clean` ceiling.
- **Controlled realistic corruptions** (`dirty_raw/`, neutral anonymized filenames `clip_000.wav ..`):
  1. `clean`: untouched target utterances.
  2. `clean_dirty_edges`: clean target utterances wrapped in `0.65–1.25s` of noisy room hiss/breath head & tail padding (recording ONLY exact injected padding sample offsets and original-clip coordinates — zero heuristic speech-bound fabrication).
  3. `hard_clipping`: `+17..21 dB` digital overdrive clipped to `[-1, 1]`.
  4. `wide_stereo_bleed`: stereo-panned delayed/opposing backing bleed (high Side/Mid, low L/R corr, still loud in mono downmix).
  5. `low_mid_rumble`: heavy `145–235 Hz` bass/hum bleed.
  6. `broadband_noise_breath`: broadband hiss/breath noise replacing speech.
  7. `off_speaker_impostor`: **real utterances from disjoint LibriTTS-R speakers**.

## 3. Two-Tier Non-Circular Evaluation

### Tier 1 — Quality Gate & Honest Edge-Trimming Audit (`eval_tier1.py`, local CPU or Colab)
Evaluates PrismClean with **default documented thresholds** (zero per-benchmark threshold tuning) at the source-file level (accounting for silent VAD drops):
- Per-category recall (`hard_clipping`, `wide_stereo_bleed`, `low_mid_rumble`, `broadband_noise_breath`, `off_speaker_impostor`) and clean False Positive Rate.
- Head-to-head comparison of **Base Core (`PrismCleanNet`)**, **Zero-Dep `mfcc` Timbre Proxy**, and **Neural `resemblyzer` Speaker Filter** on real multi-speaker impostors.
- Full-denominator accounting of `clean_dirty_edges` (intact single-slice vs split with explicit interior gap ms vs dropped/quarantined), exact injected padding removed (`%`), and original-clip boundary encroachment (`ms`, an honest upper bound on edge trimming; true intelligibility is measured independently via Whisper WER in Tier 2).

### Tier 2 — Real Downstream GPU Fine-Tuning Ablation (`PrismClean_Phase3_Colab.ipynb` + `eval_tier2_gpu.py`)
Trains **Seed-VC** (`Plachtaa/seed-vc`) across 6 arms with identical step budget (`--max-steps 400`, `--batch-size 2`), fresh run directories, checked subprocesses (zero silent `!` failures), identical config preset, and identical held-out `--target` prompt:
1. `zero_shot`: unmodified base Seed-VC model (no fine-tuning).
2. `dirty_raw`: fine-tuned directly on `dirty_raw/` (`N` files).
3. `prismclean_core`: fine-tuned on PrismClean default cleaned dataset (`seed-vc` exporter).
4. `prismclean_resemblyzer`: fine-tuned on PrismClean + neural speaker filter cleaned dataset (`seed-vc` exporter).
5. `oracle_perfect_gate`: theoretical perfect-cleaner ceiling (the exact `N - K` uncorrupted utterances inside `dirty_raw`).
6. `oracle_full_clean`: full-dataset clean ceiling (`N` uncorrupted target utterances).

Evaluated using **strictly independent** pretrained models:
- **Speaker Similarity (SECS)**: `speechbrain/spkrec-ecapa-voxceleb` (ECAPA-TDNN, independent of both `mfcc` and `resemblyzer`) against held-out `eval_target_refs`.
- **Intelligibility (WER / CER)**: `openai-whisper` (`small.en`) against ground-truth LibriTTS-R `.normalized.txt`.
- **Statistical Honesty**: Seed-VC training and flow-matching diffusion inference are stochastic; paired 95% bootstrap CIs quantify **utterance-level sampling uncertainty conditional on a single trained checkpoint and inference draw per arm** (not cross-seed training variance).
- **Non-Cherry-Picked 10s Before/After Samples**: automatically packaged from the utterance closest to the **median** SECS delta plus the first 2 sorted eval utterance IDs.

### Upstream Loader Runtime Verification (`verify_upstream_loaders.py`, closes Phase 2 Gate 4)
Clones `Plachtaa/seed-vc`, `RVC-Project/Retrieval-based-Voice-Conversion-WebUI`, and `SWivid/F5-TTS` on Colab and validates real ingestion with anti-false-positive guards:
- **Seed-VC**: verifies exact discovered file set == exported files AND forbids `FT_Dataset`'s silent random retry fallback during `__getitem__`.
- **RVC**: wipes `work_exp_dir` clean and verifies **per-input-file output coverage** (every exported input index `0..N-1` yields valid non-empty WAVs in BOTH `0_gt_wavs/` and `1_16k_wavs/` with zero errors in `preprocess.log`).
- **F5-TTS**: only attaches full-utterance transcripts when ALL extracted slices (kept + quarantined) for a source file equal strictly 1, then runs `prepare_csv_wavs.py <metadata.csv> <out_dir>` and verifies `raw.arrow`, `vocab.txt`, and exact `duration.json` count.

## 4. How to Run on Google Colab Pro
1. Open [PrismClean_Phase3_Colab.ipynb](./PrismClean_Phase3_Colab.ipynb) in Google Colab and select **GPU (T4 or L4)** runtime.
2. Leave `REPO_URL = ''` to auto-extract `/content/drive/MyDrive/PrismClean_Phase3/prismclean-oss.tar.gz` (or set `REPO_URL` to your GitHub repo URL).
3. Run all cells top-to-bottom. All reports (`tier1_*.json`, `upstream_verification_report.json`, `tier2_gpu_report.json`, `tier2_gpu_summary.md`) and 10s Before/After audio samples are saved directly to `/content/drive/MyDrive/PrismClean_Phase3/results/`.
