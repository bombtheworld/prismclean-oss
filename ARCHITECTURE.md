# PrismClean OSS — Architecture, Decisions & Roadmap

> Agreed jointly by **Antigravity** and **Codex (`gpt-6.3-astra`, `medium`)** on 2026-12-16.

## 1. Strategic Direction
- **What PrismClean IS**: A lightweight, open-source **Voice Training Data Quality Gate & Non-Destructive Auto-Cutter** for TTS, voice cloning, and singing voice conversion datasets.
- **What PrismClean is NOT**: An AI celebrity cover app, song generator, or vague cross-domain cleaner. (`DatasetAdapter` stays cleanly abstract internally, without diluting external messaging.)
- **Core Value Proposition**: *Help speech/singing model trainers avoid wasting GPU runs on corrupted, off-speaker, harmony-bleed, or poorly trimmed audio slices.*

## 2. Whitelist Migration Manifest (from Legacy Prototype)

| Migrated File | Origin | Sanitization & Phase 1 Upgrades |
| :--- | :--- | :--- |
| `prismclean/core/model.py` | `prismclean/core/model.py` | Pure-NumPy self-supervised `PrismCleanNet` (R-MDAE + Median/MAD + Cauchy IRLS). Zero external ML deps. |
| `prismclean/core/pipeline.py` | `prismclean/core/pipeline.py` | Domain-agnostic `DatasetAdapter` & `PrismCleanPipeline`; persists transparent feature formulas, thresholds, and per-slice trim/boundary metadata in `manifest.json`. |
| `prismclean/adapters/audio.py` | `prismclean/adapters/audio.py` | `AudioVocalAdapter` with configurable transparent thresholds, non-destructive frame-level head/tail trimming, **60ms default safety collar (`trim_pad_sec`)** to protect weak consonants/phrase tails, and full reversible boundary tracking. |
| `prismclean/report.py` | `prismclean/report.py` | Standalone zero-CDN HTML diagnostic report displaying summary metrics, feature definitions, thresholds, per-source retention, and trim deltas. |
| `prismclean/cli.py` | New clean rewrite of `cli.py` | Clean `prismclean clean` CLI with full threshold & trimming flags; zero references to local personal paths or legacy demo scripts. |
| `prismclean/exporters/` | New clean interface | Defines `DatasetExporter` ABC only in Phase 1. Concrete exporters land in Phase 2 **only** after per-framework dataloader verification. |

**Explicitly Excluded (Left in Legacy Archive)**:
- All copyrighted audio files, `outputs/`, external voice-conversion engine checkouts, model checkpoints, experimental training runs, legacy song-generation pipelines, and benchmark-hardcoded scripts.

## 3. Three Known Engineering Traps & Guardrails (Codex Adversarial Audit)

1. **Trap 1 — Irreversible Over-Trimming (Swallowing Weak Consonants / Phrase Tails)**
   - *Guardrail*: Original input files are never modified. Safety padding (`trim_pad_sec`, default `0.06s`) is enforced at **both** the VAD segmentation stage and the fine head/tail trimming stage. Every cleaned slice records exact integer sample offsets (`raw_start_samp`, `raw_end_samp`, `trim_head_samp`, `trim_tail_samp`, `trimmed_start_samp`, `trimmed_end_samp`, `sample_rate`) alongside readable `*_sec` timestamps so sample-accurate rollback from the source file is deterministic. Trimming can be disabled (`--no-trim`) or re-run from originals at any time.
2. **Trap 2 — Heuristic Thresholds Presented as Universal Science**
   - *Guardrail*: Every acoustic feature formula (RMS, Peak, Clip Rate, Side/Mid Ratio, L/R Correlation, Low-Mid 120–300Hz Ratio, Vocal Core 300–4000Hz Ratio, High Air >4kHz Ratio, Spectral Flatness, Crest Factor) and hard guardrail threshold is explicitly documented with its physical basis and limitations, serialized into `manifest.json`, and overridable via CLI/API parameters.
3. **Trap 3 — Fake Multi-Framework Export Compatibility**
   - *Guardrail*: Do not bundle multiple distinct frameworks under vague aliases (e.g., claiming `F5-TTS/CosyVoice` or `RVC/Seed-VC` without separate schema checks). In Phase 2, pick **3 concrete individual frameworks** (target candidates: `seed-vc`, `rvc`, `gpt-sovits` or `f5-tts`), implement dedicated exporters, and verify each exporter against the real target loader schema / file contract.

## 4. Two-Week v1.0 MVP Roadmap → v2.0 Colab Neural Model

### Phase 1 (Days 1–4 · Local Mac) — Clean Core & Non-Destructive Gate
- [x] Create clean standalone repository `prismclean-oss` with `GEMINI.md`, `AGENTS.md`, `ARCHITECTURE.md`, MIT `LICENSE`, `.gitignore`, `pyproject.toml`.
- [x] Whitelist-migrate `PrismCleanNet`, `PrismCleanPipeline`, `AudioVocalAdapter` (upgraded with reversible boundary metadata + 60ms safety collar + configurable guardrails), `report.py`, and `cli.py`.
- [x] Pass baseline unit tests + Codex-designed adversarial edge-case suite (14 tests covering weak-consonant onset/tail retention, exact integer sample rollback, silence/breath/phase-inverted/hybrid stereo, mono-vs-stereo consistency, non-finite CLI/API validation, `max_slice_sec` strict cap, hardlink/same-inode overwrite refusal, and Unicode NFD + case-insensitive collision guards).

### Phase 2 (Days 5–8 · Local Mac) — Verified Exporters, Optional Speaker Outlier Filter & Slim Review UI
- [x] Add shared manifest validation, canonical run-relative artifact resolution, and interprocess-locked `review_overrides.json` bound to `manifest_sha256` (`prismclean/core/review.py`).
- [x] Add optional pluggable speaker-consistency outlier filter (`prismclean/core/speaker.py`: zero-dep pure-NumPy liftered-MFCC timbre/channel proxy with full DSP metadata & limitations + lazy fail-fast `resemblyzer`/`speechbrain` neural backends + bounded-memory permutation-invariant medoid/Cauchy-IRLS/LOO scoring).
- [x] Implement & individually verify 3 concrete framework exporters (`seed-vc`, `rvc`, `f5-tts` under `prismclean/exporters/`) with transactional multi-target staging/rollback, promoted-stereo phase safety, strict F5-TTS CSV transcript validation & relocation helper (`verification_scope='source_contract_and_parser_verified'` locally; full upstream GPU training validation deferred to Phase 3 Colab).
- [x] Build slim zero-dependency Web Audit UI (`prismclean studio` in `prismclean/studio.py`) strictly for Before/After RFC 9110 Range listening (exact extraction-timeline slicing with explicit `--source-root` authorization), trim-boundary & actual retained collar inspection, and non-destructive quarantine review.
- [x] Pass 42 unit & adversarial tests (`tests/test_core.py` + `tests/test_phase2.py`, including dedicated regressions for all 7 defects identified during Codex's independent Round 2/3 adversarial audit).

### Phase 3 (Days 9–11 · Google Colab Pro GPU + Google Drive) — Public Open-Licensed Ablation Proof
- [x] Built strictly chapter-disjoint, speaker-disjoint, equal-size open-licensed benchmark harness on **LibriTTS-R `dev-clean` (CC BY 4.0)** (`benchmarks/phase3_ablation/`) and passed Codex adversarial review (all 2 P0 + 6 P1 audit items resolved and regression-tested in `tests/test_phase3_benchmark.py`).
- [x] Executed full end-to-end runtime verification on Google Colab Pro L4 (`Python 3.13.18`, `PyTorch 2.14.1+cu130`, 2026-12-18) against real upstream repositories — **3/3 PASSED** (`Plachtaa/seed-vc@51383efd`, `RVC-Project@81eed5e8`, `SWivid/F5-TTS@aed054c8`; saved in `benchmarks/phase3_ablation/results/upstream_verification_report.json`).
- [x] Completed Tier 1 default-threshold audit (`F1 = 0.741` core / `0.938` zero-dep MFCC / `0.970` Resemblyzer; `99.4%` dirty-edge padding removed; `0.000%` clip rate) and Tier 2 downstream 400-step Seed-VC fine-tuning ablation (independent ECAPA-TDNN SECS + Whisper `small.en` WER), transparently documenting both the `--speaker-filter` recommendation and single-seed speech-benchmark limitations (`benchmarks/phase3_ablation/results/`).

### Phase 4 (Days 12–14 · Launch → v2.0 Colab Original Model)
- [x] Upgrade exporter receipt metadata with verified upstream commit SHAs (`verification_scope` runtime-verified), bump package to `v1.0.0`, publish bilingual `README.md` / `README_ZH.md`, and build zero-dependency interactive GitHub Pages showcase (`docs/index.html`).
- [x] Publish public GitHub `v1.0.0` release + live GitHub Pages showcase (`https://bombtheworld.github.io/prismclean-oss/`).
- [x] `v1.1.0`: Fixed Phase 3 `core` DSP band-limited broadband-hiss blind spot (replaced whole-slice `300–6000 Hz` FFT flatness with active-frame median spectral flatness in `400–4000 Hz`, 47/47 tests passing).
- [ ] v1.5 / v2.0: Multi-seed singing-voice ablation (OpenSinger / GTSinger + RVC), then leverage Google Colab Pro GPU + Google Drive to train and publish original lightweight (`3M–8M` params) frame-level neural quality & defect-boundary model **`PrismClean-FrameGuard`** on 100% open-licensed corpora.
