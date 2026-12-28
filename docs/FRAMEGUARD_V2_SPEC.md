# PrismClean-FrameGuard v2.0 — Research Contract & Pilot Spec

> Jointly designed via Antigravity + Codex adversarial review (2026-12-27).
> Provisional paper title: **FrameGuard: Stereo-Aware Defect Localization and Risk-Controlled Boundary Preservation for Vocal Training Data Curation**

## 1. Non-Negotiable Architecture Rules (P0)

1. **Factorized Decision Heads (NEVER trim on `clean_vocal`)**:
   - **Head A — Vocal Activity (`vocal_activity`, `p_vocal`)**: Is intended vocal content present, *including damaged/clipped/noisy vocal or weak unvoiced consonants (`/s/`, `/f/`, `/t/`, `/k/`) and expressive breathy singing*?
     - Trimming boundaries are derived **exclusively** from `p_vocal` using risk-controlled hysteresis + PrismClean's non-destructive safety collar (`trim_pad_sec`, default 60 ms).
   - **Head B — Independent Frame Defects (4 initial heads in Pilot)**:
     - `clipping`: hard, soft, asymmetric, or **pre-attenuated historical flat-top clipping**.
     - `additive_noise`: stationary/intermittent broadband noise, hiss, mechanical hum, babble.
     - `low_frequency_rumble`: sub-120 Hz rumble, wind bursts, mic handling, mains hum (distinct from clean bass singing).
     - `interference`: competing speaker, panned/centered accompaniment bleed, backing harmony.
   - **Deferred until after Pilot Go/No-Go Gate**: `reverberation`, dedicated `separation_artifact` training head, learned clip-level quality pooling, student distillation, and production CLI replacement.
   - **Masked Supervision**: Every frame `t` and task `c` carries an explicit validity mask `m_{t,c} in [0, 1]`. Missing or ambiguous supervision (`m_{t,c} = 0`) never silently becomes a negative label:
     $$L = \frac{\sum_{t,c} m_{t,c}\,\mathrm{BCE}(p_{t,c}, y_{t,c})}{\max(1, \sum_{t,c} m_{t,c})}$$

2. **Canonical 50 Hz Alignment Contract (Zero Off-by-One Drift)**:
   - Canonical decision bin `i` covers `[20i, 20(i+1))` ms with center `20i + 10` ms.
   - Canonical frame count for any waveform of length `N_src` at integer sample rate `sr_src`:
     $$T = \left\lceil \frac{50 \cdot N_{\text{src}}}{\text{sr}_{\text{src}}} \right\rceil = \frac{50 \cdot N_{\text{src}} + \text{sr}_{\text{src}} - 1}{\text{sr}_{\text{src}}}$$
   - **Stream 1 (WavLM-Base+, 16 kHz)**: CNN frontend has `R = 400` samples (25 ms) and stride `S = 320` samples (20 ms). Left padding is fixed at `40` samples (`2.5 ms`) and right padding is `max(0, 320 * T - N_16k + 40)`, guaranteeing exact center `320i + 160` (`20i + 10` ms) and exact output length `T`.
   - **Stream 2 (18-D Stereo & Full-Band Physics, native + 24 kHz)**: Analysis window `600` samples (25 ms), hop `480` samples (20 ms), `left_pad = 60` samples (`2.5 ms`), `right_pad = max(0, 480 * T - N_24k + 60)`, plus a `2400`-sample (100 ms) centered context window for `<120 Hz` and `120–300 Hz` low-frequency features.
   - **Pre-Resample Clipping Integrity**: Peak, crest, hard-clip fraction, and flat-top plateau fraction are computed on the **native decoded stereo waveform before resampling or normalization**, then mapped onto the canonical `T` bins so sinc resampling cannot erase historical flat-top clipping.
   - **Anti-Phase Mid-Cancellation Policy**: When `L ≈ -R` causes Mid collapse (`side_rms > 1.5 * mid_rms` and `lr_corr < -0.5`, or `mid_rms < 0.25 * max(L_rms, R_rms)`), Stream 1 automatically selects the stronger original channel (`L` or `R`) while Stream 2 preserves full stereo physics (`lr_corr`, `log_side_mid_ratio`), and the choice is logged in metadata.

3. **Zero Core Dependency Creep**:
   - `prismclean/frameguard/` uses **pure Python + NumPy only** (shared identically between training and inference).
   - PyTorch, Transformers, SoundFile, and evaluation separators live strictly under `training/frameguard/`.
   - No audio datasets or model weights are ever committed to Git.

## 2. Supervision, Anti-Leakage & Anti-Shortcut Protocol

- **Silver Vocal Activity (Training)**: Generated strictly on **uncorrupted** studio-clean waveforms BEFORE any corruption, using text-conditioned CTC forced alignment (`facebook/wav2vec2-base-960h` Viterbi alignment, preserving weak unvoiced consonants) fused with a high-SNR clean acoustic envelope; disagreement frames around boundaries receive `m_{t,0} = 0`. **Silero VAD is excluded from training supervision** so it remains an unbiased baseline.
- **Severity-Aware Defect Targets**: Store `intervention_mask`, `severity_mask`, `target_mask`, and `validity_mask` separately. Clipping targets derive from actual pre-clipping sample excursions (not blindly the whole segment); additive noise targets verify local noise floor / SNR.
- **Anti-Leakage Groups**: Split *before* generating any derived audio by `(speaker_id, singer_id, book_or_session_id, song_id, noise_source_id, separator_family_id)`. Audit MUSAN `speech` against LibriVox/LibriTTS overlap (exclude MUSAN `speech` LibriVox overlap from LibriTTS experiments or restrict interference to verified speaker-disjoint LibriTTS speakers + MUSAN `music`/`noise`).
- **Anti-Shortcut Countermeasures**:
  - MUSAN is 16 kHz while LibriTTS-R is 24 kHz. Explicitly randomize effective bandwidth (low-pass clean 24 kHz speech to 16 kHz / 8 kHz on a controlled subset; include full-band 24 kHz corruptions), mono vs legitimate stereo ambience, loudness, EQ, and clean hard negatives (belting, bass voices, vocal fry, sustained `/s/`, clean compression/limiting without clipping).
  - Run a mandatory **Shortcut Audit** (linear probe using only bandwidth/RMS/stereo-width metadata) before GPU training; fail loudly if metadata alone achieves ROC-AUC > 0.65 on defect labels.

## 3. Three Independent Evaluation Suites

| Suite | Corpus (100% Open-Licensed) | Research Question |
| :--- | :--- | :--- |
| **E1 — Controlled & Bandwidth-Balanced Speech** | Speaker-disjoint LibriTTS-R `test-clean` (CC BY 4.0) + held-out MUSAN files + held-out corruption recipes (including bandwidth-balanced control) | Can the model localize known defects without bandwidth/channel shortcuts? |
| **E2 — Natural Singing OOD** | Untouched VocalSet (CC BY 4.0) | Does the model avoid false rejections on legitimate vibrato, belting, breathy singing, and bass notes? |
| **E3 — Real Separated Vocals** | Authorized mixtures (held-out VocalSet/LibriTTS-R vocals + held-out MUSAN music, CC BY 4.0) processed through **two real open-source neural separators** (e.g., Demucs `htdemucs` + Open-Unmix `umxhq`, MIT), holding out at least one separator family unseen | Does the dual-stream architecture actually improve defect localization and safe trimming under real source-separation artifacts? |

## 4. Staged Pilot & 194 CU Colab Pro L4 Budget Allocation

| Phase | Purpose | L4 Budget | Approx. CU |
| :--- | :--- | ---: | ---: |
| **Step 1–2** | Smoke overfit + interrupt/resume test + 200-step L4 throughput profiler | 2 h | ~5.5 CU |
| **Step 3 (Pilot Gate)** | 10 h speech pilot: `PhysicsOnlyCNN` vs `Frozen Mono WavLM` vs `Frozen Dual-Stream FrameGuard` vs `v1.1 DSP` & `Silero VAD` on E1/E2/E3 | 6 h | ~16.6 CU |
| **Step 4 (Conditional)** | Scale to full `train-clean-100`, separator augmentation, partial WavLM unfreezing, ablations A–E | 24 h | ~66.5 CU |
| **Step 5 (Conditional)** | Direct-supervised vs KD Student (`FrameGuard-Lite`, ~3.0M–3.4M params, <15 MB ONNX) | 10 h | ~27.7 CU |
| **Step 6 (Conditional)** | Downstream Seed-VC matched-arm ablation (`D0–D5`) + multi-seed replication + reserve | 28 h | ~77.7 CU |

### Step 3 Pilot Go/No-Go Gate (Must Pass Before Scaling)
1. Dual-Stream beats Frozen Mono WavLM by `>= +3.0` percentage points Defect Macro-F1 on real separated vocals (E3) OR yields a clear gain on risk-controlled contamination removal at matched `VocalLossRate <= epsilon`.
2. No material increase in weak-consonant / head-tail vocal loss over PrismClean v1.1 DSP.
3. No systematic clean-singing rejection on untouched VocalSet (E2).
4. Minimal degradation on the E1 bandwidth-balanced control subset (Shortcut Audit passed).
5. Measured L4 throughput confirms remaining phases fit comfortably inside the reserved Colab CU budget.
