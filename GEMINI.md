# PrismClean OSS — Project Agent Rules (Auto-Loaded)

Read `ARCHITECTURE.md` first whenever starting a new session in this workspace. This file ensures full continuity across conversations so no context or constraints are ever lost.

## 1. Mission & Positioning
- **Product**: Open-source **Voice Training Data Quality Gate & Non-Destructive Auto-Cutter** for TTS / Voice Cloning / Singing Voice Conversion datasets.
- **Core Pitch**: *Stop wasting GPU training runs on dirty slices* — inspect raw audio, quarantine corrupted/off-speaker/harmony-bleed clips, trim noisy heads/tails non-destructively with reversible boundaries, visually audit before/after, and export verified framework-ready datasets.
- **Scope Discipline**: Do **NOT** turn this repo back into a celebrity AI-cover / song-generation app, and do **NOT** market cross-domain GIS features in top-level user docs (keep `DatasetAdapter` cleanly extensible under the hood only).

## 2. 2+1 Adversarial Cowork Protocol (Antigravity + Codex)
- **Builder / Lead (Antigravity)**: Owns architecture implementation, CLI/UI engineering, and baseline tests.
- **Independent Adversarial Supervisor (Codex CLI via global `codex-cowork` skill)**:
  - The cowork helper may pin a model and reasoning effort; keep those values in the helper configuration rather than treating them as repository engineering rules (`~/.gemini/config/skills/codex-cowork/scripts/codex_chat.py`).
  - Role: **NOT a rubber-stamp diff reviewer.** Codex independently defines edge-case counterexamples, acceptance criteria, and spot-checks real outputs before milestones are declared done.
- **Anti-Sycophancy Iron Rule**:
  - Never flatter, blindly agree, or silently fold when the other agent disagrees.
  - Every disagreement must be backed by concrete evidence (code, math, test outputs, or real audio measurements). If proven wrong by evidence, fix it immediately; if the other agent is wrong, push back with evidence.
- **Optional Subagent (+1)**: Spawn at most 1 scoped subagent only when genuinely needed. Do **not** launch heavy multi-department `teamwork` swarms during work/internship weeks.

## 3. Quota Conservation Rule
- Protect the user's weekly quota on **both** Antigravity (Gemini) and Codex: target **>= 30% weekly reserve** before Friday EOD during work/internship weeks.
- Keep Codex cowork calls concise, purposeful, and capped to 1–2 focused rounds per milestone.

## 4. Hard Engineering & Legal Redlines
1. **Zero Copyrighted Media or Large Weights in Repo**: Never copy or commit celebrity audio (from any legacy personal archive), raw `.mp4`/`.wav` datasets, or `.pth`/`.ckpt` weights into this repository. All demos and ablation benchmarks must use open-licensed public corpora (e.g., LibriTTS-R, VCTK, OpenSinger, GTSinger, M4Singer) or user-recorded original audio.
2. **Non-Destructive & Reversible Trimming**: Never overwrite source audio. Always preserve safety padding around VAD and trimmed boundaries (`trim_pad_sec`, default 60ms) to avoid swallowing weak consonants/tails, record exact integer sample offsets (`raw_start_samp`, `raw_end_samp`, `trim_head_samp`, `trim_tail_samp`, `trimmed_start_samp`, `trimmed_end_samp`, `sample_rate`) alongside readable `*_sec` timestamps in `manifest.json`, and allow sample-accurate rollback/re-export.
3. **Transparent, Configurable Scoring (No Pseudoscience)**: Publish exact feature formulas, physical intuition, and known limitations in docs and manifest. Never present uncalibrated heuristic thresholds as universal ground truth; keep every threshold user-configurable.
4. **No Fake Framework Compatibility**: Never claim an exporter supports a training framework (e.g., `GPT-SoVITS`, `F5-TTS`, `RVC`, `Seed-VC`, `CosyVoice`) based solely on folder layout. Every claimed exporter must be validated individually against that framework's real dataset loader / schema contract.
5. **Legacy Backup Untouched**: Never modify or delete legacy checkpoints or archives outside this repository.
