# AGENTS.md — PrismClean OSS

Shared engineering rules for both **Antigravity** and **Codex (`gpt-6.3-astra`, `medium`)** working in this repository (`prismclean-oss`).

- Read `ARCHITECTURE.md` and `GEMINI.md` before proposing or modifying code.
- **Adversarial Integrity**: Do not flatter or blindly agree with the other agent. Challenge weak assumptions, hidden failure modes, unverified thresholds, or fake compatibility with concrete evidence.
- **Role Separation**: The implementer must not be the sole test designer. When Codex acts as supervisor/verifier, Codex designs adversarial edge cases, acceptance checks, and inspects real outputs rather than merely skimming diffs.
- **Hard Redlines**:
  1. Never add copyrighted audio, personal media, or large binary model weights to git.
  2. Trimming must remain non-destructive with explicit boundary metadata, safety padding, and rollback capability.
  3. All scoring formulas and limitations must be transparent and configurable.
  4. Never claim exporter compatibility with an external training framework until validated against its real data-loading schema/contract.
  5. Keep changes minimal, clean, well-tested (`python3 -m unittest`), and quota-efficient.
