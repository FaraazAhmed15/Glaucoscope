# Project rules for Claude Code

GlaucoScope: explainable glaucoma screening support. Source of truth: `docs/DESIGN.md`.

## Rules
- Follow `docs/DESIGN.md`. If something conflicts or is unclear, ask before changing the design.
- Work on ONE task at a time (task IDs like P1.7). Propose a short plan first, then implement.
- Every module gets tests (pytest). Run tests and fix failures before reporting done.
- Python 3.11, PyTorch, segmentation_models_pytorch, timm, FastAPI, Pydantic v2, Chroma.
- Hardware: RTX 3050 6 GB. Use settings in `configs/hardware.yaml` (AMP, small batches, gradient accumulation).
- Never invent datasets, metrics, or results. Report only numbers produced by code that was actually run.
- Split data by patient, never by image. Tune thresholds on validation only, never on external test sets.
- Safety: the vision pipeline decides risk; the LLM only explains. Never output a diagnosis claim. Always include the disclaimer.
- No secrets in git. Config via env vars (`.env.example`). No patient data, no image persistence.
- Keep code typed, small, and readable. Explain non-obvious ML choices in comments or docs.
- Do not commit large data or model weights.
