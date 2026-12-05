# GlaucoScope

Open-source, explainable glaucoma **screening support** from retinal fundus images.
Segmentation + cup-to-disc ratio, calibrated risk with uncertainty, Grad-CAM, and a cited plain-language report (RAG).

> Research and educational use only. Not a medical device. Not a diagnosis.

## Status
Phase 0: setup (in progress). See `docs/DESIGN.md` for the full design.

## Quickstart (dev)
```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
# 1) install the CUDA build of PyTorch from https://pytorch.org (pick your OS/CUDA)
# 2) then:
pip install -r requirements.txt -r requirements-dev.txt
make gpu-check
make test
```

## Repository layout
See `docs/DESIGN.md` section 13.

## License
MIT (see `LICENSE`). Dataset licenses differ: see `docs/DATA_LICENSES.md`.
