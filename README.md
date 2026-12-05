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

make gpu-check
make test
```

## Repository layout
See `docs/DESIGN.md` section 13.

## License
MIT (see `LICENSE`). Dataset licenses differ: see `docs/DATA_LICENSES.md`.

## Python installed
python 3.11.9

## PyTorch
CUDA 13.2 pyTorch



## Development Environment: Windows + WSL2 + Ubuntu

### Why we use Ubuntu

GlaucoScope uses Ubuntu through Windows Subsystem for Linux 2 (WSL2) for AI development and model training.

During the initial Windows setup, Windows Smart App Control blocked PyTorch native DLLs because they did not meet the active code-integrity policy. This prevented PyTorch from importing successfully.

To keep Windows security enabled and provide a separate Linux development environment, we use Ubuntu on WSL2.

### Development architecture

- **Host OS:** Windows
- **Linux environment:** Ubuntu on WSL2
- **IDE:** Visual Studio Code
- **Python:** Python 3.11 (Linux virtual environment)
- **Deep learning framework:** PyTorch
- **GPU:** NVIDIA GeForce RTX 3050 Laptop GPU, 6 GB VRAM
- **GPU acceleration:** CUDA through the NVIDIA driver exposed to WSL2

### Why WSL2?

- Provides a Linux environment without dual-booting or replacing Windows.
- Supports Linux-compatible Python and machine-learning packages.
- Allows compatible applications to access the NVIDIA GPU for accelerated training.
- Keeps the Linux Python environment separate from the Windows Python environment.
- Avoids relying on the Windows PyTorch DLLs blocked by the initial security policy.

### Start Ubuntu

Open PowerShell and run:

```powershell
wsl -d Ubuntu
```

Check the Linux environment and GPU access:

```bash
lsb_release -a
python3 --version
nvidia-smi
```

### Python environment

Create and activate a dedicated Linux virtual environment from the GlaucoScope project directory:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python --version
python -m pip --version
```

Install the Linux-compatible PyTorch build selected for the project and verify GPU access before installing the remaining project dependencies.

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.version.cuda); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'Not detected')"
```

### Important notes

- Windows and Ubuntu use separate Python installations and virtual environments.
- Do not activate the Windows `.venv` from Ubuntu.
- Use `python -m pip` to run pip through the active Python interpreter.
- Do not install a separate Linux NVIDIA display driver inside WSL2; use the NVIDIA driver installed on Windows.
- The CUDA version reported by `nvidia-smi` is not necessarily the CUDA runtime version used by PyTorch.
- The RTX 3050 has limited VRAM, so training may require smaller batch sizes and image sizes.
- Successful GPU detection confirms environment access, not clinical readiness or model accuracy.
- Windows Smart App Control remains enabled; this setup does not require disabling it.
