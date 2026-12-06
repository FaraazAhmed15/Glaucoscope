# GlaucoScope

Open-source, explainable glaucoma **screening support** from retinal fundus images.

Segmentation and cup-to-disc ratio, calibrated risk with uncertainty, Grad-CAM, and a cited plain-language report using retrieval-augmented generation (RAG).

> **Research and educational use only. Not a medical device. Not a diagnosis.**

## Status

**Phase 0: Setup (in progress).**

See [`docs/DESIGN.md`](docs/DESIGN.md) for the full design.

## Quickstart (Development)

GlaucoScope is developed on Windows using WSL2 and Ubuntu for Python and GPU-accelerated machine learning.

### 1. Open Ubuntu

From Windows PowerShell, run:

```powershell
wsl -d Ubuntu
```

Navigate to the project directory if necessary:

```bash
cd /mnt/c/Dev/glaucoscope-phase0/glaucoscope
```

### 2. Activate the Linux Python environment

```bash
source .venv-linux/bin/activate
```

If the environment has not been created yet, create it first:

```bash
python3.11 -m venv .venv-linux
source .venv-linux/bin/activate
python --version
python -m pip --version
```

### 3. Install PyTorch

Install the PyTorch packages selected for the project's Linux environment:

```bash
python -m pip install torch torchvision torchaudio
```

Verify that PyTorch can access the GPU:

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.version.cuda); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'Not detected')"
```

### 4. Run the GPU check and tests

If the project dependencies and Makefile targets are configured:

```bash
make gpu-check
make test
```

Alternatively, run the GPU verification script directly:

```bash
python scripts/check_gpu.py
```

Review any errors before proceeding with training.

## Repository Layout

See section 13 of [`docs/DESIGN.md`](docs/DESIGN.md) for the planned repository layout.

## License

This project is licensed under the MIT License. See [`LICENSE`](LICENSE).

Dataset licenses and usage restrictions differ. See [`docs/DATA_LICENSES.md`](docs/DATA_LICENSES.md) before downloading or using any dataset.

## Verified Development Environment

The following environment details have been verified during initial setup.

| Component | Configuration |
|---|---|
| Host operating system | Windows |
| Linux environment | Ubuntu 26.04 LTS on WSL2 |
| IDE | Visual Studio Code |
| Python | 3.11.18 |
| Python environment | `.venv-linux` |
| PyTorch | 2.15.0+cu132 |
| PyTorch CUDA runtime | 13.2 |
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU |
| GPU memory | 6 GB VRAM |
| CUDA availability in PyTorch | `True` |

GPU detection confirms that PyTorch can access the GPU. It does not establish model accuracy, clinical validity, or readiness for clinical deployment.

## Development Environment: Windows + WSL2 + Ubuntu

### Why We Use Ubuntu

GlaucoScope uses Ubuntu through Windows Subsystem for Linux 2 (WSL2) for AI development and model training.

During the initial Windows setup, Windows Smart App Control blocked PyTorch native DLLs under the active code-integrity policy. This prevented PyTorch from importing successfully in the Windows Python environment.

To keep Windows security enabled and provide a separate Linux development environment, we use Ubuntu on WSL2.

### Development Architecture

- **Host OS:** Windows
- **Linux environment:** Ubuntu 26.04 LTS on WSL2
- **IDE:** Visual Studio Code
- **Python:** Python 3.11 in a Linux virtual environment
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

Open Windows PowerShell and run:

```powershell
wsl -d Ubuntu
```

Check the Linux environment and GPU access:

```bash
lsb_release -a
python3 --version
nvidia-smi
```

If `nvidia-smi` is not found, try:

```bash
/usr/lib/wsl/lib/nvidia-smi
```

### Python Environment

Create and activate the dedicated Linux virtual environment from the GlaucoScope project directory:

```bash
python3.11 -m venv .venv-linux
source .venv-linux/bin/activate
python --version
python -m pip --version
```

Install the Linux-compatible PyTorch build selected for the project and verify GPU access before installing the remaining project dependencies.

```bash
python -m pip install torch torchvision torchaudio
```

Verify the installation:

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.version.cuda); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'Not detected')"
```

## GPU Benchmark and Tests
python scripts/check_gpu.py
make test

### Important Notes

- Windows and Ubuntu use separate Python installations and virtual environments.
- Do not activate the Windows `.venv` from Ubuntu.
- Use `.venv-linux` for Linux development.
- Use `python -m pip` to run pip through the active Python interpreter.
- Do not install a separate Linux NVIDIA display driver inside WSL2. Use the NVIDIA driver installed on Windows.
- The CUDA version reported by `nvidia-smi` is not necessarily the CUDA runtime version used by PyTorch.
- The RTX 3050 has limited VRAM, so training may require smaller batch sizes, image sizes, or gradient accumulation.
- GPU detection confirms environment access, not model accuracy or clinical readiness.
- Windows Smart App Control remains enabled; this setup does not require disabling it.
- For intensive training, storing the repository in the Linux filesystem (for example, under `~/projects/`) may improve file I/O performance compared with accessing files under `/mnt/c/`.

## Project Scope and Safety

GlaucoScope is intended for research and educational exploration of explainable glaucoma screening support using retinal fundus images.

The planned system includes:

- Optic disc and optic cup segmentation.
- Cup-to-disc ratio estimation.
- Risk prediction with calibration and uncertainty estimation.
- Grad-CAM visual explanations.
- Cited, plain-language reports using retrieval-augmented generation (RAG).

Research outputs must not be presented as definitive diagnoses. Clinical use requires appropriate clinical validation, safety evaluation, and regulatory review before deployment.

**GlaucoScope is not a medical device and is not intended to diagnose disease.**
