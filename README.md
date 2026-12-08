<div align="center">

  <img src="assets/neuromancer_logo.svg" alt="NEUROMANCER" width="680" />

  <br /><br />

  **Physics-Informed Subsurface Modeling & Geophysical Inversion Engine**

  <p>
    <img src="https://img.shields.io/badge/Rust-000000?style=for-the-badge&logo=rust&logoColor=fb923c" alt="Rust" />
    <img src="https://img.shields.io/badge/Python-000000?style=for-the-badge&logo=python&logoColor=38bdf8" alt="Python" />
    <img src="https://img.shields.io/badge/PyTorch-000000?style=for-the-badge&logo=pytorch&logoColor=ee4c2c" alt="PyTorch" />
    <img src="https://img.shields.io/badge/WebAssembly-000000?style=for-the-badge&logo=webassembly&logoColor=654ff0" alt="WebAssembly" />
    <img src="https://img.shields.io/badge/License-MIT-000000?style=for-the-badge&logoColor=fde047" alt="MIT License" />
  </p>

  [Overview](#-overview) •
  [Capabilities](#-capabilities) •
  [Quickstart](#-quickstart) •
  [Architecture](#-architecture)

</div>

---

### ◈ Overview

**NEUROMANCER** bridges classical geophysical inverse theory with modern scientific computing. Built for speed, numerical stability, and reproducibility, it transforms noisy subsurface measurements into high-resolution geological models.

- **⚡ Deterministic Core** — Zero-cost abstractions and SIMD-friendly numerical kernels written in Rust.
- **🧠 Physics-Constrained ML** — Neural operators coupled with forward-modeling operators for regularized subsurface recovery.
- **🧭 Exploration Ready** — Tailored for mineral mapping, potential field profiling, and multi-parameter inversion.

---

### ❖ Capabilities

| Module | Description | Stack |
| :--- | :--- | :--- |
| **`nm-core`** | Damped least-squares, Tikhonov regularization & sparse matrix solvers | `Rust` `ndarray` `Rayon` |
| **`nm-forward`** | 1D/2D synthetic forward operators for seismic & potential fields | `Rust` `Python` |
| **`nm-neural`** | Physics-informed neural inversion & uncertainty quantification | `Python` `PyTorch` |
| **`nm-wasm`** | Browser-native interactive telemetry & live inversion sandbox | `WebAssembly` `JS` |

---

### ▸ Quickstart

```bash
# Clone the repository
git clone [https://github.com/c0ugarclaw/neuromancer.git](https://github.com/c0ugarclaw/neuromancer.git)
cd neuromancer

# Build the Rust numerical engine
cargo build --release

# Install Python bindings & ML pipeline
pip install -e .
