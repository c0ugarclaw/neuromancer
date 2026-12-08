<div align="center">

  <img src="assets/neuromancer_logo.svg" alt="NEUROMANCER" width="1000" />

  <br /><br />

  **A Lightweight, From-Scratch Machine Learning Library**

  <p>
    <img src="https://img.shields.io/badge/Rust-000000?style=for-the-badge&logo=rust&logoColor=fb923c" alt="Rust" />
    <img src="https://img.shields.io/badge/Python-000000?style=for-the-badge&logo=python&logoColor=38bdf8" alt="Python" />
    <img src="https://img.shields.io/badge/License-MIT-000000?style=for-the-badge&logoColor=fde047" alt="MIT License" />
  </p>

  [Overview](#-overview) •
  [Features](#-features) •
  [Quickstart](#-quickstart) •
  [Structure](#-structure)

</div>

---

### ◈ Overview

**NEUROMANCER** is a minimal machine learning library built from scratch to keep core ML algorithms transparent, lightweight, and easy to understand—without heavy external deep-learning frameworks.

- **⚡ Clean & Lightweight** — Focused on core math, matrix operations, and readable implementations.
- **🧠 Built From Scratch** — Fundamental ML models, loss functions, and optimization loops written directly without PyTorch or TensorFlow.
- **🔧 Modular Design** — Easy to inspect, extend, and experiment with on custom datasets.

---

### ❖ Features

| Component | Description |
| :--- | :--- |
| **Core Math / Tensors** | Basic array operations, dot products, broadcasting, and activation functions |
| **Classical ML** | Linear & logistic regression, clustering, and distance-based classifiers |
| **Neural Primitives** | Dense layers, forward/backward passes, and gradient descent optimizers |
| **Metrics & Utils** | Train/test splitting, normalization, and evaluation metrics |

---

### ▸ Quickstart

```bash
# Clone the repository
git clone [https://github.com/c0ugarclaw/neuromancer.git](https://github.com/c0ugarclaw/neuromancer.git)
cd neuromancer

# Build / install locally
cargo build --release   # if using Rust
pip install -e .        # if using Python
