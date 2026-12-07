# **NeuroMancer**
*by c0ugarclaw (Soham Biswas)*
## Usage
* Basic ML library which got Linear regression, Logistic regression etc.
## Features
* Custom shader written in vulkan to add GPU acceleration.
* NVIDIA and Radeon both GPU support.
* Best performance on CUDA (version = 0.19)
* Switches to CPU if GPU is not avalable
## Build Commands
* Keep the mnist_train.csv file in the examples folder and run these command.
* Or you can run the "xor.rs" file which does not require external dataset.
### For NVIDIA users
```bash
$ cargo run --features cuda --example xor
$ cargo run --features cuda --example mnist -- mnist_train.csv
```
### For all GPUs (AMD Radeon & NVIDIA & Intel Arc)
```bash
$ cargo run --example xor
$ cargo run --example mnist -- mnist_train.csv
```
### CPU backend
```bash
$ cargo run --no-default-features cuda --example xor
$ cargo run --no-default-features --example mnist -- mnist_train.csv
```
