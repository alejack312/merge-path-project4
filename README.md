# Merge Big and Batch Sort Small (HPCA Project 4)

CUDA implementations of GPU Merge Path (Green, McColl & Bader, ICS 2012).
Team: Koshik Seeburrun, Alejandro Jackson. Sorbonne Universite, UM5IN952.

## Environment

Recorded from the GPU host session on 2026-12-02 (raw output in `.planning/phases/01-environment-code-inventory/host-session.log`).

- GPU name: Tesla T4
- Compute capability (SM): 7.5 (`SM=75`)
- Driver version: 580.82.07
- `nvcc --version` release line: Cuda compilation tools, release 13.0, V13.0.88
- Host used: Google Colab, T4 GPU runtime
- Date: 2026-12-02
- Build line: `make SM=75 probe`
- Build line without make: `nvcc -O3 -std=c++17 -lineinfo -arch=sm_75 -Icommon src/probe.cu -o probe`

## Build

Find the SM value with `nvidia-smi --query-gpu=name,compute_cap --format=csv`
(compute capability 7.5 becomes `SM=75`). The Makefile refuses to build
without `SM`. Run `./probe`; it must print the GPU line and `PASS`.

Never paste credentials, tokens or host passwords into this file or into
any output you commit.
