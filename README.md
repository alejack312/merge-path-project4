# Merge Big and Batch Sort Small (HPCA Project 4)

CUDA implementations of GPU Merge Path (Green, McColl & Bader, ICS 2012).
Team: Koshik Seeburrun, Alejandro Jackson. Sorbonne Universite, UM5IN952.

## Environment

Fill these in from the GPU host session (paste the tool output, nothing else).

- GPU name:
- Compute capability (SM):
- Driver version:
- `nvcc --version` release line:
- Host used:
- Date:
- Build line: `make SM=XX probe`
- Build line without make: `nvcc -O3 -std=c++17 -lineinfo -arch=sm_XX -Icommon src/probe.cu -o probe`

## Build

Find the SM value with `nvidia-smi --query-gpu=name,compute_cap --format=csv`
(compute capability 7.5 becomes `SM=75`). The Makefile refuses to build
without `SM`. Run `./probe`; it must print the GPU line and `PASS`.

Never paste credentials, tokens or host passwords into this file or into
any output you commit.
