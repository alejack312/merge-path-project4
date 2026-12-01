# Build for the GPU host. SM has no default on purpose: a wrong arch guess
# gives silent slowdowns or "no kernel image" errors.
#   Find it: nvidia-smi --query-gpu=name,compute_cap --format=csv
#   Then:    make SM=75 probe      (compute capability 7.5 -> 75)
# Hopper-or-newer hosts: the course form is -arch=compute_80 -code=sm_YY;
# override with: make SM=90 FLAGS="-O3 -std=c++17 -lineinfo -arch=compute_80 -code=sm_90 -Icommon" probe
NVCC ?= nvcc
SM   :=
FLAGS := -O3 -std=c++17 -lineinfo -arch=sm_$(SM) -Icommon

ifeq ($(filter clean,$(MAKECMDGOALS)),)
ifeq ($(strip $(SM)),)
$(error SM not set: run nvidia-smi --query-gpu=name,compute_cap --format=csv, then make SM=75 for 7.5)
endif
endif

all: probe

probe: src/probe.cu common/*.h common/*.cuh
	$(NVCC) $(FLAGS) src/probe.cu -o probe

clean:
	rm -f probe

.PHONY: all clean
