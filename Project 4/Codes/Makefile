# Project 4: Merge Big and Batch Sort Small — Sorbonne Universite M2 HPCA
# Override target GPU architecture if needed, e.g.: make ARCH=sm_75
NVCC     := nvcc
ARCH     ?= sm_89
NVFLAGS  := -O3 -arch=$(ARCH)

TARGETS  := part1 part2 part3

.PHONY: all run clean

all: $(TARGETS)

part1: part1_merge_small.cu common.cuh timer.h
	$(NVCC) $(NVFLAGS) part1_merge_small.cu -o part1

part2: part2_batch_merge_sort.cu common.cuh timer.h
	$(NVCC) $(NVFLAGS) part2_batch_merge_sort.cu -o part2

part3: part3_merge_big.cu common.cuh timer.h
	$(NVCC) $(NVFLAGS) part3_merge_big.cu -o part3

run: all
	./part1
	./part2
	./part3

clean:
	rm -f $(TARGETS) *.csv
