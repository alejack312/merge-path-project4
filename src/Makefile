# Project 4: Merge Big and Batch Sort Small — Sorbonne Universite M2 HPCA
# Override target GPU architecture if needed, e.g.: make ARCH=sm_75
NVCC     := nvcc
ARCH     ?= sm_89
NVFLAGS  := -O3 -arch=$(ARCH)

TARGETS  := part1 part2 part3 check_and_time

.PHONY: all run verify sanitize sweep clean

all: $(TARGETS)

part1: part1_merge_small.cu common.cuh timer.h
	$(NVCC) $(NVFLAGS) part1_merge_small.cu -o part1

part2: part2_batch_merge_sort.cu common.cuh timer.h
	$(NVCC) $(NVFLAGS) part2_batch_merge_sort.cu -o part2

part3: part3_merge_big.cu common.cuh timer.h
	$(NVCC) $(NVFLAGS) part3_merge_big.cu -o part3

check_and_time: check_and_time.cu part1_merge_small.cu part2_batch_merge_sort.cu part3_merge_big.cu common.cuh timer.h
	$(NVCC) $(NVFLAGS) -std=c++17 -lineinfo check_and_time.cu -o check_and_time

# Edge cases for Q1, Q2a, Q2b and Q3 against std::merge / std::sort
verify: check_and_time
	./check_and_time --verify

# Same checks at small sizes under memcheck, racecheck and synccheck
sanitize: check_and_time
	for t in memcheck racecheck synccheck; do  compute-sanitizer --tool $$t --error-exitcode 1 ./check_and_time --verify --quick || exit 1; done

# Warm-up + median-of-20 timing, forward then reverse order, into sweep_<q>.csv
sweep: check_and_time
	for q in q1 q2a q2b q3; do  ./check_and_time --sweep $$q --csv sweep_$$q.csv &&  ./check_and_time --sweep $$q --reverse --csv sweep_$$q.csv || exit 1; done

run: all
	./part1
	./part2
	./part3

clean:
	rm -f $(TARGETS) *.csv
