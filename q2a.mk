# Q2a fragment. Use with the main Makefile:
#   make -f Makefile -f q2a.mk SM=75 q2a
q2a: src/q2a_merge_small_batch.cu common/*.h common/*.cuh
	$(NVCC) $(FLAGS) src/q2a_merge_small_batch.cu -o q2a

.PHONY: q2a
