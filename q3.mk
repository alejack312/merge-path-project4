# Q3 fragment. Use with the main Makefile:
#   make -f Makefile -f q3.mk SM=75 q3
#   make -f Makefile -f q3.mk SM=75 q3_sanitize
q3: src/q3_merge_large.cu src/*.cuh common/*.h common/*.cuh
	$(NVCC) $(FLAGS) src/q3_merge_large.cu -o q3

q3_sanitize: q3
	compute-sanitizer --tool memcheck --error-exitcode 1 ./q3 --verify --quick
	compute-sanitizer --tool racecheck --error-exitcode 1 ./q3 --verify --quick
	compute-sanitizer --tool synccheck --error-exitcode 1 ./q3 --verify --quick

.PHONY: q3 q3_sanitize
