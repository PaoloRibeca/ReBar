# Makefile -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# Builds the integrator of the multi-point factors (MPFs) of d3 and d4, the tropical sampler with leaf integration as
# the H200 runs of d4 and of the d3 recomputation used it: the production driver rebar-integrate.mpf-cpu (host build:
# emulated device) and rebar-integrate.mpf-gpu (CUDA build: the device program of src/d3dev.h with 8 points, 20
# surrogate lines, 6 mixture components and the leaf tables), and the host reference rebar-integrate.mpf-ref.  The
# code is that of the packages that made the runs, token for token but for comments and some messages rewritten for
# the public tree (IMPORTED.sha256); the packages called the programs d3prod, d3prod-gpu and trop3p: the build makes
# those names links to the present programs.  The host code is compiled with -ffp-contract=off (no FMA contraction) and the device with --fmad=false: the emulated device then
# reproduces the host reference's per-sample weights bit for bit, and the GPU differs only by its libm.
#
# This program was designed and developed by the author(s),
# with the assistance of the following AI tool(s):
#   2026 Claude (Anthropic).
# The final logic and implementation were reviewed and verified in
# their entirety by the author(s).
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
#
#   make cpu        bin/rebar-integrate.mpf-cpu          (host compiler + OpenMP; device emulated on the host)
#   make ref        bin/rebar-integrate.mpf-ref          (the host reference alone)
#   make gpu        bin/rebar-integrate.mpf-gpu$(TAG)    (CUDA; backends cuda, emu, emu-nvcc); fails without nvcc
#   make info       print the configuration
#
# Their names in the packages, bin/d3prod, bin/trop3p and bin/d3prod-gpu$(TAG), are links to them.  The kernel table
# of the runs is instanton/tropical's build/s3-h025.bin (make -C ../../instanton/tropical table; SHA-256
# b6d86d4b...), and for the reduced units its extension to r = 24, build/s3-h025-r24.bin (table-r24); the leaf
# tables are written by ../radial.  Variables: NVCC (default: nvcc on PATH), HOSTCXX (host
# compiler of the GPU build; CUDA 12.0-12.3 need gcc <= 12, 12.4-12.6 gcc <= 13; default g++), CUDA_ARCH (default
# 90 = H100/H200), MINBLOCKS (__launch_bounds__ minimum blocks per SM, default 4), TAG (binary suffix, e.g.
# TAG=-mb8 MINBLOCKS=8), CXX / CXXFLAGS (CPU build; default g++, -O2 -march=native), RBAR_INC (the include/ of
# ../tropical: Philox and its configuration; default the repository's, or include/ when it holds rbar/philox.h),
# BUILD and BIN (default build/ and bin/).
SHELL := /bin/bash
CXX       ?= g++
CXXFLAGS  ?= -O2 -march=native
HOSTCXX   ?= g++
NVCC      ?= $(shell command -v nvcc 2> /dev/null)
CUDA_ARCH ?= 90
MINBLOCKS ?= 4
TAG       ?=
BUILD     ?= build
BIN       ?= bin
RBAR_INC  ?= $(if $(wildcard include/rbar/philox.h),include,../tropical/include)
FP        = -ffp-contract=off
WARN      = -Wall -Wextra -Wno-unused-parameter -Wno-unused-function
INC       = -I$(RBAR_INC) -Isrc
HDR       = $(wildcard $(RBAR_INC)/rbar/*.h) $(wildcard src/*.h) src/trop3p.cpp src/kern.hpp

.PHONY: all cpu gpu ref info clean
all: cpu ref

cpu: $(BIN)/rebar-integrate.mpf-cpu
ref: $(BIN)/rebar-integrate.mpf-ref
gpu: $(BIN)/rebar-integrate.mpf-gpu$(TAG)

$(BIN)/rebar-integrate.mpf-cpu: src/d3prod.cpp src/emu.cpp src/cuda_stub.cpp $(HDR)
	@mkdir -p $(BIN)
	$(CXX) -std=c++17 $(CXXFLAGS) $(FP) -fopenmp $(WARN) $(INC) -o $@ src/d3prod.cpp src/emu.cpp src/cuda_stub.cpp
	@ln -sf $(notdir $@) $(BIN)/d3prod

$(BIN)/rebar-integrate.mpf-ref: src/trop3p.cpp src/kern.hpp src/leaf.h
	@mkdir -p $(BIN)
	$(CXX) -std=c++17 $(CXXFLAGS) $(FP) -Wall -Wextra $(INC) -o $@ src/trop3p.cpp
	@ln -sf $(notdir $@) $(BIN)/trop3p

GB = $(BUILD)/gpu$(TAG)
$(BIN)/rebar-integrate.mpf-gpu$(TAG): $(GB)/d3prod.o $(GB)/emu.o $(GB)/d3cuda.o
	@mkdir -p $(BIN)
	$(NVCC) -ccbin $(HOSTCXX) -arch=sm_$(CUDA_ARCH) -Xcompiler -fopenmp -o $@ $^
	@ln -sf $(notdir $@) $(BIN)/d3prod-gpu$(TAG)
$(GB)/d3prod.o: src/d3prod.cpp $(HDR)
	@mkdir -p $(GB)
	$(HOSTCXX) -std=c++17 -O2 $(FP) -fopenmp $(WARN) $(INC) -c -o $@ $<
$(GB)/emu.o: src/emu.cpp $(HDR)
	@mkdir -p $(GB)
	$(HOSTCXX) -std=c++17 -O2 $(FP) -fopenmp $(WARN) $(INC) -c -o $@ $<
$(GB)/d3cuda.o: cuda/d3cuda.cu $(HDR)
	@mkdir -p $(GB)
	@[ -n "$(NVCC)" ] || { echo "FATAL: no nvcc (set NVCC=/path/to/nvcc)"; exit 1; }
	$(NVCC) -ccbin $(HOSTCXX) -std=c++17 -O3 --fmad=false -gencode arch=compute_$(CUDA_ARCH),code=[sm_$(CUDA_ARCH),compute_$(CUDA_ARCH)] \
	  -Xptxas -v -DD3_MINBLOCKS=$(MINBLOCKS) -Xcompiler -O2,$(FP),-fopenmp $(INC) -c -o $@ $< 2> $(GB)/ptxas.log \
	  || { cat $(GB)/ptxas.log; exit 1; }
	@grep -E "registers|spill|stack" $(GB)/ptxas.log | sed 's/^/  /' || true

info:
	@echo "CXX $(CXX) ($$($(CXX) -dumpversion 2> /dev/null)); HOSTCXX $(HOSTCXX) ($$($(HOSTCXX) -dumpversion 2> /dev/null));" \
	  "NVCC $(NVCC) ($$($(NVCC) --version 2> /dev/null | tail -1)); CUDA_ARCH $(CUDA_ARCH); MINBLOCKS $(MINBLOCKS); TAG $(TAG);" \
	  "RBAR_INC $(RBAR_INC); BUILD $(BUILD); BIN $(BIN)"

clean:
	rm -f $(BIN)/rebar-integrate.mpf-cpu $(BIN)/rebar-integrate.mpf-ref $(BIN)/rebar-integrate.mpf-gpu* \
	  $(BIN)/d3prod $(BIN)/trop3p $(BIN)/d3prod-gpu* $(BUILD)/gpu*/*.o $(BUILD)/gpu*/ptxas.log
	-rmdir $(BUILD)/gpu* $(BUILD) $(BIN) 2> /dev/null
