# Makefile -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# Builds the tropical sampler of the d = 3 instanton integrals at four loops (relative order t^3, the s^3 of the
# Letter): the host reference
# trop3p (d = 1 with the closed-form kernels, d = 3 with the tabulated ones), the production driver d3prod (host
# build: emulated device; CUDA build: the device program of src/d3dev.h), the table of the d = 3 propagators
# (build/s3-h025.bin, rebuilt in seconds from the instanton library of ../numerics), and the self-contained package
# that runs on a GPU cluster.  The host code is compiled with -ffp-contract=off (no FMA contraction) and the device
# with --fmad=false: the emulated device then reproduces trop3p's per-sample weights bit for bit, and the GPU
# differs only by its libm.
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
#   make cpu        bin/d3prod             (host compiler + OpenMP; device emulated on the host)
#   make trop3p     bin/trop3p             (the host reference alone: d = 1 and d = 3 runs)
#   make table      build/s3-h025.bin      (the d = 3 propagator table: bin/table 3 160 177 0.025 65 OUT --c 1)
#   make table-r24  build/s3-h025-r24.bin  (the same extended to r = 24, 241 nodes: the reduced units of the ledger)
#   make gpu        bin/d3prod-gpu$(TAG)   (CUDA; backends cuda, emu, emu-nvcc); fails without nvcc
#   make package    build/rbar-d3trop-gpu.tar.gz (the self-contained package of the GPU runs: tools/package.sh)
#   make info       print the configuration
#
# Variables: NVCC (default: nvcc on PATH), HOSTCXX (host compiler of the GPU build; CUDA 12.0-12.3 need gcc <= 12,
# 12.4-12.6 gcc <= 13; default g++), CUDA_ARCH (default 90 = H100/H200), MINBLOCKS (__launch_bounds__ minimum
# blocks per SM, default 4), TAG (binary suffix, e.g. TAG=-mb8 MINBLOCKS=8), CXX / CXXFLAGS (CPU build; default
# g++, -O2 -march=native); RBAR_INC (the integrator's include/: Philox and its configuration) and INST (the
# instanton library inst.hpp, inst.cpp) default to the repository's, or to include/ and inst/ in a package.
SHELL := /bin/bash
CXX      ?= g++
CXXFLAGS ?= -O2 -march=native
HOSTCXX  ?= g++
NVCC     ?= $(shell command -v nvcc 2> /dev/null)
CUDA_ARCH ?= 90
MINBLOCKS ?= 4
TAG      ?=
RBAR_INC ?= $(if $(wildcard include/rbar/philox.h),include,../../integrators/tropical/include)
INST     ?= $(if $(wildcard inst/inst.hpp),inst,../numerics)
FP       = -ffp-contract=off
WARN     = -Wall -Wextra -Wno-unused-parameter -Wno-unused-function
INC      = -I$(RBAR_INC) -Isrc
HDR      = $(wildcard $(RBAR_INC)/rbar/*.h) $(wildcard src/*.h) src/trop3p.cpp src/kern.hpp

.PHONY: all cpu gpu trop3p table table-r24 package info clean
all: cpu trop3p table

cpu: bin/d3prod
trop3p: bin/trop3p
table: build/s3-h025.bin
table-r24: build/s3-h025-r24.bin
gpu: bin/d3prod-gpu$(TAG)

bin/d3prod: src/d3prod.cpp src/emu.cpp src/cuda_stub.cpp $(HDR)
	@mkdir -p bin
	$(CXX) -std=c++17 $(CXXFLAGS) $(FP) -fopenmp $(WARN) $(INC) -o $@ src/d3prod.cpp src/emu.cpp src/cuda_stub.cpp

bin/trop3p: src/trop3p.cpp src/kern.hpp
	@mkdir -p bin
	$(CXX) -std=c++17 $(CXXFLAGS) $(FP) -Wall -Wextra $(INC) -o $@ src/trop3p.cpp

bin/table: src/table.cpp src/kern.hpp $(INST)/inst.cpp $(INST)/inst.hpp
	@mkdir -p bin
	$(CXX) -std=c++17 -O2 -pthread -I$(INST) -Isrc -o $@ src/table.cpp $(INST)/inst.cpp

build/s3-h025.bin: bin/table
	@mkdir -p build
	bin/table 3 160 177 0.025 65 $@ --c 1

build/s3-h025-r24.bin: bin/table
	@mkdir -p build
	bin/table 3 160 241 0.025 65 $@ --c 1

GB = build/gpu$(TAG)
bin/d3prod-gpu$(TAG): $(GB)/d3prod.o $(GB)/emu.o $(GB)/d3cuda.o
	@mkdir -p bin
	$(NVCC) -ccbin $(HOSTCXX) -arch=sm_$(CUDA_ARCH) -Xcompiler -fopenmp -o $@ $^
$(GB)/d3prod.o: src/d3prod.cpp $(HDR)
	@mkdir -p $(GB)
	$(HOSTCXX) -std=c++17 -O2 $(FP) -fopenmp $(WARN) $(INC) -c -o $@ $<
$(GB)/emu.o: src/emu.cpp $(HDR)
	@mkdir -p $(GB)
	$(HOSTCXX) -std=c++17 -O2 $(FP) -fopenmp $(WARN) $(INC) -c -o $@ $<
$(GB)/d3cuda.o: cuda/d3cuda.cu $(HDR)
	@mkdir -p $(GB)
	@[ -n "$(NVCC)" ] || { echo "FATAL: no nvcc (set NVCC=/path/to/nvcc or CUDA_MODULE=... for the launch script)"; exit 1; }
	$(NVCC) -ccbin $(HOSTCXX) -std=c++17 -O3 --fmad=false -gencode arch=compute_$(CUDA_ARCH),code=[sm_$(CUDA_ARCH),compute_$(CUDA_ARCH)] \
	  -Xptxas -v -DD3_MINBLOCKS=$(MINBLOCKS) -Xcompiler -O2,$(FP),-fopenmp $(INC) -c -o $@ $< 2> $(GB)/ptxas.log \
	  || { cat $(GB)/ptxas.log; exit 1; }
	@grep -E "registers|spill|stack" $(GB)/ptxas.log | sed 's/^/  /' || true

package:
	bash tools/package.sh

info:
	@echo "CXX $(CXX) ($$($(CXX) -dumpversion 2> /dev/null)); HOSTCXX $(HOSTCXX) ($$($(HOSTCXX) -dumpversion 2> /dev/null));" \
	  "NVCC $(NVCC) ($$($(NVCC) --version 2> /dev/null | tail -1)); CUDA_ARCH $(CUDA_ARCH); MINBLOCKS $(MINBLOCKS); TAG $(TAG);" \
	  "RBAR_INC $(RBAR_INC); INST $(INST)"

clean:
	rm -rf bin build
