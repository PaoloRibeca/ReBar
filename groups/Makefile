# Makefile -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The RG functions of other quartic theories from the ledger's integrals (README.md), every theory with two couplings
# described by a model file (models/<model>.json: its group file, the values it fixes, the dimension that stays a
# variable, the orders, the normalisation and layout of the tables): the class tables (build/classes/, from the
# ledger), the sums of every order as polynomials in that variable with their covariances (build/<model>/<order>.json:
# by the hard-wired counters of the engine for cubic, onm and onm3, or stored in ../results/checks/groups/orders/, from
# the general sums of the group file stored in ../results/checks/groups/gsums/ for U(n) x U(m), by the general route
# for the others), the coefficients with their errors (generated/<model>-*.{json,txt}), the resummation of the cubic
# model (generated/cubic-resummation.*), the pseudo-epsilon series of U(n) x U(m) (generated/unum-pseudoeps.*), the
# resummation of the other models (generated/fixedpoints.*) and the paper's files
# (../papers/ten-loop/generated/groups*.tex).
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
#   make             the models of MODELS (default the paper's, cubic: b1-b10, h2-h10, c1-c10; onm and onm3, O(n) x O(2)
#                    and O(n) x O(3): b1-b10, h2-h10, c1-c10, b10 from the stored orders; unum2, unum3, unum4, unum6,
#                    U(n) x U(m) at m = 2, 3, 4, 6: b1-b10, h2-h10, c1-c10 from the stored general sums): the sums in
#                    build/, generated/*, ../papers/ten-loop/generated/groups*.tex (some CPU-hours the first time,
#                    most of it for the cubic b10 and the O(n) x O(2) and O(n) x O(3) b9; README.md)
#   make sums        the per-order sums only (build/<model>/*.json, the orders "production" of the model files), by
#                    the generic engine build/rebar-forge.groups from the group files ../theories/groups/*.json, or
#                    from the stored orders
#   make tables      generated/* and groups*.tex from the sums in build/ (seconds, and the resummation when the
#                    cubic sums have changed)
#   make resummation the resummation of the cubic model, generated/cubic-resummation.{json,txt} (about 20 minutes
#                    with THREADS=4 worker processes)
#   make MODEL-full  adds the orders "optional" of a model (none of the paper's models has any)
#   make counters    the check of the engine: the sums of the models with a hard-wired counter (cubic, onm) again by
#                    the counters of groupweights (src/cubic.cpp, src/onm.cpp) into build/counters/, compared byte for
#                    byte with those of build/; exit status 1 on a difference (CUBIC="b1 b2 ..." ONM="..." restrict
#                    the orders: all of them cost about 2.5 CPU-hours; ONM leaves out the stored orders, which were
#                    added from chunks of classes and cannot equal one run byte for byte)
#   make pseudoeps   the pseudo-epsilon series of n^+(m, 3) of U(n) x U(m), m = 2, 3, 4, with their errors from 200
#                    draws of the sums, generated/unum-pseudoeps.{json,txt} (a few minutes)
#   make fixedpoints the resummation of U(n) x U(m) and O(n) x O(m) at the fixed points of the paper's figure, their
#                    shares, n^+(2, 3) and the controls, generated/fixedpoints.{json,txt} (about 410
#                    CPU-minutes; THREADS worker processes)
#   make check       the checks of this component (T1-T10; a few minutes), through ../checks/run.py
#   make strands     build/rebar-forge.groups, the generic engine (src/strands.h: the group factor of a graph or of the
#                    classes of a table from a group file, the C++ counterpart of ../theories/strands.py)
#   make bin         build/groupweights, the hard-wired counters
#   make clean       rm -rf build (the class tables, the sums and the binaries; generated/ stays)
#
# Another model: make MODELS=<model> sums tables (generated/<model>-*; README.md, "Model files").  A model without a counter
# takes the general route, per order three files of build/<model>/: <order>.part.json, the engine's general sums
# (--gsums, the values of "fixed" set), which may have failed classes; <order>.gsums.json, those classes computed by
# interp.py (INTERP_PROCS engines at a time, default 1, each under INTERP_MEM MB, default 1500; resumable, in
# <order>.interp/); <order>.json, the sums of rg.py (gsums.py order).  General sums made elsewhere (the cluster
# package) go in as <order>.part.json; those kept in the repository, every symbol of the group file free and no class
# failed, are ../results/checks/groups/gsums/<group>/<order>.json.xz (<group> the name of the group file, UnxUm for
# U(n) x U(m)): for a model of that group file without a counter, gsums.py order makes <order>.json from them
# directly, and the engine runs only for the orders not stored.  Orders of a model with a counter made elsewhere by
# the engine in its own form (--model, every class checked) are kept as ../results/checks/groups/orders/<model>/
# <order>.json.xz: gsums.py stored checks them and unpacks them as <order>.json, and the engine runs only for the
# orders not stored (b10 of onm and onm3).
#
# The sums of an order are remade when the class tables change; the engine, the group files and the model files are
# order-only prerequisites, so that a new binary or an edited file does not by itself remake the stored sums (the
# ten-loop ones cost hours): make -B, or removing the sums, remakes them, and make counters checks them.
#
# Variables: PYTHON (>= 3.6, standard library only), CXX (C++17 and OpenMP), THREADS (OpenMP threads, default 4;
# the O(n) x O(2) counts take up to about 0.3 GB per thread at b8 with the engine, 0.8 GB with the counters; also
# the worker processes of the resummation), MODELS, INTERP_PROCS, INTERP_MEM.

SHELL    = /bin/bash
PYTHON  ?= python3
PY      = $(PYTHON) -I -B
CXX     ?= g++
CXXFLAGS = -O3 -std=c++17 -fopenmp -Wall
THREADS ?= 4
PAPERMODELS = cubic onm onm3 unum2 unum3 unum4 unum6
MODELS  ?= $(PAPERMODELS)
INTERP_PROCS ?= 1
INTERP_MEM ?= 1500
BUILD    = build
BIN      = $(BUILD)/groupweights
SRC      = src/main.cpp src/tensors.cpp src/cubic.cpp src/onm.cpp
STRANDS  = $(BUILD)/rebar-forge.groups
STRANDSSRC = src/strands_main.cpp src/strands.cpp src/tensors.cpp src/cubic.cpp src/onm.cpp \
             ../theories/src/exact.cpp ../theories/src/json.cpp
THEORY   = ../theories/groups
COUNTERS = $(BUILD)/counters
LEDGER   = ../ledger/orders.json
PAPER    = ../papers/ten-loop/generated/groups.tex
RESUM    = generated/cubic-resummation.json
PSEUDO   = generated/unum-pseudoeps.json
FIXED    = generated/fixedpoints.json
FPPAPER  = ../papers/ten-loop/generated/groupsfp.tex
GSTORE   = ../results/checks/groups/gsums
OSTORE   = ../results/checks/groups/orders
LITERATURE = ../results/checks/groups
ALLMODELS = $(basename $(notdir $(wildcard models/*.json)))
LIB      = rg.py literature.py unum.py ../series/rebar_ledger.py $(PAPERMODELS:%=models/%.json) \
           $(LITERATURE)/unum-literature.json $(LITERATURE)/pv-mn.tsv $(GSTORE)/UnxUm/summary.txt \
           $(OSTORE)/onm/summary.txt $(OSTORE)/onm3/summary.txt $(LITERATURE)/weights-cost.tsv

all: tables

# The variables of every model (<model>_GROUP, _SET, _COUNTER, _M, _PRODUCTION, _OPTIONAL), from its file
$(BUILD)/models.mk: $(wildcard models/*.json) rg.py
	@mkdir -p $(BUILD)
	$(PY) rg.py make $(ALLMODELS) > $@.tmp && mv $@.tmp $@

-include $(BUILD)/models.mk

CUBIC   ?= $(cubic_PRODUCTION)
ONM     ?= $(filter-out $(onm_STORED),$(onm_PRODUCTION))

bin: $(BIN)

$(BIN): $(SRC) src/tensors.h
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) -o $@ $(SRC)

strands: $(STRANDS)

$(STRANDS): $(STRANDSSRC) src/strands.h src/tensors.h ../theories/src/exact.h ../theories/src/json.h
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) -Wextra -o $@ $(STRANDSSRC)

# One stamp for all the class tables: classes.py reads the ledger once per order
$(BUILD)/classes/stamp: $(LEDGER) classes.py ../series/rebar_ledger.py
	@mkdir -p $(BUILD)/classes
	$(PY) classes.py --out $(BUILD)/classes
	@touch $@

# The rules of a model ($(1)): its sums, by its counter or by the general route, its tables and its optional orders
define model_rules
$(1)_SUMS = $$($(1)_PRODUCTION:%=$$(BUILD)/$(1)/%.json)
$(1)_STORED = $$(patsubst $$(OSTORE)/$(1)/%.json.xz,%,$$(wildcard $$(OSTORE)/$(1)/*.json.xz))
ifneq ($$($(1)_COUNTER),)
# the orders stored in the repository (made elsewhere by the engine in this form, every class checked): checked and
# unpacked by gsums.py stored; the engine runs only for the orders not stored
$$(BUILD)/$(1)/%.json: $$(OSTORE)/$(1)/%.json.xz | gsums.py rg.py models/$(1).json
	@mkdir -p $$(BUILD)/$(1)
	$$(PY) gsums.py stored $$< $$@ --model $(1)

$$(BUILD)/$(1)/%.json: $$(BUILD)/classes/stamp | $$(STRANDS) $$(THEORY)/$$($(1)_GROUP) models/$(1).json
	@mkdir -p $$(BUILD)/$(1)
	OMP_NUM_THREADS=$$(THREADS) ./$$(STRANDS) $$(THEORY)/$$($(1)_GROUP) $$($(1)_SET) --classes $$(BUILD)/classes/$$*.tsv \
	  --model $$($(1)_COUNTER) --order $$* --sums $$@.tmp 2> $$(BUILD)/$(1)/$$*.log; s=$$$$?; cat $$(BUILD)/$(1)/$$*.log; \
	  [ $$$$s = 0 ] && mv $$@.tmp $$@

$$(COUNTERS)/$(1)/%.json: $$(BUILD)/classes/stamp $$(BIN)
	@mkdir -p $$(COUNTERS)/$(1)
	o=$$*; OMP_NUM_THREADS=$$(THREADS) ./$$(BIN) $$($(1)_COUNTER) $$$${o:0:1} $$$${o:1} $$(BUILD)/classes/$$*.tsv \
	  $$(if $$($(1)_M),--m $$($(1)_M)) --sums $$@.tmp 2> $$(COUNTERS)/$(1)/$$*.log; s=$$$$?; \
	  cat $$(COUNTERS)/$(1)/$$*.log; [ $$$$s = 0 ] && mv $$@.tmp $$@
else
# the orders whose general sums are stored (made elsewhere, every symbol free): the values of the model fixed
$$(BUILD)/$(1)/%.json: $$(GSTORE)/$$(basename $$($(1)_GROUP))/%.json.xz | gsums.py rg.py models/$(1).json
	@mkdir -p $$(BUILD)/$(1)
	$$(PY) gsums.py order $$< $$@ --model $(1)

$$(BUILD)/$(1)/%.part.json: $$(BUILD)/classes/stamp | $$(STRANDS) $$(THEORY)/$$($(1)_GROUP) models/$(1).json
	@mkdir -p $$(BUILD)/$(1)
	OMP_NUM_THREADS=$$(THREADS) ./$$(STRANDS) $$(THEORY)/$$($(1)_GROUP) $$($(1)_SET) --classes $$(BUILD)/classes/$$*.tsv \
	  --order $$* --gsums $$@.tmp 2> $$(BUILD)/$(1)/$$*.log; s=$$$$?; cat $$(BUILD)/$(1)/$$*.log; \
	  [ $$$$s -le 1 ] && [ -s $$@.tmp ] && mv $$@.tmp $$@

$$(BUILD)/$(1)/%.gsums.json: $$(BUILD)/$(1)/%.part.json | $$(STRANDS) interp.py gsums.py
	$$(PY) interp.py batch $$< $$(BUILD)/classes/$$*.tsv $$@ --model $(1) --procs $$(INTERP_PROCS) \
	  --mem $$(INTERP_MEM) --work $$(BUILD)/$(1)/$$*.interp

$$(BUILD)/$(1)/%.json: $$(BUILD)/$(1)/%.gsums.json | gsums.py rg.py
	$$(PY) gsums.py order $$< $$@ --model $(1)

# the general sums are kept: they cost hours (or come from elsewhere)
.PRECIOUS: $$(BUILD)/$(1)/%.part.json $$(BUILD)/$(1)/%.gsums.json
endif

generated/$(1)-sums.json: $$($(1)_SUMS) rg.py models/$(1).json
	@mkdir -p generated
	$$(PY) rg.py sums $(1) --build $$(BUILD) --out $$@

generated/$(1)-coefficients.json: generated/$(1)-sums.json rg.py models/$(1).json
	$$(PY) rg.py coefficients $(1) --sums $$< --json $$@ > generated/$(1)-coefficients.txt

$(1)-full: $$($(1)_SUMS) $$($(1)_OPTIONAL:%=$$(BUILD)/$(1)/%.json)

.PHONY: $(1)-full
endef

$(foreach m,$(ALLMODELS),$(eval $(call model_rules,$(m))))

sums: $(foreach m,$(MODELS),$($(m)_SUMS))

counters: $(CUBIC:%=$(COUNTERS)/cubic/%.json) $(ONM:%=$(COUNTERS)/onm/%.json) $(CUBIC:%=$(BUILD)/cubic/%.json) \
          $(ONM:%=$(BUILD)/onm/%.json)
	@s=0; for x in $(CUBIC:%=cubic/%) $(ONM:%=onm/%); do \
	  if cmp -s $(COUNTERS)/$$x.json $(BUILD)/$$x.json; then echo "$$x: the engine's sums equal the counters'"; \
	  else echo "$$x: the engine's sums DIFFER from the counters'"; s=1; fi; done; exit $$s

# the paper's files only when every model of the paper is made
tables: $(MODELS:%=generated/%-coefficients.json) $(if $(filter-out $(MODELS),$(PAPERMODELS)),,$(PAPER) $(FPPAPER))

resummation: $(RESUM)

$(RESUM): generated/cubic-sums.json resummation.py rg.py ../series/resum.py
	$(PY) resummation.py run --sums $< --json $@ --jobs $(THREADS) > generated/cubic-resummation.txt

pseudoeps: $(PSEUDO)

# from the sums of build/ (the covariance of their polynomials in n), m = 2, 3, 4
$(PSEUDO): $(unum2_SUMS) $(unum3_SUMS) $(unum4_SUMS) unum.py rg.py models/unum2.json models/unum3.json models/unum4.json
	$(PY) unum.py pseudo --build $(BUILD) --json $@ unum2 unum3 unum4 > generated/unum-pseudoeps.txt

# groups.tex stands for the four files paper.py writes (groups.tex, groupsnc.tex, groupsres.tex, groupspe.tex)
$(PAPER): $(PAPERMODELS:%=generated/%-coefficients.json) $(RESUM) $(PSEUDO) paper.py $(LIB)
	$(PY) paper.py --tex $@ > generated/paper.txt

fixedpoints: $(FIXED)

# from the sums of cubic, unum2, unum3, onm and onm3, the stored O(N) points of the cubic run (a control), the
# pseudo-epsilon series and, for the statistical error of n^+(2, 3), the order files of unum2 in build/
$(FIXED): generated/cubic-sums.json generated/unum2-sums.json generated/unum3-sums.json generated/onm-sums.json \
          generated/onm3-sums.json $(RESUM) $(PSEUDO) $(unum2_SUMS) fixedpoints.py resummation.py unum.py rg.py \
          ../series/resum.py models/cubic.json models/unum2.json models/unum3.json models/onm.json models/onm3.json
	$(PY) fixedpoints.py run --json $@ --jobs $(THREADS) > generated/fixedpoints.txt

# groupsfp.tex stands for the three files paper.py fixedpoints writes (groupsfp.tex, groupsfpfig.tex, groupsfptab.tex)
$(FPPAPER): $(FIXED) paper.py fixedpoints.py
	$(PY) paper.py fixedpoints --tex $@

check:
	$(PYTHON) -I ../checks/run.py T1 T2 T3 T4 T5 T6 T7 T8 T9 T10

clean:
	rm -rf $(BUILD)

.PHONY: all bin strands sums counters tables resummation pseudoeps fixedpoints check clean
