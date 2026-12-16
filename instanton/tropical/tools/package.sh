#!/bin/bash
# package.sh -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The self-contained package of the GPU runs: build/rbar-d3trop-gpu/ and build/rbar-d3trop-gpu.tar.gz, with the
# sources, the lists, the launchers and sbatch scripts, tools/merge.py, the Philox headers of the integrator
# (include/rbar), the instanton library (inst/: the propagator table is rebuilt on the node, in seconds) and the
# manifests and deterministic part of d3 (manifest/, det.json, from ../data), and PACKAGE.sha256, which the
# launchers check.  Unpack it on the cluster and follow README.md (section "Running on a GPU cluster").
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
# usage: bash tools/package.sh   (from instanton/tropical; or make package)
set -euo pipefail
here=$(cd "$(dirname "$0")/.." && pwd); cd "$here"
name=rbar-d3trop-gpu; P=build/$name
rm -rf "$P"; mkdir -p "$P/include/rbar" "$P/inst" "$P/manifest" "$P/tools"
cp -r Makefile README.md d3prod-launch.sh d3prod.sbatch d3low-launch.sh d3low.sbatch src cuda lists "$P/"
cp tools/merge.py "$P/tools/"
cp ../../integrators/tropical/include/rbar/config.h ../../integrators/tropical/include/rbar/philox.h "$P/include/rbar/"
cp ../numerics/inst.hpp ../numerics/inst.cpp "$P/inst/"
xz -dc ../data/d3-manifest-multipoint.json.xz > "$P/manifest/manifest.json"
xz -dc ../data/d3-manifest-low.json.xz > "$P/manifest/low.json"
cp ../data/d3-det.json "$P/det.json"
( cd "$P" && find . -type f ! -name PACKAGE.sha256 | sed 's|^\./||' | sort | xargs sha256sum > PACKAGE.sha256 )
tar czf "build/$name.tar.gz" -C build "$name"
sha256sum "build/$name.tar.gz"
