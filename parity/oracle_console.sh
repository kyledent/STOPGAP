#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# STOPGAP-python parity oracle driver (local MCR R2020b).
#
# The shipped `sg_toolbox` binary is an interactive console (evalin base) that runs
# any BUNDLED toolbox function under the MATLAB Compiler Runtime — NO MATLAB license.
# This script pipes a command script (a *.sgcmds file of sg_toolbox commands) into it
# and collects whatever the commands `save`, giving primitive-level oracle dumps for
# the M1 geometry + I/O rungs.
#
# Setup (one-time): install MCR R2020b, then set MCRROOT and SG_TOOLBOX_BIN
# (see parity/README.md).
#   export MCRROOT=/path/to/MATLAB_Runtime/v99             # R2020b == runtime v99
#   export SG_TOOLBOX_BIN=/path/to/STOPGAP/exec/lib/sg_toolbox
#
# Usage:
#   ./oracle_console.sh rungs/euler.sgcmds dumps/euler
#
set -euo pipefail

CMDS="${1:?usage: oracle_console.sh <cmds.sgcmds> <out_dir>}"
OUT="${2:?usage: oracle_console.sh <cmds.sgcmds> <out_dir>}"

: "${MCRROOT:?set MCRROOT to your MCR R2020b install (e.g. .../MATLAB_Runtime/v99)}"
: "${SG_TOOLBOX_BIN:?set SG_TOOLBOX_BIN to the STOPGAP sg_toolbox binary}"
SG_BIN="$SG_TOOLBOX_BIN"
[ -x "$SG_BIN" ] || { echo "sg_toolbox binary not found/executable: $SG_BIN" >&2; exit 1; }

mkdir -p "$OUT"

# MCR runtime library path (mirrors exec/lib/stopgap_config_local.sh, R2020b layout).
export LD_LIBRARY_PATH="\
$MCRROOT/runtime/glnxa64:\
$MCRROOT/bin/glnxa64:\
$MCRROOT/sys/os/glnxa64:\
$MCRROOT/sys/opengl/lib/glnxa64:\
${LD_LIBRARY_PATH:-}"
export MCR_CACHE_ROOT="$(mktemp -d)"
trap 'rm -rf "$MCR_CACHE_ROOT"' EXIT

# The console reads commands line-by-line from stdin and evals EACH LINE separately
# (no multi-line blocks; one-line for-loops are fine). It also errors on empty input
# lines (console_input(1) on ''), so we strip blank and comment-only (%…) lines. Make
# OUT the working dir so bare `save('name.mat',...)` lands in the dump folder.
ABS_OUT="$(cd "$OUT" && pwd)"
{
  printf "cd('%s');\n" "$ABS_OUT"
  grep -vE '^\s*(%|$)' "$CMDS"
  printf "exit\n"
} | "$SG_BIN"

echo "oracle dump complete -> $OUT"
