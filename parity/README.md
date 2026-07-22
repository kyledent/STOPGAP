# Parity oracle & dump protocol

STOPGAP-python is validated **rung by rung** against a MATLAB oracle: upstream
STOPGAP is run on a locked fixture and its arrays are dumped to disk; the Python
port must reproduce each dump within the recorded tolerance.

## Oracle = local MCR R2020b (no MATLAB license)

Decided (project `STOPGAP/DECISIONS.md` D-8). Two mechanisms, both license-free:

1. **Primitive-level (M1 geometry + I/O)** — the shipped **`sg_toolbox` binary is an
   interactive console** (`sg_toolbox/standalone/sg_toolbox.m` → `evalin('base', …)`,
   "access toolbox functions without a MATLAB license"). We pipe a command script into
   it and collect whatever it `save`s. Every M1 function is bundled: `sg_euler2matrix`,
   `sg_matrix2euler`, `sg_rotate_vol`/`_linear`/`_cubic`, `sg_mrcread/write`,
   `sg_motl_read2/write2`, `sg_wedgelist_read`, `sg_frequencyarray`, `sg_shift_vol`,
   `sg_normalize_under_mask`. Driver: [`oracle_console.sh`](oracle_console.sh).
2. **End-to-end (M3+ src/func numerics)** — `calculate_flcf`, `generate_wedgemask_slices`,
   etc. are *not* in the toolbox binary, so run the **`stopgap` worker binary** on a tiny
   fixture and compare final score maps / references / FSC. (Fallback for intermediate
   dumps of those functions: recompile the `.m` in a MATLAB install.)

R2020b matches the shipped binaries exactly, so there is no R2024a↔R2020b interpolation
divergence to label.

### One-time setup
Install **MATLAB Runtime R2020b** (runtime dir **v99**, ~2.9 GiB download, free, **no
license**). Confirmed-live official link (Update 8; any update N works via the same
pattern with `Release/N/…Update_N…`):
```bash
url="https://ssd.mathworks.com/supportfiles/downloads/R2020b/Release/8/deployment_files/installer/complete/glnxa64/MATLAB_Runtime_R2020b_Update_8_glnxa64.zip"
curl -fL -C - -o MCR_R2020b_U8.zip "$url"     # download (put the zip on a drive with room)
unzip -q MCR_R2020b_U8.zip -d mcr_installer   # UNZIP ON ext4 — exfat breaks the installer symlinks
./mcr_installer/install -destinationFolder "$HOME/mcr" -agreeToLicense yes -mode silent
```
Then point the harness at it:
```bash
export MCRROOT=/path/to/MATLAB_Runtime/v99     # R2020b runtime == v99
export SG_TOOLBOX_BIN=/path/to/STOPGAP/exec/lib/sg_toolbox
```
Note: the MATLAB *Runtime* installs shared libraries only — there is no `matlab`
binary. That's exactly what the `sg_toolbox` console needs.

> **Console quirk (verified):** `sg_toolbox` reads stdin with `input(' ','s')` and
> `evalin('base', …)` **one line at a time** — so **no multi-line blocks** (`for … end`
> must be written on a single line: `for i=1:n; …; end`), and **empty input lines
> error** (`console_input(1)` on `''`). `oracle_console.sh` strips blank/`%`-comment
> lines for you; keep every `.sgcmds` statement on one line.

**Verified** with MCR R2020b Update 8: `rungs/euler.sgcmds` →
`dumps/euler/euler_oracle.mat`; `sg_euler2matrix` matches
`stopgap_py.geom.euler.euler2matrix_tom` to max 2.2e-16 (exactly 0 at cardinal angles).
`oracle_console.sh` sets the MCR `LD_LIBRARY_PATH` and a private `MCR_CACHE_ROOT`
itself (mirrors upstream `exec/lib/stopgap_config_local.sh`).

### Run a rung
```bash
./oracle_console.sh rungs/euler.sgcmds dumps/euler
# -> dumps/euler/euler_oracle.mat   (loaded by tests/test_m1_euler_oracle.py)
```

## Fixture
End-to-end rungs use a real ribosome cryo-ET dataset (e.g. a public EMPIAR deposit of
in-situ 80S ribosomes). Large fixture files are kept out of git (`.gitignore`d).

## Layout
```
parity/
  oracle_console.sh   # pipe *.sgcmds into the sg_toolbox MCR console, collect saves
  rungs/*.sgcmds      # per-rung oracle command scripts (euler.sgcmds, …)
  fixtures/           # locked inputs (gitignored)
  dumps/<rung>/       # oracle arrays (.mat/.mrc) + manifest.json (gitignored)
```
Each `dumps/<rung>/manifest.json` records upstream SHA, MCR version, fixture id,
array names/shapes/dtypes, and the tolerance the Python rung is asserted against. A
rung is not "done" until its comparison is recorded here.
