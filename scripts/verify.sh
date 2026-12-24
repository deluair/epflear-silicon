#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

echo "=== [1/7] Zero .github/workflows & Privacy Audit ==="
if [ -d ".github" ]; then
    echo "FAIL: .github directory exists" >&2
    exit 1
fi
python3 -c '
import re
from pathlib import Path
pat = re.compile(r"(/" + "Users/|/" + "tmp/|@" + "gmail\.com)")
for p in Path(".").rglob("*"):
    if not p.is_file():
        continue
    rel = p.as_posix()
    if rel.startswith((".git/", "dist/", "data/raw/", "__pycache__/", ".pytest_cache/")):
        continue
    if p.suffix in (".png", ".jpg", ".bin", ".zip", ".pyc"):
        continue
    if pat.search(p.read_text(encoding="utf-8", errors="ignore")):
        raise SystemExit(f"FAIL: private path or email in {rel}")
print("OK: zero .github directory and zero private path/email leaks")
'

echo "=== [2/7] Read-Only Fail-Closed Data Manifest Verification ==="
python3 scripts/fetch_data.py --verify

echo "=== [3/7] Build All 3 Binaries (Scalar C, NEON-C, Raw ARM64+NEON Mach-O) ==="
mkdir -p dist
clang -O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize -Wall -Wextra -Werror \
    -ffile-prefix-map="$REPO_ROOT=." src/epflear_c.c -o dist/epflear_c -lm
clang -O3 -mcpu=native -Wall -Wextra -Werror \
    -ffile-prefix-map="$REPO_ROOT=." src/epflear_c_simd.c -o dist/epflear_c_simd -lm
python3 src/emit_epflear_arm64.py dist/epflear_arm64

echo "=== [4/7] Recorded Binary Sizes & SHA-256 Digests ==="
for b in dist/epflear_c dist/epflear_c_simd dist/epflear_arm64; do
    sz=$(wc -c < "$b" | tr -d ' ')
    sha=$(shasum -a 256 "$b" | awk '{print $1}')
    printf "  %-20s %8s B  sha256=%s\n" "$b" "$sz" "$sha"
done

echo "=== [5/7] Raw ARM64+NEON Mach-O Hygiene & Disassembly Check ==="
ARM_SZ=$(wc -c < dist/epflear_arm64 | tr -d ' ')
if [ "$ARM_SZ" -gt 65536 ]; then
    echo "FAIL: dist/epflear_arm64 size $ARM_SZ > 65536 B" >&2
    exit 1
fi
OTOOL_L_LINES=$(otool -L dist/epflear_arm64 | wc -l | tr -d ' ')
if [ "$OTOOL_L_LINES" -ne 1 ]; then
    echo "FAIL: dist/epflear_arm64 links dynamic libraries:" >&2
    otool -L dist/epflear_arm64 >&2
    exit 1
fi
NM_OUT=$(nm -u dist/epflear_arm64)
if [ -n "$NM_OUT" ]; then
    echo "FAIL: dist/epflear_arm64 has undefined symbols: $NM_OUT" >&2
    exit 1
fi
codesign -vvv dist/epflear_arm64
DISASM=$(otool -tV dist/epflear_arm64)
if printf '%s\n' "$DISASM" | grep -qiE '\budf\b|\b[xw]18\b'; then
    echo "FAIL: forbidden udf or x18/w18 instruction in disassembly" >&2
    exit 1
fi
NEON_CNT=$(printf '%s\n' "$DISASM" | grep -cE '\.(2d|16b)' || true)
echo "OK: dist/epflear_arm64 (${ARM_SZ} B, 0 dylibs, 0 undef syms, valid codesign, 0 udf/x18, ${NEON_CNT} NEON .2d/.16b insns)"

echo "=== [6/7] Pytest Suite (Exit Codes, Parity, Subnormal Probe, Manifest) ==="
python3 -m pytest -q tests/test_epflear.py

echo "=== [7/7] Receipt & Figure Asset Verification ==="
if [ ! -f "results/nyiso_nyc_receipt.json" ]; then
    echo "FAIL: missing results/nyiso_nyc_receipt.json (run python3 scripts/benchmark.py)" >&2
    exit 1
fi
python3 -c "
import json
from pathlib import Path
r = json.loads(Path('results/nyiso_nyc_receipt.json').read_text())
b = r['benchmarks']['full_360d_oos']
m = r['empirical_metrics']
assert b['speedup_arm64_vs_c_simd'] > 1.0, 'ARM64 must beat NEON-C'
assert b['speedup_arm64_vs_c_scalar'] > 2.0, 'ARM64 must beat scalar C'
assert r['parity']['arm64_vs_c_simd']['max_abs_diff_ens'] < 1e-9
assert r['parity']['arm64_vs_c_scalar']['max_abs_diff_ens'] < 1e-9
assert m['LEAR-Ensemble']['mae_usd_mwh'] < m['Ridge-364d']['mae_usd_mwh']
assert m['LEAR-Ensemble']['mae_usd_mwh'] < m['Seasonal-Naive']['mae_usd_mwh']
print('OK: receipt verified — ARM64 vs NEON-C =', b['speedup_arm64_vs_c_simd'], 'x, vs scalar C =', b['speedup_arm64_vs_c_scalar'], 'x')
"
for img in assets/header.jpg assets/epflear_benchmark.png; do
    if [ ! -s "$img" ]; then
        echo "FAIL: missing or empty visual asset $img" >&2
        exit 1
    fi
done
echo "ALL 7 VERIFICATION GATES PASSED!"
