#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

echo "=== [1/7] Zero .github/workflows & Full Tracked-File Privacy Audit ==="
if [ -d ".github" ]; then
    echo "FAIL: .github directory exists" >&2
    exit 1
fi
python3 - <<'PY'
import re, socket, subprocess
from pathlib import Path

parts = [
    b"/" + b"Users/",
    b"/" + b"home/",
    b"/" + b"tmp/",
    b"/" + b"Volumes/",
    b"@" + b"gmail.com",
    b"@" + b"outlook.com",
    b"@" + b"yahoo.com",
]
host = socket.gethostname().split(".")[0].lower()
if len(host) >= 4 and host not in ("localhost", "apple"):
    parts.append(host.encode("ascii", errors="ignore"))
pat = re.compile(b"|".join(re.escape(x) for x in parts if x), re.IGNORECASE)

tracked = subprocess.check_output(["git", "ls-files"], text=True).splitlines()
for rel in tracked:
    p = Path(rel)
    if not p.is_file():
        continue
    if pat.search(p.read_bytes()):
        raise SystemExit(f"FAIL: private path, email, or hostname leak in {rel}")
print(f"OK: zero .github directory and zero private leaks across all {len(tracked)} tracked files")
PY

echo "=== [2/7] Read-Only Fail-Closed Data Manifest Verification ==="
python3 scripts/fetch_data.py --verify

echo "=== [3/7] Build All 3 Binaries (Scalar C, Matched NEON-C, Raw ARM64+NEON Mach-O) ==="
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

echo "=== [5/7] Raw ARM64+NEON Mach-O Hygiene, Disassembly & Reg-31 Audit ==="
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
python3 - <<'PY'
import re, subprocess
disasm = subprocess.check_output(["otool", "-tV", "dist/epflear_arm64"], text=True)
if re.search(r"\budf\b|\b[xw]18\b", disasm, re.IGNORECASE):
    raise SystemExit("FAIL: forbidden udf or x18/w18 instruction in disassembly")
neon_cnt = len(re.findall(r"\.(?:2d|16b)\b", disasm))
for line in disasm.splitlines():
    m = re.match(r"^[0-9a-f]{16}\t([a-z0-9_.]+)\s*(.*)$", line)
    if not m:
        continue
    mnem, ops = m.group(1), m.group(2).strip()
    if re.search(r"\[\s*[xw]zr\b", ops):
        raise SystemExit(f"FAIL: zero register as memory base: {line}")
    if re.search(r"\bsp\b", ops):
        ok = (
            bool(re.search(r"\[\s*sp\b", ops))
            or (mnem in ("add", "sub") and bool(re.match(r"^sp,\s*sp,\s*#", ops)))
            or (mnem == "mov" and bool(re.match(r"^(?:x\d+|fp),\s*sp$", ops)))
        )
        if not ok:
            raise SystemExit(f"FAIL: suspect sp operand usage: {line}")
print(f"OK: dist/epflear_arm64 (0 dylibs, 0 undef syms, valid codesign, 0 udf/x18/reg31-misuse, {neon_cnt} NEON .2d/.16b insns)")
PY

echo "=== [6/7] Pytest Suite (Exit Codes 1-9, 4-Engine Parity, Subnormal Probe, Reg-31, Manifest) ==="
python3 -m pytest -q tests/test_epflear.py

echo "=== [7/7] Strict Receipt, Binary Hash, Convergence, README & Asset Verification ==="
if [ ! -f "results/nyiso_nyc_receipt.json" ]; then
    echo "FAIL: missing results/nyiso_nyc_receipt.json (run python3 scripts/benchmark.py)" >&2
    exit 1
fi
python3 - <<'PY'
import hashlib, json
from pathlib import Path

def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()

r = json.loads(Path("results/nyiso_nyc_receipt.json").read_text(encoding="utf-8"))
readme = Path("README.md").read_text(encoding="utf-8")

# 1. Verify rebuilt binaries match receipt byte sizes and SHA-256 digests
for name in ("epflear_c", "epflear_c_simd", "epflear_arm64"):
    bp = Path("dist") / name
    rec = r["binaries"][name]
    assert bp.stat().st_size == rec["bytes"], f"{name} size mismatch vs receipt"
    assert sha256(bp) == rec["sha256"], f"{name} sha256 mismatch vs receipt (re-run benchmark.py after rebuild)"

# 2. Verify Lasso convergence diagnostics
conv = r["convergence"]
assert conv["selected_fits_converged"] == conv["total_fits"], "All selected fits must be converged"
assert conv["full_path_converged_pct"] >= 99.0, f"Full-path convergence too low: {conv['full_path_converged_pct']}%"
assert conv["full_path_converged_fits_arm64"] == conv["full_path_converged_fits_c_simd"]
assert conv["full_path_converged_fits_arm64"] == conv["full_path_converged_fits_c_scalar"]

# 3. Verify parity, accuracy, and HLN (h=1, Euclidean L2) significance
b = r["benchmarks"]["full_360d_oos"]
m = r["empirical_metrics"]
dm = r["dm_hln_tests"]
assert b["speedup_arm64_vs_c_scalar"] > 1.3, "ARM64 must substantially beat scalar C"
assert r["parity"]["arm64_vs_c_simd"]["max_abs_diff_ens"] < 1e-9
assert r["parity"]["arm64_vs_c_scalar"]["max_abs_diff_ens"] < 1e-9
assert m["LEAR-Ensemble"]["mae_usd_mwh"] < m["Ridge-364d"]["mae_usd_mwh"]
assert m["LEAR-Ensemble"]["mae_usd_mwh"] < m["Seasonal-Naive"]["mae_usd_mwh"]
assert dm["lear_ens_vs_ridge_l1"]["hln_daily_p_value"] < 0.05
assert dm["lear_ens_vs_ridge_l2"]["hln_daily_p_value"] < 0.05

# 4. Verify README.md numbers match the receipt directly
arm_rec = r["binaries"]["epflear_arm64"]
expected_tokens = [
    f"{arm_rec['bytes']:,} bytes",
    f"{arm_rec['instructions']:,} instructions",
    f"{arm_rec['neon_instructions']} NEON",
    f"{m['LEAR-Ensemble']['mae_usd_mwh']:.4f}",
    f"{m['LEAR-Ensemble']['rmse_usd_mwh']:.4f}",
    f"{m['Ridge-364d']['mae_usd_mwh']:.4f}",
    f"{m['Ridge-364d']['rmse_usd_mwh']:.4f}",
    f"{m['Seasonal-Naive']['mae_usd_mwh']:.4f}",
    f"{dm['lear_ens_vs_naive_l1']['hln_daily']:.4f}",
    f"{dm['lear_ens_vs_naive_l2']['hln_daily']:.4f}",
    f"{dm['lear_ens_vs_ridge_l1']['hln_daily']:.4f}",
    f"{dm['lear_ens_vs_ridge_l2']['hln_daily']:.4f}",
    f"{b['epflear_arm64_median_sec']:.3f} s",
    f"{b['epflear_c_simd_median_sec']:.3f} s",
    f"{b['epflear_c_median_sec']:.3f} s",
    f"{conv['full_path_converged_fits_arm64']:,} / {conv['total_fits']:,}",
]
missing = [tok for tok in expected_tokens if tok not in readme]
assert not missing, f"README.md out of sync with receipt; missing tokens: {missing}"

print(
    f"OK: receipt, hashes, convergence ({conv['full_path_converged_fits_arm64']}/{conv['total_fits']} full-path, "
    f"100% selected), and README verified — ARM64 {b['epflear_arm64_median_sec']:.3f}s "
    f"({b['speedup_arm64_vs_c_scalar']:.2f}x vs Scalar C, {b['speedup_arm64_vs_c_simd']:.2f}x vs Matched NEON-C)"
)
PY
for img in assets/header.jpg assets/epflear_benchmark.png; do
    if [ ! -s "$img" ]; then
        echo "FAIL: missing or empty visual asset $img" >&2
        exit 1
    fi
done
echo "ALL 7 VERIFICATION GATES PASSED!"
