"""Comprehensive verification, parity, hardening, disassembly, and exact exit-code test suite."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import socket
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from python.epflear_ref import (
    IN_HDR_FMT,
    pack_input_bin,
    read_output_bin,
    solve_epflear_numpy,
)
from src.emit_epflear_arm64 import (
    SYS_EXIT,
    SYS_WRITE,
    Arm64Asm,
    build_macho_arm64,
    emit_constants,
    emit_helpers,
)

BIN_C = REPO_ROOT / "dist" / "epflear_c"
BIN_SIMD = REPO_ROOT / "dist" / "epflear_c_simd"
BIN_ARM = REPO_ROOT / "dist" / "epflear_arm64"
ALL_BINS = [BIN_C, BIN_SIMD, BIN_ARM]


def make_synthetic_problem(
    seed: int = 42,
    T: int = 60,
    P: int = 19,
    windows: tuple[int, ...] = (15, 24, 36),
    t_start: int = 36,
    n_test: int = 8,
    zero_col: int | None = None,
    const_y_hour: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(loc=50.0, scale=15.0, size=(T, P))
    if zero_col is not None and zero_col < P:
        X[:, zero_col] = 7.25
    true_B = np.zeros((P, 24), dtype=np.float64)
    for h in range(24):
        idx = rng.choice(P, size=min(4, P), replace=False)
        true_B[idx, h] = rng.normal(0.0, 0.8, size=len(idx))
    Y = 40.0 + X @ true_B + rng.normal(0.0, 2.5, size=(T, 24))
    if const_y_hour is not None:
        Y[:, const_y_hour] = 33.5
    Y_naive = Y[t_start - 7 : t_start - 7 + n_test].copy()
    return X, Y, Y_naive


def _pack_default(path: Path, T: int = 48, P: int = 11, t_start: int = 32, n_test: int = 6) -> None:
    X, Y, Yn = make_synthetic_problem(seed=7, T=T, P=P, windows=(16, 24, 32), t_start=t_start, n_test=n_test)
    pack_input_bin(
        path, X, Y, Yn,
        windows=(16, 24, 32), t_start=t_start, n_test=n_test,
        n_lam=12, max_iter=200, criterion=0, nw_lags=2,
        lambda_ratio=0.75, cd_tol=1e-5, ridge_alpha=0.05, df_cap_frac=0.6,
    )


# ----------------------------------------------------------------------
# 1. Exact Exit-Code Hardening Tests (1..9) across ALL 3 Binaries
# ----------------------------------------------------------------------
@pytest.mark.parametrize("binary", ALL_BINS, ids=["c", "c_simd", "arm64"])
def test_exit_code_1_usage(binary: Path) -> None:
    assert subprocess.run([str(binary)], check=False).returncode == 1
    assert subprocess.run([str(binary), "only_one"], check=False).returncode == 1
    assert subprocess.run([str(binary), "a", "b", "c"], check=False).returncode == 1


@pytest.mark.parametrize("binary", ALL_BINS, ids=["c", "c_simd", "arm64"])
def test_exit_code_2_missing_input(binary: Path, tmp_path: Path) -> None:
    rc = subprocess.run([str(binary), str(tmp_path / "nope.bin"), str(tmp_path / "out.bin")], check=False).returncode
    assert rc == 2


@pytest.mark.parametrize("binary", ALL_BINS, ids=["c", "c_simd", "arm64"])
def test_exit_code_3_bad_magic_and_short_file(binary: Path, tmp_path: Path) -> None:
    short_f = tmp_path / "short.bin"
    short_f.write_bytes(b"EPFLv01\x00" + b"\x00" * 10)
    assert subprocess.run([str(binary), str(short_f), str(tmp_path / "out.bin")], check=False).returncode == 3

    bad_magic = tmp_path / "bad_magic.bin"
    _pack_default(bad_magic)
    raw = bytearray(bad_magic.read_bytes())
    raw[0:4] = b"NOPE"
    bad_magic.write_bytes(bytes(raw))
    assert subprocess.run([str(binary), str(bad_magic), str(tmp_path / "out.bin")], check=False).returncode == 3


@pytest.mark.parametrize("binary", ALL_BINS, ids=["c", "c_simd", "arm64"])
@pytest.mark.parametrize(
    "field_idx,bad_val",
    [
        (1, 10),         # T < 16
        (1, 5000),       # T > 4096
        (2, 23),         # H != 24
        (3, 0),          # P == 0
        (3, 513),        # P > 512
        (4, 0),          # n_win == 0
        (4, 5),          # n_win > 4
        (5, 10),         # win[0] < 14
        (5, 40),         # win[0] > t_start (32)
        (9, 48),         # t_start >= T (48)
        (10, 1),         # n_test < 2
        (10, 20),        # t_start + n_test > T
        (11, 1),         # n_lam < 2
        (11, 101),       # n_lam > 100
        (12, 0),         # max_iter == 0
        (12, 2001),      # max_iter > 2000
        (13, 2),         # criterion > 1
        (14, 6),         # nw_lags >= n_test (6)
        (14, 21),        # nw_lags > 20
        (15, 0.0),       # lambda_ratio <= 0
        (15, 1.0),       # lambda_ratio >= 1
        (15, math.nan),  # lambda_ratio NaN
        (16, 0.0),       # cd_tol <= 0
        (16, math.inf),  # cd_tol Inf
        (17, -0.01),     # ridge_alpha <= 0
        (18, 0.0),       # df_cap_frac <= 0
        (18, 1.0),       # df_cap_frac >= 1
    ],
)
def test_exit_code_4_bad_dims_and_domain(binary: Path, tmp_path: Path, field_idx: int, bad_val: object) -> None:
    p = tmp_path / "bad_dom.bin"
    _pack_default(p)
    raw = bytearray(p.read_bytes())
    fields = list(struct.unpack(IN_HDR_FMT, raw[:96]))
    fields[field_idx] = bad_val
    raw[:96] = struct.pack(IN_HDR_FMT, *fields)
    p.write_bytes(bytes(raw))
    rc = subprocess.run([str(binary), str(p), str(tmp_path / "out.bin")], check=False).returncode
    assert rc == 4


@pytest.mark.parametrize("binary", ALL_BINS, ids=["c", "c_simd", "arm64"])
def test_exit_code_5_size_mismatch(binary: Path, tmp_path: Path) -> None:
    p = tmp_path / "trunc.bin"
    _pack_default(p)
    data = p.read_bytes()
    p.write_bytes(data[:-8])
    assert subprocess.run([str(binary), str(p), str(tmp_path / "out.bin")], check=False).returncode == 5

    p2 = tmp_path / "extra.bin"
    p2.write_bytes(data + b"\x00" * 8)
    assert subprocess.run([str(binary), str(p2), str(tmp_path / "out.bin")], check=False).returncode == 5


@pytest.mark.parametrize("binary", ALL_BINS, ids=["c", "c_simd", "arm64"])
@pytest.mark.parametrize("bad_scalar", [math.nan, math.inf, -math.inf])
def test_exit_code_6_nonfinite_input(binary: Path, tmp_path: Path, bad_scalar: float) -> None:
    T, P = 48, 11
    p = tmp_path / "nan_in.bin"
    _pack_default(p, T=T, P=P)
    raw = bytearray(p.read_bytes())
    # Explicitly corrupt one double in X, one in Y, and one in Y_naive
    off_x = 96
    off_y = 96 + (T * P) * 8
    off_yn = 96 + (T * P + T * 24) * 8
    for offset in (off_x, off_y, off_yn):
        mut = bytearray(raw)
        mut[offset : offset + 8] = struct.pack("<d", bad_scalar)
        p.write_bytes(bytes(mut))
        assert subprocess.run([str(binary), str(p), str(tmp_path / "out.bin")], check=False).returncode == 6


@pytest.mark.parametrize("binary", ALL_BINS, ids=["c", "c_simd", "arm64"])
def test_exit_code_7_toctou_free_aliasing_preserves_input(binary: Path, tmp_path: Path) -> None:
    p = tmp_path / "in.bin"
    _pack_default(p)
    orig_hash = hashlib.sha256(p.read_bytes()).hexdigest()

    # Direct same-path alias
    assert subprocess.run([str(binary), str(p), str(p)], check=False).returncode == 7
    assert hashlib.sha256(p.read_bytes()).hexdigest() == orig_hash

    # Symlink alias
    sym = tmp_path / "in_sym.bin"
    sym.symlink_to(p)
    assert subprocess.run([str(binary), str(p), str(sym)], check=False).returncode == 7
    assert hashlib.sha256(p.read_bytes()).hexdigest() == orig_hash

    # Hardlink alias
    hl = tmp_path / "in_hl.bin"
    os.link(p, hl)
    assert subprocess.run([str(binary), str(p), str(hl)], check=False).returncode == 7
    assert hashlib.sha256(p.read_bytes()).hexdigest() == orig_hash


@pytest.mark.parametrize("binary", ALL_BINS, ids=["c", "c_simd", "arm64"])
def test_exit_code_8_unwritable_output(binary: Path, tmp_path: Path) -> None:
    p = tmp_path / "in.bin"
    _pack_default(p)
    bad_out = tmp_path / "missing_subdir" / "out.bin"
    assert subprocess.run([str(binary), str(p), str(bad_out)], check=False).returncode == 8


@pytest.mark.parametrize("binary", ALL_BINS, ids=["c", "c_simd", "arm64"])
def test_exit_code_9_nonfinite_output_overflow(binary: Path, tmp_path: Path) -> None:
    """Finite extreme inputs that overflow intermediate variance/RMSE must exit with exact code 9."""
    T, P, t_start, n_test = 48, 8, 32, 6
    X, Y, Yn = make_synthetic_problem(seed=99, T=T, P=P, windows=(16, 24, 32), t_start=t_start, n_test=n_test)
    # Alternating finite +/-1e200 in Y overflows squared error & variance to +Inf
    Y = np.where((np.arange(T)[:, None] + np.arange(24)[None, :]) % 2 == 0, 1e200, -1e200)
    Yn = np.zeros((n_test, 24), dtype=np.float64)
    in_p = tmp_path / "overflow_in.bin"
    out_p = tmp_path / "overflow_out.bin"
    out_p.write_bytes(b"SENTINEL")
    pack_input_bin(
        in_p, X, Y, Yn,
        windows=(16, 24, 32), t_start=t_start, n_test=n_test,
        n_lam=8, max_iter=50, criterion=0, nw_lags=2,
        lambda_ratio=0.75, cd_tol=1e-4, ridge_alpha=0.05, df_cap_frac=0.5,
    )
    rc = subprocess.run([str(binary), str(in_p), str(out_p)], check=False).returncode
    assert rc == 9
    # Post-compute guard must abort BEFORE ftruncate/write, preserving existing destination bytes
    assert out_p.read_bytes() == b"SENTINEL"


# ----------------------------------------------------------------------
# 2. Cross-Engine Exact Parity (NumPy vs C scalar vs NEON-C vs ARM64)
# ----------------------------------------------------------------------
@pytest.mark.parametrize("criterion", [0, 1], ids=["AICc", "BIC"])
@pytest.mark.parametrize(
    "P,windows,zero_col,const_y_hour",
    [
        (1, (15, 21), None, None),          # P = 1 minimal + odd windows
        (19, (15, 24, 36), 5, 11),          # non-mult-8 P + constant X col + constant Y hour
        (40, (20, 30, 40), None, None),     # mult-8 P
    ],
)
def test_four_engine_parity(
    tmp_path: Path,
    criterion: int,
    P: int,
    windows: tuple[int, ...],
    zero_col: int | None,
    const_y_hour: int | None,
) -> None:
    t_start = max(windows)
    n_test = 6
    T = t_start + n_test
    X, Y, Yn = make_synthetic_problem(
        seed=101 + P + criterion,
        T=T, P=P, windows=windows, t_start=t_start, n_test=n_test,
        zero_col=zero_col, const_y_hour=const_y_hour,
    )
    in_p = tmp_path / "par_in.bin"
    pack_input_bin(
        in_p, X, Y, Yn,
        windows=windows, t_start=t_start, n_test=n_test,
        n_lam=16, max_iter=400, criterion=criterion, nw_lags=2,
        lambda_ratio=0.72, cd_tol=1e-5, ridge_alpha=0.05, df_cap_frac=0.6,
    )

    ref = solve_epflear_numpy(
        X, Y, Yn,
        windows=windows, t_start=t_start, n_test=n_test,
        n_lam=16, max_iter=400, criterion=criterion, nw_lags=2,
        lambda_ratio=0.72, cd_tol=1e-5, ridge_alpha=0.05, df_cap_frac=0.6,
    )

    outputs = {}
    for name, b in [("c", BIN_C), ("simd", BIN_SIMD), ("arm64", BIN_ARM)]:
        out_p = tmp_path / f"out_{name}.bin"
        subprocess.run([str(b), str(in_p), str(out_p)], check=True)
        outputs[name] = read_output_bin(out_p)

    for name, got in outputs.items():
        assert got["flags"] == 1
        assert got["ticks"] > 0
        assert got["freq"] > 0
        assert got["converged_fits"] == ref["converged_fits"], (
            f"{name} converged_fits {got['converged_fits']} != ref {ref['converged_fits']}"
        )
        for key in (
            "metrics", "dm_daily", "hln_daily", "dm_hourly", "hln_hourly",
            "forecasts_win", "forecasts_ens", "forecasts_ridge", "selected_lambda",
        ):
            diff = float(np.max(np.abs(got[key] - ref[key])))
            assert diff < 1e-8, f"{name} vs numpy mismatch on {key}: {diff}"
        assert np.array_equal(got["active_df"], ref["active_df"])


# ----------------------------------------------------------------------
# 3. Direct Native ARM64 Subnormal Math Probe (fn_log_f64)
# ----------------------------------------------------------------------
def test_direct_arm64_subnormal_log_probe(tmp_path: Path) -> None:
    xs = [
        5e-324,                      # smallest IEEE-754 subnormal (2^-1074)
        1e-320,                      # deep subnormal
        2.225073858507201e-308,      # largest subnormal
        2.2250738585072014e-308,     # smallest normal (2^-1022)
        1e-100,
        1e-12,
        0.5,
        math.sqrt(0.5),
        1.0,
        math.sqrt(2.0),
        2.0,
        1e100,
        1e308,
    ]
    a = Arm64Asm()
    emit_constants(a)
    for i, x in enumerate(xs):
        a.add_const_f64(f"px_{i}", x)
    emit_helpers(a)
    a.align_code(16)
    a.label("_start")
    a.sub_imm(31, 31, 128)
    for i in range(len(xs)):
        a.ldr_d_const(0, f"px_{i}")
        a.bl("fn_log_f64")
        a.str_d(0, 31, i * 8)
    a.movz(0, 1)
    a.mov_sp(1, 31)
    a.movz(2, len(xs) * 8)
    a.movz(16, SYS_WRITE)
    a.svc(0x80)
    a.movz(0, 0)
    a.movz(16, SYS_EXIT)
    a.svc(0x80)

    text_b, const_b = a.finalize()
    macho = build_macho_arm64(text_b, const_b, a.labels["_start"] * 4)
    probe_bin = tmp_path / "log_probe"
    probe_bin.write_bytes(macho)
    os.chmod(probe_bin, 0o755)
    subprocess.run(
        ["codesign", "-f", "-s", "-", str(probe_bin)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    raw = subprocess.check_output([str(probe_bin)])
    vals = struct.unpack(f"<{len(xs)}d", raw)
    for x, got in zip(xs, vals):
        exp = math.log(x)
        rel_err = abs(got - exp) / max(abs(exp), 1.0)
        assert math.isfinite(got) and rel_err < 1e-14, f"Subnormal/range log mismatch for {x}: {got} vs {exp}"


# ----------------------------------------------------------------------
# 4. Raw ARM64 Mach-O Binary Hygiene & Operand-Aware Reg-31 Audit
# ----------------------------------------------------------------------
def test_arm64_binary_hygiene_and_reg31_audit() -> None:
    assert BIN_ARM.stat().st_size <= 65536
    otool_l = subprocess.check_output(["otool", "-L", str(BIN_ARM)], text=True).strip().splitlines()
    assert len(otool_l) == 1, f"Unexpected linked libraries: {otool_l}"

    nm_res = subprocess.run(["nm", "-u", str(BIN_ARM)], capture_output=True, text=True, check=False)
    assert nm_res.returncode == 0
    assert nm_res.stdout.strip() == ""

    cs_res = subprocess.run(["codesign", "-vvv", str(BIN_ARM)], capture_output=True, text=True, check=False)
    assert cs_res.returncode == 0

    disasm = subprocess.check_output(["otool", "-tV", str(BIN_ARM)], text=True)
    assert not re.search(r"\budf\b", disasm, re.IGNORECASE)
    assert not re.search(r"\b[xw]18\b", disasm, re.IGNORECASE)
    neon_cnt = len(re.findall(r"\.(?:2d|16b)\b", disasm))
    assert neon_cnt >= 100

    # Operand-aware reg-31 (sp / xzr / wzr) misuse check across every decoded instruction
    for line in disasm.splitlines():
        m = re.match(r"^[0-9a-f]{16}\t([a-z0-9_.]+)\s*(.*)$", line)
        if not m:
            continue
        mnem, ops = m.group(1), m.group(2).strip()
        # xzr / wzr must NEVER be used as a memory base pointer [xzr...] / [wzr...]
        assert not re.search(r"\[\s*[xw]zr\b", ops), f"Zero register used as memory base: {line}"
        # sp must ONLY appear in valid stack-pointer ops (memory base [sp...], add/sub sp, or mov reg, sp)
        if re.search(r"\bsp\b", ops):
            valid_sp = (
                bool(re.search(r"\[\s*sp\b", ops))
                or (mnem in ("add", "sub") and re.match(r"^sp,\s*sp,\s*#", ops))
                or (mnem == "mov" and bool(re.match(r"^(?:x\d+|fp),\s*sp$", ops)))
            )
            assert valid_sp, f"Suspect sp register operand usage: {line}"


# ----------------------------------------------------------------------
# 5. Fail-Closed Manifest & Exact CLI Exclusivity Tests
# ----------------------------------------------------------------------
def test_fetch_data_verify_and_mutual_exclusivity(tmp_path: Path) -> None:
    fetch_script = REPO_ROOT / "scripts" / "fetch_data.py"
    # Mutually exclusive flags MUST fail with exact argparse exit code 2
    r_excl = subprocess.run(
        [sys.executable, str(fetch_script), "--verify", "--download"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_excl.returncode == 2

    # Real data/ passes read-only --verify
    r_ok = subprocess.run([sys.executable, str(fetch_script), "--verify"], capture_output=True, text=True, check=False)
    assert r_ok.returncode == 0

    # Extra untracked file in a cloned data/ MUST fail closed
    sandbox_repo = tmp_path / "repo"
    shutil.copytree(REPO_ROOT / "data", sandbox_repo / "data")
    (sandbox_repo / "scripts").mkdir()
    shutil.copy2(fetch_script, sandbox_repo / "scripts" / "fetch_data.py")

    assert subprocess.run([sys.executable, str(sandbox_repo / "scripts" / "fetch_data.py"), "--verify"], check=False).returncode == 0

    extra_f = sandbox_repo / "data" / "rogue.txt"
    extra_f.write_text("rogue")
    assert subprocess.run([sys.executable, str(sandbox_repo / "scripts" / "fetch_data.py"), "--verify"], check=False).returncode == 1
    extra_f.unlink()

    # Missing file MUST fail closed
    (sandbox_repo / "data" / "nyiso_nyc_panel_2024_2025.csv").unlink()
    assert subprocess.run([sys.executable, str(sandbox_repo / "scripts" / "fetch_data.py"), "--verify"], check=False).returncode == 1


# ----------------------------------------------------------------------
# 6. Repo Hygiene: Zero .github/workflows & Full Tracked-File Privacy Scan
# ----------------------------------------------------------------------
def test_repo_zero_github_and_privacy() -> None:
    assert not (REPO_ROOT / ".github").exists()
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

    tracked = subprocess.check_output(["git", "ls-files"], cwd=REPO_ROOT, text=True).splitlines()
    assert tracked, "Expected tracked git files"
    for rel in tracked:
        p = REPO_ROOT / rel
        if not p.is_file():
            continue
        raw = p.read_bytes()
        assert not pat.search(raw), f"Private path, email, or host identifier found in tracked file: {rel}"

    receipt_p = REPO_ROOT / "results" / "nyiso_nyc_receipt.json"
    if receipt_p.is_file():
        data = json.loads(receipt_p.read_text(encoding="utf-8"))
        assert (
            data["empirical_metrics"]["LEAR-Ensemble"]["mae_usd_mwh"]
            < data["empirical_metrics"]["Seasonal-Naive"]["mae_usd_mwh"]
        )
