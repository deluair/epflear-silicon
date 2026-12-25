#!/usr/bin/env python3
"""Raw Apple Silicon ARM64+NEON Mach-O binary emitter for epflear-silicon.

Emits a standalone static ARM64 Mach-O executable (`dist/epflear_arm64`, <= 65,536 B,
zero libc/libm imports, zero LC_LOAD_DYLIB, ad-hoc codesigned) implementing:
  - Lago et al. (2021)-inspired LEAR variant active-set covariance-update Lasso path
  - 4x4 register-blocked NEON SYRK & GEMM (16 FP64 NEON accumulators v16..v31)
  - Active-submatrix G_act + 128B Rank-8 delayed-flush active-set coordinate descent
  - Subnormal-safe IEEE-754 FP64 ln(x) for AICc / BIC penalty selection
  - Cholesky Ridge benchmark, forecast metrics (MAE/RMSE/sMAPE/rMAE), and DM/HLN tests
  - TOCTOU-free aliasing guard, private input copy, input & post-compute finiteness guards
"""

from __future__ import annotations

import math
import os
import struct
import subprocess
import sys
from pathlib import Path

# macOS ARM64 BSD syscalls
SYS_EXIT = 1
SYS_READ = 3
SYS_WRITE = 4
SYS_OPEN = 5
SYS_CLOSE = 6
SYS_MUNMAP = 73
SYS_MMAP = 197
SYS_FTRUNCATE = 201
SYS_FSTAT64 = 339

O_RDONLY = 0
O_WRONLY_CREAT = 0x201  # O_WRONLY | O_CREAT (NO O_TRUNC!)
PROT_RW = 0x3
MAP_PRIV_ANON = 0x1002
EINTR = 4

# struct stat offsets on macOS ARM64 (verified against <sys/stat.h>)
STAT_SIZE = 144
STAT_OFF_DEV = 0     # uint32_t
STAT_OFF_INO = 8     # uint64_t
STAT_OFF_SIZE = 96   # int64_t

# Protocol constants
EPFL_IN_MAGIC = 0x003130764C465045   # "EPFLv01\0"
EPFL_OUT_MAGIC = 0x003130764F465045  # "EPFOv01\0"
IN_HDR_SIZE = 96
OUT_HDR_SIZE = 64
MAX_INPUT_BYTES = 256 * 1024 * 1024

# Exact exit codes matching epflear_common.h
RC_OK = 0
RC_USAGE = 1
RC_IN_IO = 2
RC_BAD_MAGIC = 3
RC_BAD_DIMS = 4
RC_BAD_SIZE = 5
RC_IN_NONFINITE = 6
RC_ALIAS = 7
RC_OUT_IO = 8
RC_OUT_NONFINITE = 9

# ARM64 condition codes
COND_EQ = 0x0
COND_NE = 0x1
COND_CS = 0x2  # HS / carry set
COND_CC = 0x3  # LO / carry clear
COND_MI = 0x4
COND_PL = 0x5
COND_HI = 0x8
COND_LS = 0x9
COND_GE = 0xA
COND_LT = 0xB
COND_GT = 0xC
COND_LE = 0xD

SP = 31
XZR = 31
WZR = 31
LR = 30
FP = 29

NOP = 0xD503201F


def _chk_gpr(r: int, allow_31: bool = False) -> int:
    if r == 18:
        raise ValueError("Forbidden platform register x18")
    if not (0 <= r <= (31 if allow_31 else 30)):
        raise ValueError(f"Invalid GPR {r} (allow_31={allow_31})")
    return r


def _chk_vec(v: int) -> int:
    if not (0 <= v <= 31):
        raise ValueError(f"Invalid SIMD/FP register {v}")
    return v


class Arm64Asm:
    """Minimal, strictly-checked ARM64 + NEON FP64 assembler with constant pool."""

    def __init__(self) -> None:
        self.code: list[int] = []
        self.labels: dict[str, int] = {}
        self.fixups: list[tuple[int, str, str, int]] = []  # (idx, kind, label, reg)
        self.consts: list[tuple[str, bytes]] = []
        self.const_offsets: dict[str, int] = {}
        self._const_size = 0

    def pc(self) -> int:
        return len(self.code) * 4

    def emit(self, insn: int) -> None:
        self.code.append(insn & 0xFFFFFFFF)

    def label(self, name: str) -> None:
        if name in self.labels:
            raise ValueError(f"Duplicate label {name}")
        self.labels[name] = len(self.code)

    def align_code(self, nbytes: int = 16) -> None:
        while (len(self.code) * 4) % nbytes != 0:
            self.emit(NOP)

    def add_const_f64(self, name: str, val: float) -> str:
        if name not in self.const_offsets:
            self.const_offsets[name] = self._const_size
            self.consts.append((name, struct.pack("<d", val)))
            self._const_size += 8
        return name

    def add_const_u64(self, name: str, val: int) -> str:
        if name not in self.const_offsets:
            self.const_offsets[name] = self._const_size
            self.consts.append((name, struct.pack("<Q", val)))
            self._const_size += 8
        return name

    # --- Basic & System Instructions ---
    def nop(self) -> None:
        self.emit(NOP)

    def svc(self, imm16: int = 0x80) -> None:
        self.emit(0xD4000001 | ((imm16 & 0xFFFF) << 5))

    def ret(self) -> None:
        self.emit(0xD65F03C0)

    def isb(self) -> None:
        self.emit(0xD5033FDF)

    def mrs_cntvct(self, rt: int) -> None:
        _chk_gpr(rt)
        self.emit(0xD53BE040 | rt)

    def mrs_cntfrq(self, rt: int) -> None:
        _chk_gpr(rt)
        self.emit(0xD53BE000 | rt)

    # --- Integer Moves & Immediates ---
    def movz(self, rd: int, imm16: int, shift: int = 0, sf: int = 1) -> None:
        _chk_gpr(rd)
        hw = shift // 16
        assert shift in (0, 16, 32, 48)
        self.emit((sf << 31) | 0x52800000 | (hw << 21) | ((imm16 & 0xFFFF) << 5) | rd)

    def movk(self, rd: int, imm16: int, shift: int = 0, sf: int = 1) -> None:
        _chk_gpr(rd)
        hw = shift // 16
        assert shift in (0, 16, 32, 48)
        self.emit((sf << 31) | 0x72800000 | (hw << 21) | ((imm16 & 0xFFFF) << 5) | rd)

    def movn(self, rd: int, imm16: int, shift: int = 0, sf: int = 1) -> None:
        _chk_gpr(rd)
        hw = shift // 16
        assert shift in (0, 16, 32, 48)
        self.emit((sf << 31) | 0x12800000 | (hw << 21) | ((imm16 & 0xFFFF) << 5) | rd)

    def mov_imm64(self, rd: int, val: int) -> None:
        val &= 0xFFFFFFFFFFFFFFFF
        if val == 0:
            self.movz(rd, 0, 0, 1)
            return
        if val == 0xFFFFFFFFFFFFFFFF:
            self.movn(rd, 0, 0, 1)
            return
        first = True
        for sh in (0, 16, 32, 48):
            chunk = (val >> sh) & 0xFFFF
            if chunk != 0:
                if first:
                    self.movz(rd, chunk, sh, 1)
                    first = False
                else:
                    self.movk(rd, chunk, sh, 1)

    def mov_reg(self, rd: int, rm: int) -> None:
        _chk_gpr(rd)
        _chk_gpr(rm, allow_31=True)
        # ORR Xd, XZR, Xm
        self.emit(0xAA0003E0 | (rm << 16) | rd)

    def mov_sp(self, rd: int, rn: int) -> None:
        _chk_gpr(rd, allow_31=True)
        _chk_gpr(rn, allow_31=True)
        # ADD Xd, Xn, #0 (uses SP when reg==31)
        self.emit(0x91000000 | (rn << 5) | rd)

    # --- Integer Arithmetic ---
    def add_imm(self, rd: int, rn: int, imm12: int, shift12: int = 0, sf: int = 1) -> None:
        _chk_gpr(rd, allow_31=True)
        _chk_gpr(rn, allow_31=True)
        assert 0 <= imm12 < 4096
        self.emit((sf << 31) | 0x11000000 | (shift12 << 22) | (imm12 << 10) | (rn << 5) | rd)

    def sub_imm(self, rd: int, rn: int, imm12: int, shift12: int = 0, sf: int = 1) -> None:
        _chk_gpr(rd, allow_31=True)
        _chk_gpr(rn, allow_31=True)
        assert 0 <= imm12 < 4096
        self.emit((sf << 31) | 0x51000000 | (shift12 << 22) | (imm12 << 10) | (rn << 5) | rd)

    def subs_imm(self, rd: int, rn: int, imm12: int, shift12: int = 0, sf: int = 1) -> None:
        _chk_gpr(rd, allow_31=True)
        _chk_gpr(rn, allow_31=True)
        assert 0 <= imm12 < 4096
        self.emit((sf << 31) | 0x71000000 | (shift12 << 22) | (imm12 << 10) | (rn << 5) | rd)

    def cmp_imm(self, rn: int, imm12: int, sf: int = 1) -> None:
        self.subs_imm(XZR, rn, imm12, 0, sf)

    def add_reg(self, rd: int, rn: int, rm: int, shift_amt: int = 0, sf: int = 1) -> None:
        _chk_gpr(rd)
        _chk_gpr(rn)
        _chk_gpr(rm)
        assert 0 <= shift_amt < 64
        self.emit((sf << 31) | 0x0B000000 | (rm << 16) | (shift_amt << 10) | (rn << 5) | rd)

    def sub_reg(self, rd: int, rn: int, rm: int, shift_amt: int = 0, sf: int = 1) -> None:
        _chk_gpr(rd)
        _chk_gpr(rn)
        _chk_gpr(rm)
        assert 0 <= shift_amt < 64
        self.emit((sf << 31) | 0x4B000000 | (rm << 16) | (shift_amt << 10) | (rn << 5) | rd)

    def subs_reg(self, rd: int, rn: int, rm: int, sf: int = 1) -> None:
        _chk_gpr(rd, allow_31=True)
        _chk_gpr(rn)
        _chk_gpr(rm)
        self.emit((sf << 31) | 0x6B000000 | (rm << 16) | (rn << 5) | rd)

    def cmp_reg(self, rn: int, rm: int, sf: int = 1) -> None:
        self.subs_reg(XZR, rn, rm, sf)

    def mul(self, rd: int, rn: int, rm: int, sf: int = 1) -> None:
        _chk_gpr(rd)
        _chk_gpr(rn)
        _chk_gpr(rm)
        # MADD rd, rn, rm, xzr
        self.emit((sf << 31) | 0x1B007C00 | (rm << 16) | (rn << 5) | rd)

    def madd(self, rd: int, rn: int, rm: int, ra: int, sf: int = 1) -> None:
        _chk_gpr(rd)
        _chk_gpr(rn)
        _chk_gpr(rm)
        _chk_gpr(ra)
        self.emit((sf << 31) | 0x1B000000 | (rm << 16) | (ra << 10) | (rn << 5) | rd)

    def lsl_imm(self, rd: int, rn: int, shift: int, sf: int = 1) -> None:
        _chk_gpr(rd)
        _chk_gpr(rn)
        bits = 64 if sf else 32
        assert 0 < shift < bits
        immr = (bits - shift) % bits
        imms = bits - 1 - shift
        n = sf
        self.emit((sf << 31) | 0x53000000 | (n << 22) | (immr << 16) | (imms << 10) | (rn << 5) | rd)

    def lsr_imm(self, rd: int, rn: int, shift: int, sf: int = 1) -> None:
        _chk_gpr(rd)
        _chk_gpr(rn)
        bits = 64 if sf else 32
        assert 0 < shift < bits
        immr = shift
        imms = bits - 1
        n = sf
        self.emit((sf << 31) | 0x53000000 | (n << 22) | (immr << 16) | (imms << 10) | (rn << 5) | rd)

    def and_reg(self, rd: int, rn: int, rm: int, sf: int = 1) -> None:
        _chk_gpr(rd)
        _chk_gpr(rn)
        _chk_gpr(rm)
        self.emit((sf << 31) | 0x0A000000 | (rm << 16) | (rn << 5) | rd)

    def orr_reg(self, rd: int, rn: int, rm: int, sf: int = 1) -> None:
        _chk_gpr(rd)
        _chk_gpr(rn)
        _chk_gpr(rm)
        self.emit((sf << 31) | 0x2A000000 | (rm << 16) | (rn << 5) | rd)

    def bic_reg(self, rd: int, rn: int, rm: int, sf: int = 1) -> None:
        _chk_gpr(rd)
        _chk_gpr(rn)
        _chk_gpr(rm)
        self.emit((sf << 31) | 0x0A200000 | (rm << 16) | (rn << 5) | rd)

    def csel(self, rd: int, rn: int, rm: int, cond: int, sf: int = 1) -> None:
        _chk_gpr(rd)
        _chk_gpr(rn, allow_31=True)
        _chk_gpr(rm, allow_31=True)
        self.emit((sf << 31) | 0x1A800000 | (rm << 16) | (cond << 12) | (rn << 5) | rd)

    # --- Memory (Integer) ---
    def ldr_x_post(self, rt: int, rn: int, off: int) -> None:
        _chk_gpr(rt)
        _chk_gpr(rn, allow_31=True)
        assert -256 <= off <= 255
        self.emit(0xF8400400 | ((off & 0x1FF) << 12) | (rn << 5) | rt)

    def ldr_x(self, rt: int, rn: int, off: int = 0) -> None:
        _chk_gpr(rt)
        _chk_gpr(rn, allow_31=True)
        assert off >= 0 and off % 8 == 0 and (off // 8) < 4096
        self.emit(0xF9400000 | ((off // 8) << 10) | (rn << 5) | rt)

    def str_x(self, rt: int, rn: int, off: int = 0) -> None:
        _chk_gpr(rt, allow_31=True)
        _chk_gpr(rn, allow_31=True)
        assert off >= 0 and off % 8 == 0 and (off // 8) < 4096
        self.emit(0xF9000000 | ((off // 8) << 10) | (rn << 5) | rt)

    def ldr_w(self, rt: int, rn: int, off: int = 0) -> None:
        _chk_gpr(rt)
        _chk_gpr(rn, allow_31=True)
        assert off >= 0 and off % 4 == 0 and (off // 4) < 4096
        self.emit(0xB9400000 | ((off // 4) << 10) | (rn << 5) | rt)

    def str_w(self, rt: int, rn: int, off: int = 0) -> None:
        _chk_gpr(rt, allow_31=True)
        _chk_gpr(rn, allow_31=True)
        assert off >= 0 and off % 4 == 0 and (off // 4) < 4096
        self.emit(0xB9000000 | ((off // 4) << 10) | (rn << 5) | rt)

    def ldrb(self, rt: int, rn: int, off: int = 0) -> None:
        _chk_gpr(rt)
        _chk_gpr(rn, allow_31=True)
        assert 0 <= off < 4096
        self.emit(0x39400000 | (off << 10) | (rn << 5) | rt)

    def strb(self, rt: int, rn: int, off: int = 0) -> None:
        _chk_gpr(rt, allow_31=True)
        _chk_gpr(rn, allow_31=True)
        assert 0 <= off < 4096
        self.emit(0x39000000 | (off << 10) | (rn << 5) | rt)

    def ldr_w_reg(self, rt: int, rn: int, rm: int, shift2: int = 1) -> None:
        _chk_gpr(rt)
        _chk_gpr(rn, allow_31=True)
        _chk_gpr(rm)
        self.emit(0xB8606800 | (rm << 16) | (shift2 << 12) | (rn << 5) | rt)

    def str_w_reg(self, rt: int, rn: int, rm: int, shift2: int = 1) -> None:
        _chk_gpr(rt, allow_31=True)
        _chk_gpr(rn, allow_31=True)
        _chk_gpr(rm)
        self.emit(0xB8206800 | (rm << 16) | (shift2 << 12) | (rn << 5) | rt)

    def ldrb_reg(self, rt: int, rn: int, rm: int) -> None:
        _chk_gpr(rt)
        _chk_gpr(rn, allow_31=True)
        _chk_gpr(rm)
        self.emit(0x38606800 | (rm << 16) | (rn << 5) | rt)

    def strb_reg(self, rt: int, rn: int, rm: int) -> None:
        _chk_gpr(rt, allow_31=True)
        _chk_gpr(rn, allow_31=True)
        _chk_gpr(rm)
        self.emit(0x38206800 | (rm << 16) | (rn << 5) | rt)

    def ldr_x_reg(self, rt: int, rn: int, rm: int, shift3: int = 1) -> None:
        _chk_gpr(rt)
        _chk_gpr(rn, allow_31=True)
        _chk_gpr(rm)
        self.emit(0xF8606800 | (rm << 16) | (shift3 << 12) | (rn << 5) | rt)

    def str_x_reg(self, rt: int, rn: int, rm: int, shift3: int = 1) -> None:
        _chk_gpr(rt, allow_31=True)
        _chk_gpr(rn, allow_31=True)
        _chk_gpr(rm)
        self.emit(0xF8206800 | (rm << 16) | (shift3 << 12) | (rn << 5) | rt)

    def stp_x(self, rt1: int, rt2: int, rn: int, off: int = 0, mode: str = "signed") -> None:
        _chk_gpr(rt1, allow_31=True)
        _chk_gpr(rt2, allow_31=True)
        _chk_gpr(rn, allow_31=True)
        assert off % 8 == 0 and -512 <= off <= 504
        imm7 = (off // 8) & 0x7F
        base = {"signed": 0xA9000000, "pre": 0xA9800000, "post": 0xA8800000}[mode]
        self.emit(base | (imm7 << 15) | (rt2 << 10) | (rn << 5) | rt1)

    def ldp_x(self, rt1: int, rt2: int, rn: int, off: int = 0, mode: str = "signed") -> None:
        _chk_gpr(rt1)
        _chk_gpr(rt2)
        _chk_gpr(rn, allow_31=True)
        assert off % 8 == 0 and -512 <= off <= 504
        imm7 = (off // 8) & 0x7F
        base = {"signed": 0xA9400000, "pre": 0xA9C00000, "post": 0xA8C00000}[mode]
        self.emit(base | (imm7 << 15) | (rt2 << 10) | (rn << 5) | rt1)

    # --- Memory (Scalar FP64 D and 128-bit NEON Q) ---
    def ldr_d(self, vt: int, rn: int, off: int = 0) -> None:
        _chk_vec(vt)
        _chk_gpr(rn, allow_31=True)
        assert off >= 0 and off % 8 == 0 and (off // 8) < 4096
        self.emit(0xFD400000 | ((off // 8) << 10) | (rn << 5) | vt)

    def str_d(self, vt: int, rn: int, off: int = 0) -> None:
        _chk_vec(vt)
        _chk_gpr(rn, allow_31=True)
        assert off >= 0 and off % 8 == 0 and (off // 8) < 4096
        self.emit(0xFD000000 | ((off // 8) << 10) | (rn << 5) | vt)

    def ldr_d_post(self, vt: int, rn: int, off: int) -> None:
        _chk_vec(vt)
        _chk_gpr(rn, allow_31=True)
        assert -256 <= off <= 255
        self.emit(0xFC400400 | ((off & 0x1FF) << 12) | (rn << 5) | vt)

    def str_d_post(self, vt: int, rn: int, off: int) -> None:
        _chk_vec(vt)
        _chk_gpr(rn, allow_31=True)
        assert -256 <= off <= 255
        self.emit(0xFC000400 | ((off & 0x1FF) << 12) | (rn << 5) | vt)

    def ldr_d_reg(self, vt: int, rn: int, rm: int, shift3: int = 1) -> None:
        _chk_vec(vt)
        _chk_gpr(rn, allow_31=True)
        _chk_gpr(rm)
        self.emit(0xFC606800 | (rm << 16) | (shift3 << 12) | (rn << 5) | vt)

    def str_d_reg(self, vt: int, rn: int, rm: int, shift3: int = 1) -> None:
        _chk_vec(vt)
        _chk_gpr(rn, allow_31=True)
        _chk_gpr(rm)
        self.emit(0xFC206800 | (rm << 16) | (shift3 << 12) | (rn << 5) | vt)

    def ldr_q(self, vt: int, rn: int, off: int = 0) -> None:
        _chk_vec(vt)
        _chk_gpr(rn, allow_31=True)
        assert off >= 0 and off % 16 == 0 and (off // 16) < 4096
        self.emit(0x3DC00000 | ((off // 16) << 10) | (rn << 5) | vt)

    def str_q(self, vt: int, rn: int, off: int = 0) -> None:
        _chk_vec(vt)
        _chk_gpr(rn, allow_31=True)
        assert off >= 0 and off % 16 == 0 and (off // 16) < 4096
        self.emit(0x3D800000 | ((off // 16) << 10) | (rn << 5) | vt)

    def ldr_q_post(self, vt: int, rn: int, off: int) -> None:
        _chk_vec(vt)
        _chk_gpr(rn, allow_31=True)
        assert -256 <= off <= 255
        self.emit(0x3CC00400 | ((off & 0x1FF) << 12) | (rn << 5) | vt)

    def str_q_post(self, vt: int, rn: int, off: int) -> None:
        _chk_vec(vt)
        _chk_gpr(rn, allow_31=True)
        assert -256 <= off <= 255
        self.emit(0x3C800400 | ((off & 0x1FF) << 12) | (rn << 5) | vt)

    def ldp_d(self, vt1: int, vt2: int, rn: int, off: int = 0, mode: str = "signed") -> None:
        _chk_vec(vt1)
        _chk_vec(vt2)
        _chk_gpr(rn, allow_31=True)
        assert off % 8 == 0 and -512 <= off <= 504
        imm7 = (off // 8) & 0x7F
        base = {"signed": 0x6D400000, "pre": 0x6DC00000, "post": 0x6CC00000}[mode]
        self.emit(base | (imm7 << 15) | (vt2 << 10) | (rn << 5) | vt1)

    def stp_d(self, vt1: int, vt2: int, rn: int, off: int = 0, mode: str = "signed") -> None:
        _chk_vec(vt1)
        _chk_vec(vt2)
        _chk_gpr(rn, allow_31=True)
        assert off % 8 == 0 and -512 <= off <= 504
        imm7 = (off // 8) & 0x7F
        base = {"signed": 0x6D000000, "pre": 0x6D800000, "post": 0x6C800000}[mode]
        self.emit(base | (imm7 << 15) | (vt2 << 10) | (rn << 5) | vt1)

    def ldp_q(self, vt1: int, vt2: int, rn: int, off: int = 0, mode: str = "signed") -> None:
        _chk_vec(vt1)
        _chk_vec(vt2)
        _chk_gpr(rn, allow_31=True)
        assert off % 16 == 0 and -1024 <= off <= 1008
        imm7 = (off // 16) & 0x7F
        base = {"signed": 0xAD400000, "pre": 0xADC00000, "post": 0xACC00000}[mode]
        self.emit(base | (imm7 << 15) | (vt2 << 10) | (rn << 5) | vt1)

    def stp_q(self, vt1: int, vt2: int, rn: int, off: int = 0, mode: str = "signed") -> None:
        _chk_vec(vt1)
        _chk_vec(vt2)
        _chk_gpr(rn, allow_31=True)
        assert off % 16 == 0 and -1024 <= off <= 1008
        imm7 = (off // 16) & 0x7F
        base = {"signed": 0xAD000000, "pre": 0xAD800000, "post": 0xAC800000}[mode]
        self.emit(base | (imm7 << 15) | (vt2 << 10) | (rn << 5) | vt1)

    # --- PC-Relative Constant Load ---
    def ldr_d_const(self, vt: int, name: str) -> None:
        _chk_vec(vt)
        assert name in self.const_offsets
        self.fixups.append((len(self.code), "ldr_d_const", name, vt))
        self.emit(0x5C000000 | vt)  # LDR Dt, label

    def ldr_x_const(self, rt: int, name: str) -> None:
        _chk_gpr(rt)
        assert name in self.const_offsets
        self.fixups.append((len(self.code), "ldr_x_const", name, rt))
        self.emit(0x58000000 | rt)  # LDR Xt, label

    # --- Scalar FP64 Instructions ---
    def fmov_d_x(self, vd: int, rn: int) -> None:
        _chk_vec(vd)
        _chk_gpr(rn, allow_31=True)
        self.emit(0x9E670000 | (rn << 5) | vd)

    def fmov_x_d(self, rd: int, vn: int) -> None:
        _chk_gpr(rd)
        _chk_vec(vn)
        self.emit(0x9E660000 | (vn << 5) | rd)

    def fmov_d(self, vd: int, vn: int) -> None:
        _chk_vec(vd)
        _chk_vec(vn)
        self.emit(0x1E604000 | (vn << 5) | vd)

    def scvtf_d_x(self, vd: int, rn: int) -> None:
        _chk_vec(vd)
        _chk_gpr(rn)
        self.emit(0x9E620000 | (rn << 5) | vd)

    def ucvtf_d_x(self, vd: int, rn: int) -> None:
        _chk_vec(vd)
        _chk_gpr(rn)
        self.emit(0x9E630000 | (rn << 5) | vd)

    def fcvtzs_x_d(self, rd: int, vn: int) -> None:
        _chk_gpr(rd)
        _chk_vec(vn)
        self.emit(0x9E780000 | (vn << 5) | rd)

    def fadd_d(self, vd: int, vn: int, vm: int) -> None:
        _chk_vec(vd); _chk_vec(vn); _chk_vec(vm)
        self.emit(0x1E602800 | (vm << 16) | (vn << 5) | vd)

    def fsub_d(self, vd: int, vn: int, vm: int) -> None:
        _chk_vec(vd); _chk_vec(vn); _chk_vec(vm)
        self.emit(0x1E603800 | (vm << 16) | (vn << 5) | vd)

    def fmul_d(self, vd: int, vn: int, vm: int) -> None:
        _chk_vec(vd); _chk_vec(vn); _chk_vec(vm)
        self.emit(0x1E600800 | (vm << 16) | (vn << 5) | vd)

    def fdiv_d(self, vd: int, vn: int, vm: int) -> None:
        _chk_vec(vd); _chk_vec(vn); _chk_vec(vm)
        self.emit(0x1E601800 | (vm << 16) | (vn << 5) | vd)

    def fmadd_d(self, vd: int, vn: int, vm: int, va: int) -> None:
        _chk_vec(vd); _chk_vec(vn); _chk_vec(vm); _chk_vec(va)
        self.emit(0x1F400000 | (vm << 16) | (va << 10) | (vn << 5) | vd)

    def fmsub_d(self, vd: int, vn: int, vm: int, va: int) -> None:
        _chk_vec(vd); _chk_vec(vn); _chk_vec(vm); _chk_vec(va)
        self.emit(0x1F408000 | (vm << 16) | (va << 10) | (vn << 5) | vd)

    def fabs_d(self, vd: int, vn: int) -> None:
        _chk_vec(vd); _chk_vec(vn)
        self.emit(0x1E60C000 | (vn << 5) | vd)

    def fneg_d(self, vd: int, vn: int) -> None:
        _chk_vec(vd); _chk_vec(vn)
        self.emit(0x1E614000 | (vn << 5) | vd)

    def fsqrt_d(self, vd: int, vn: int) -> None:
        _chk_vec(vd); _chk_vec(vn)
        self.emit(0x1E61C000 | (vn << 5) | vd)

    def fcmp_d(self, vn: int, vm: int) -> None:
        _chk_vec(vn); _chk_vec(vm)
        self.emit(0x1E602000 | (vm << 16) | (vn << 5))

    def fcmp_d_zero(self, vn: int) -> None:
        _chk_vec(vn)
        self.emit(0x1E602008 | (vn << 5))

    def fcsel_d(self, vd: int, vn: int, vm: int, cond: int) -> None:
        _chk_vec(vd); _chk_vec(vn); _chk_vec(vm)
        self.emit(0x1E600C00 | (vm << 16) | (cond << 12) | (vn << 5) | vd)

    # --- NEON Vector FP64 (.2d) Instructions ---
    def movi_zero_2d(self, vd: int) -> None:
        _chk_vec(vd)
        self.emit(0x6F00E400 | vd)  # MOVI Vd.2D, #0

    def movi_zero_16b(self, vd: int) -> None:
        self.movi_zero_2d(vd)

    def dup_2d_lane0(self, vd: int, vn: int) -> None:
        _chk_vec(vd); _chk_vec(vn)
        self.emit(0x4E080400 | (vn << 5) | vd)  # DUP Vd.2D, Vn.D[0]

    def fadd_2d(self, vd: int, vn: int, vm: int) -> None:
        _chk_vec(vd); _chk_vec(vn); _chk_vec(vm)
        self.emit(0x4E60D400 | (vm << 16) | (vn << 5) | vd)

    def fsub_2d(self, vd: int, vn: int, vm: int) -> None:
        _chk_vec(vd); _chk_vec(vn); _chk_vec(vm)
        self.emit(0x4EE0D400 | (vm << 16) | (vn << 5) | vd)

    def fmul_2d(self, vd: int, vn: int, vm: int) -> None:
        _chk_vec(vd); _chk_vec(vn); _chk_vec(vm)
        self.emit(0x6E60DC00 | (vm << 16) | (vn << 5) | vd)

    def fmla_2d(self, vd: int, vn: int, vm: int) -> None:
        _chk_vec(vd); _chk_vec(vn); _chk_vec(vm)
        self.emit(0x4E60CC00 | (vm << 16) | (vn << 5) | vd)

    def fmls_2d(self, vd: int, vn: int, vm: int) -> None:
        _chk_vec(vd); _chk_vec(vn); _chk_vec(vm)
        self.emit(0x4EE0CC00 | (vm << 16) | (vn << 5) | vd)

    def fmls_2d_elem(self, vd: int, vn: int, vm: int, idx: int) -> None:
        _chk_vec(vd); _chk_vec(vn); _chk_vec(vm)
        assert idx in (0, 1)
        self.emit(0x4FC05000 | (vm << 16) | (idx << 11) | (vn << 5) | vd)

    def fcmeq_2d_zero(self, vd: int, vn: int) -> None:
        _chk_vec(vd); _chk_vec(vn)
        self.emit(0x4EE0D800 | (vn << 5) | vd)  # FCMEQ Vd.2D, Vn.2D, #0.0

    def add_2d(self, vd: int, vn: int, vm: int) -> None:
        _chk_vec(vd); _chk_vec(vn); _chk_vec(vm)
        self.emit(0x4EE08400 | (vm << 16) | (vn << 5) | vd)  # ADD Vd.2D, Vn.2D, Vm.2D

    def addp_d(self, vd: int, vn: int) -> None:
        _chk_vec(vd); _chk_vec(vn)
        self.emit(0x5EF1B800 | (vn << 5) | vd)  # ADDP Dd, Vn.2D

    def faddp_2d(self, vd: int, vn: int, vm: int) -> None:
        _chk_vec(vd); _chk_vec(vn); _chk_vec(vm)
        self.emit(0x6E60D400 | (vm << 16) | (vn << 5) | vd)

    def faddp_d(self, vd: int, vn: int) -> None:
        _chk_vec(vd); _chk_vec(vn)
        self.emit(0x7E70D800 | (vn << 5) | vd)  # FADDP Dd, Vn.2D

    def trn1_2d(self, vd: int, vn: int, vm: int) -> None:
        _chk_vec(vd); _chk_vec(vn); _chk_vec(vm)
        self.emit(0x4EC02800 | (vm << 16) | (vn << 5) | vd)

    def trn2_2d(self, vd: int, vn: int, vm: int) -> None:
        _chk_vec(vd); _chk_vec(vn); _chk_vec(vm)
        self.emit(0x4EC06800 | (vm << 16) | (vn << 5) | vd)

    # --- Branches ---
    def b(self, target: str) -> None:
        self.fixups.append((len(self.code), "b", target, 0))
        self.emit(0x14000000)

    def bl(self, target: str) -> None:
        self.fixups.append((len(self.code), "bl", target, 0))
        self.emit(0x94000000)

    def b_cond(self, cond: int, target: str) -> None:
        self.fixups.append((len(self.code), "b_cond", target, cond))
        self.emit(0x54000000 | cond)

    def cbz(self, rt: int, target: str, sf: int = 1) -> None:
        _chk_gpr(rt)
        self.fixups.append((len(self.code), "cbz", target, (sf << 5) | rt))
        self.emit((sf << 31) | 0x34000000 | rt)

    def cbnz(self, rt: int, target: str, sf: int = 1) -> None:
        _chk_gpr(rt)
        self.fixups.append((len(self.code), "cbnz", target, (sf << 5) | rt))
        self.emit((sf << 31) | 0x35000000 | rt)

    def finalize(self) -> tuple[bytes, bytes]:
        """Resolve all branch and constant-pool fixups and return (text_bytes, const_bytes)."""
        self.align_code(16)
        text_size = len(self.code) * 4

        for idx, kind, target, extra in self.fixups:
            if kind in ("b", "bl"):
                tgt = self.labels[target]
                delta = tgt - idx
                assert -(1 << 25) <= delta < (1 << 25), f"Branch out of range: {target}"
                self.code[idx] |= delta & 0x03FFFFFF
            elif kind in ("b_cond", "cbz", "cbnz"):
                tgt = self.labels[target]
                delta = tgt - idx
                assert -(1 << 18) <= delta < (1 << 18), f"Cond branch out of range: {target}"
                self.code[idx] |= (delta & 0x7FFFF) << 5
            elif kind in ("ldr_d_const", "ldr_x_const"):
                const_byte_off = text_size + self.const_offsets[target]
                pc_byte_off = idx * 4
                byte_delta = const_byte_off - pc_byte_off
                assert byte_delta % 4 == 0
                imm19 = byte_delta // 4
                assert -(1 << 18) <= imm19 < (1 << 18), f"Const load out of range: {target}"
                self.code[idx] |= (imm19 & 0x7FFFF) << 5
            else:
                raise ValueError(f"Unknown fixup kind {kind}")

        text_bytes = b"".join(struct.pack("<I", insn) for insn in self.code)
        const_bytes = b"".join(raw for _, raw in self.consts)
        return text_bytes, const_bytes


def emit_constants(a: Arm64Asm) -> None:
    a.add_const_u64("in_magic", EPFL_IN_MAGIC)
    a.add_const_u64("out_magic", EPFL_OUT_MAGIC)
    a.add_const_u64("max_in_bytes", MAX_INPUT_BYTES)
    a.add_const_u64("exp_mask", 0x7FF0000000000000)
    a.add_const_u64("mant_mask", 0x000FFFFFFFFFFFFF)
    a.add_const_u64("exp_one", 0x3FF0000000000000)
    a.add_const_f64("c_zero", 0.0)
    a.add_const_f64("c_half", 0.5)
    a.add_const_f64("c_one", 1.0)
    a.add_const_f64("c_two", 2.0)
    a.add_const_f64("c_200", 200.0)
    a.add_const_f64("c_1e12m", 1e-12)
    a.add_const_f64("c_1e15m", 1e-15)
    a.add_const_f64("c_1e18m", 1e-18)
    a.add_const_f64("c_1e30m", 1e-30)
    a.add_const_f64("c_1e300", 1e300)
    a.add_const_f64("c_2p54", float(1 << 54))
    a.add_const_f64("c_sqrt2", math.sqrt(2.0))
    # Cody-Waite split of ln(2) for full 53-bit precision
    ln2_hi = struct.unpack("<d", struct.pack("<d", 0.693147180369123816490))[0]
    ln2_lo = math.log(2.0) - ln2_hi
    a.add_const_f64("c_ln2_hi", ln2_hi)
    a.add_const_f64("c_ln2_lo", ln2_lo)
    # Odd series coefficients 1/(2k+1) for ln(m) = 2*t*(1 + s/3 + ... + s^8/17)
    for k in range(1, 9):
        a.add_const_f64(f"c_inv{2 * k + 1}", 1.0 / (2 * k + 1))


def emit_helpers(a: Arm64Asm) -> None:
    # ------------------------------------------------------------------
    # fn_log_f64: subnormal-safe IEEE-754 FP64 ln(d0) -> d0
    # Clobbers: x0, x1, x2, d0..d6
    # ------------------------------------------------------------------
    a.align_code(16)
    a.label("fn_log_f64")
    a.fmov_x_d(0, 0)
    a.lsr_imm(1, 0, 52)
    a.movz(2, 0x7FF)
    a.and_reg(1, 1, 2)
    a.cbnz(1, "log_normal")
    # Subnormal input: scale by 2^54 and bias exponent by -54
    a.ldr_d_const(1, "c_2p54")
    a.fmul_d(0, 0, 1)
    a.fmov_x_d(0, 0)
    a.lsr_imm(1, 0, 52)
    a.and_reg(1, 1, 2)
    a.sub_imm(1, 1, 54)
    a.label("log_normal")
    a.sub_imm(1, 1, 1023)  # x1 = signed unbiased exponent
    # Extract mantissa in [1.0, 2.0)
    a.ldr_x_const(2, "mant_mask")
    a.and_reg(0, 0, 2)
    a.ldr_x_const(2, "exp_one")
    a.orr_reg(0, 0, 2)
    a.fmov_d_x(0, 0)
    # If m > sqrt(2), m *= 0.5, exp += 1
    a.ldr_d_const(1, "c_sqrt2")
    a.fcmp_d(0, 1)
    a.b_cond(COND_LE, "log_reduced")
    a.ldr_d_const(1, "c_half")
    a.fmul_d(0, 0, 1)
    a.add_imm(1, 1, 1)
    a.label("log_reduced")
    # t = (m - 1) / (m + 1), s = t * t
    a.ldr_d_const(1, "c_one")
    a.fsub_d(2, 0, 1)
    a.fadd_d(3, 0, 1)
    a.fdiv_d(2, 2, 3)       # d2 = t
    a.fmul_d(3, 2, 2)       # d3 = s = t^2
    # Horner polynomial: 1 + s*(1/3 + s*(1/5 + ... + s*(1/17)))
    a.ldr_d_const(4, "c_inv17")
    for denom in (15, 13, 11, 9, 7, 5, 3):
        a.ldr_d_const(5, f"c_inv{denom}")
        a.fmadd_d(4, 4, 3, 5)
    a.fmadd_d(4, 4, 3, 1)   # d4 = 1 + s * (...)
    a.fadd_d(2, 2, 2)       # d2 = 2*t
    a.fmul_d(4, 2, 4)       # d4 = ln(m)
    # Result = exp * ln2_hi + (ln(m) + exp * ln2_lo)
    a.scvtf_d_x(5, 1)       # d5 = (double)exp
    a.ldr_d_const(6, "c_ln2_lo")
    a.fmadd_d(4, 5, 6, 4)
    a.ldr_d_const(6, "c_ln2_hi")
    a.fmadd_d(0, 5, 6, 4)
    a.ret()

    # ------------------------------------------------------------------
    # fn_read_all(x0=fd, x1=buf, x2=nbytes) -> x0=0 ok, -1 err
    # ------------------------------------------------------------------
    a.align_code(16)
    a.label("fn_read_all")
    a.mov_reg(9, 0)   # fd
    a.mov_reg(10, 1)  # ptr
    a.mov_reg(11, 2)  # rem
    a.label("read_loop")
    a.cbz(11, "read_ok")
    a.mov_reg(0, 9)
    a.mov_reg(1, 10)
    a.mov_reg(2, 11)
    a.movz(16, SYS_READ)
    a.svc(0x80)
    a.b_cond(COND_CC, "read_got")
    a.cmp_imm(0, EINTR)
    a.b_cond(COND_EQ, "read_loop")
    a.movn(0, 0)
    a.ret()
    a.label("read_got")
    a.cbz(0, "read_eof")
    a.add_reg(10, 10, 0)
    a.sub_reg(11, 11, 0)
    a.b("read_loop")
    a.label("read_eof")
    a.movn(0, 0)
    a.ret()
    a.label("read_ok")
    a.movz(0, 0)
    a.ret()

    # ------------------------------------------------------------------
    # fn_write_all(x0=fd, x1=buf, x2=nbytes) -> x0=0 ok, -1 err
    # ------------------------------------------------------------------
    a.align_code(16)
    a.label("fn_write_all")
    a.mov_reg(9, 0)
    a.mov_reg(10, 1)
    a.mov_reg(11, 2)
    a.label("write_loop")
    a.cbz(11, "write_ok")
    a.mov_reg(0, 9)
    a.mov_reg(1, 10)
    a.mov_reg(2, 11)
    a.movz(16, SYS_WRITE)
    a.svc(0x80)
    a.b_cond(COND_CC, "write_got")
    a.cmp_imm(0, EINTR)
    a.b_cond(COND_EQ, "write_loop")
    a.movn(0, 0)
    a.ret()
    a.label("write_got")
    a.cbz(0, "write_zero")
    a.add_reg(10, 10, 0)
    a.sub_reg(11, 11, 0)
    a.b("write_loop")
    a.label("write_zero")
    a.movn(0, 0)
    a.ret()
    a.label("write_ok")
    a.movz(0, 0)
    a.ret()

    # ------------------------------------------------------------------
    # fn_check_finite_buf(x0=ptr, x1=count) -> x0=1 all finite, 0 non-finite
    # Checks IEEE-754 exponent bits [62:52] != 0x7FF on every double
    # ------------------------------------------------------------------
    a.align_code(16)
    a.label("fn_check_finite_buf")
    a.ldr_x_const(2, "exp_mask")
    a.label("fin_loop")
    a.cbz(1, "fin_ok")
    a.ldr_x(3, 0, 0)
    a.add_imm(0, 0, 8)
    a.and_reg(3, 3, 2)
    a.cmp_reg(3, 2)
    a.b_cond(COND_EQ, "fin_bad")
    a.sub_imm(1, 1, 1)
    a.b("fin_loop")
    a.label("fin_bad")
    a.movz(0, 0)
    a.ret()
    a.label("fin_ok")
    a.movz(0, 1)
    a.ret()

    # ------------------------------------------------------------------
    # fn_zero_mem(x0=ptr, x1=nbytes_mult8) -> zeroes nbytes (multiple of 8)
    # ------------------------------------------------------------------
    a.align_code(16)
    a.label("fn_zero_mem")
    a.movi_zero_16b(0)
    a.label("zm_32")
    a.cmp_imm(1, 32)
    a.b_cond(COND_CC, "zm_8")
    a.stp_q(0, 0, 0, 32, mode="post")
    a.sub_imm(1, 1, 32)
    a.b("zm_32")
    a.label("zm_8")
    a.cbz(1, "zm_done")
    a.str_x(XZR, 0, 0)
    a.add_imm(0, 0, 8)
    a.sub_imm(1, 1, 8)
    a.b("zm_8")
    a.label("zm_done")
    a.ret()

    # ------------------------------------------------------------------
    # fn_copy_f64(x0=dst, x1=src, x2=count_mult8) -> copies count doubles
    # ------------------------------------------------------------------
    a.align_code(16)
    a.label("fn_copy_f64")
    a.label("cp_loop")
    a.cbz(2, "cp_done")
    a.ldp_q(0, 1, 1, 32, mode="post")
    a.ldp_q(2, 3, 1, 32, mode="post")
    a.stp_q(0, 1, 0, 32, mode="post")
    a.stp_q(2, 3, 0, 32, mode="post")
    a.sub_imm(2, 2, 8)
    a.b("cp_loop")
    a.label("cp_done")
    a.ret()


def _emit_flush_r_8_body(
    a: Arm64Asm,
    r_src: int,
    bufg_reg: int,
    bufd_reg: int,
    npad_reg: int,
    pfx: str,
) -> None:
    """Emit 128-byte cache-line Rank-8 fused NEON residual update.

    Clobbers ONLY x0..x10 and v0..v7, v16..v27.
    Strictly preserves x11..x30 and v8..v15 (d8..d15).
    """
    if r_src != 0:
        a.mov_reg(0, r_src)
    # Load all 8 diffs with just 2 ldp_q into v24..v27 (indexed element fmls.2d)
    a.ldp_q(24, 25, bufd_reg, 0)
    a.ldp_q(26, 27, bufd_reg, 32)
    # Load all 8 row pointers with 4 ldp_x into x4..x10 + x1 (reuse x1 last!)
    a.ldp_x(4, 5, bufg_reg, 0)
    a.ldp_x(6, 7, bufg_reg, 16)
    a.ldp_x(8, 9, bufg_reg, 32)
    a.ldp_x(10, 1, bufg_reg, 48)

    # Note: npad_reg may be x3 (standalone) or x17 (inlined); use x2 as counter
    a.lsr_imm(2, npad_reg, 4)          # x2 = n_pad / 16
    a.cbz(2, f"{pfx}_tail8")
    a.label(f"{pfx}_loop16")
    a.ldp_q(0, 1, 0, 0)
    a.ldp_q(2, 3, 0, 32)
    a.ldp_q(16, 17, 0, 64)
    a.ldp_q(18, 19, 0, 96)

    for reg_g, reg_v, lane in [
        (4, 24, 0), (5, 24, 1), (6, 25, 0), (7, 25, 1),
        (8, 26, 0), (9, 26, 1), (10, 27, 0), (1, 27, 1),
    ]:
        a.ldp_q(4, 5, reg_g, 0)
        a.fmls_2d_elem(0, 4, reg_v, lane)
        a.fmls_2d_elem(1, 5, reg_v, lane)
        a.ldp_q(6, 7, reg_g, 32)
        a.fmls_2d_elem(2, 6, reg_v, lane)
        a.fmls_2d_elem(3, 7, reg_v, lane)
        a.ldp_q(20, 21, reg_g, 64)
        a.fmls_2d_elem(16, 20, reg_v, lane)
        a.fmls_2d_elem(17, 21, reg_v, lane)
        a.ldp_q(22, 23, reg_g, 96)
        a.add_imm(reg_g, reg_g, 128)
        a.fmls_2d_elem(18, 22, reg_v, lane)
        a.fmls_2d_elem(19, 23, reg_v, lane)

    a.stp_q(0, 1, 0, 0)
    a.stp_q(2, 3, 0, 32)
    a.stp_q(16, 17, 0, 64)
    a.stp_q(18, 19, 0, 96)
    a.add_imm(0, 0, 128)
    a.subs_imm(2, 2, 1)
    a.b_cond(COND_NE, f"{pfx}_loop16")

    a.label(f"{pfx}_tail8")
    a.movz(2, 8)
    a.and_reg(2, npad_reg, 2)
    a.cbz(2, f"{pfx}_done")
    a.ldp_q(0, 1, 0, 0); a.ldp_q(2, 3, 0, 32)
    for reg_g, reg_v, lane in [
        (4, 24, 0), (5, 24, 1), (6, 25, 0), (7, 25, 1),
        (8, 26, 0), (9, 26, 1), (10, 27, 0), (1, 27, 1),
    ]:
        a.ldp_q(4, 5, reg_g, 0)
        a.fmls_2d_elem(0, 4, reg_v, lane)
        a.fmls_2d_elem(1, 5, reg_v, lane)
        a.ldp_q(6, 7, reg_g, 32)
        a.fmls_2d_elem(2, 6, reg_v, lane)
        a.fmls_2d_elem(3, 7, reg_v, lane)
    a.stp_q(0, 1, 0, 0); a.stp_q(2, 3, 0, 32)
    a.label(f"{pfx}_done")


def emit_neon_kernels(a: Arm64Asm) -> None:
    # ------------------------------------------------------------------
    # fn_syrk_4x4(x0=Xs_col, x1=G, x2=P_pad, x3=W_pad, d0=inv_W)
    # Computes symmetric G[P_pad x P_pad] = inv_W * Xs_col * Xs_col^T
    # Uses 4x4 register-blocked NEON microkernel (v16..v31 = 16 FP64 accs)
    # with true 256-bit pair loads (ldp q, q, [ptr], #32) across k.
    # P_pad is multiple of 8 (hence 4); W_pad is multiple of 4 (hence 2).
    # ------------------------------------------------------------------
    a.align_code(16)
    a.label("fn_syrk_4x4")
    a.stp_x(FP, LR, SP, -96, mode="pre")
    a.stp_x(19, 20, SP, 16)
    a.stp_x(21, 22, SP, 32)
    a.stp_x(23, 24, SP, 48)
    a.stp_x(25, 26, SP, 64)
    a.stp_x(27, 28, SP, 80)

    a.mov_reg(19, 0)         # x19 = Xs_col
    a.mov_reg(20, 1)         # x20 = G
    a.mov_reg(21, 2)         # x21 = P_pad
    a.mov_reg(22, 3)         # x22 = W_pad
    a.lsl_imm(23, 22, 3)     # x23 = W_pad * 8 (row stride in Xs_col)
    a.lsl_imm(24, 21, 3)     # x24 = P_pad * 8 (row stride in G)
    a.fmov_x_d(28, 0)        # x28 = raw bits of inv_W (frees v0..v15 in k loop!)

    a.movz(25, 0)            # x25 = i (0, 4, ..., P_pad - 4)
    a.label("syrk_i_loop")
    a.cmp_reg(25, 21)
    a.b_cond(COND_CS, "syrk_done")

    # x26 = j = i
    a.mov_reg(26, 25)
    a.label("syrk_j_loop")
    a.cmp_reg(26, 21)
    a.b_cond(COND_CS, "syrk_i_next")

    # Row pointers for A (i..i+3) in x0..x3
    a.mul(0, 25, 23)
    a.add_reg(0, 19, 0)
    a.add_reg(1, 0, 23)
    a.add_reg(2, 1, 23)
    a.add_reg(3, 2, 23)

    # Row pointers for B (j..j+3) in x4..x7
    a.mul(4, 26, 23)
    a.add_reg(4, 19, 4)
    a.add_reg(5, 4, 23)
    a.add_reg(6, 5, 23)
    a.add_reg(7, 6, 23)

    # Zero 16 accumulators v16..v31 with movi.2d
    for r in range(16, 32):
        a.movi_zero_2d(r)

    # k loop: W_pad / 4 iterations using 8 post-increment ldp_q (loads 32 doubles -> 32 fmla.2d)
    a.lsr_imm(9, 22, 2)
    a.label("syrk_k_loop")
    a.ldp_q(0, 8, 0, 32, mode="post")
    a.ldp_q(1, 9, 1, 32, mode="post")
    a.ldp_q(2, 10, 2, 32, mode="post")
    a.ldp_q(3, 11, 3, 32, mode="post")
    a.ldp_q(4, 12, 4, 32, mode="post")
    a.ldp_q(5, 13, 5, 32, mode="post")
    a.ldp_q(6, 14, 6, 32, mode="post")
    a.ldp_q(7, 15, 7, 32, mode="post")
    for row_a in range(4):
        for col_b in range(4):
            a.fmla_2d(16 + row_a * 4 + col_b, row_a, 4 + col_b)
    for row_a in range(4):
        for col_b in range(4):
            a.fmla_2d(16 + row_a * 4 + col_b, 8 + row_a, 12 + col_b)
    a.subs_imm(9, 9, 1)
    a.b_cond(COND_NE, "syrk_k_loop")

    # Restore v15.2d = {inv_W, inv_W} and collapse 16 .2d accumulators -> 8 .2d vectors
    a.fmov_d_x(15, 28)
    a.dup_2d_lane0(15, 15)
    a.faddp_2d(16, 16, 17); a.fmul_2d(16, 16, 15)
    a.faddp_2d(17, 18, 19); a.fmul_2d(17, 17, 15)
    a.faddp_2d(18, 20, 21); a.fmul_2d(18, 18, 15)
    a.faddp_2d(19, 22, 23); a.fmul_2d(19, 19, 15)
    a.faddp_2d(20, 24, 25); a.fmul_2d(20, 20, 15)
    a.faddp_2d(21, 26, 27); a.fmul_2d(21, 21, 15)
    a.faddp_2d(22, 28, 29); a.fmul_2d(22, 22, 15)
    a.faddp_2d(23, 30, 31); a.fmul_2d(23, 23, 15)

    # Store upper tile G[i..i+3, j..j+3]
    a.mul(10, 25, 24)
    a.add_reg(10, 20, 10)
    a.add_reg(10, 10, 26, shift_amt=3)
    a.stp_q(16, 17, 10, 0)
    a.add_reg(10, 10, 24)
    a.stp_q(18, 19, 10, 0)
    a.add_reg(10, 10, 24)
    a.stp_q(20, 21, 10, 0)
    a.add_reg(10, 10, 24)
    a.stp_q(22, 23, 10, 0)

    # If j > i, transpose 4x4 tile and store symmetric lower tile G[j..j+3, i..i+3]
    a.cmp_reg(26, 25)
    a.b_cond(COND_EQ, "syrk_j_next")

    a.trn1_2d(0, 16, 18)
    a.trn2_2d(1, 16, 18)
    a.trn1_2d(2, 20, 22)
    a.trn2_2d(3, 20, 22)
    a.trn1_2d(4, 17, 19)
    a.trn2_2d(5, 17, 19)
    a.trn1_2d(6, 21, 23)
    a.trn2_2d(7, 21, 23)

    a.mul(10, 26, 24)
    a.add_reg(10, 20, 10)
    a.add_reg(10, 10, 25, shift_amt=3)
    a.stp_q(0, 2, 10, 0)
    a.add_reg(10, 10, 24)
    a.stp_q(1, 3, 10, 0)
    a.add_reg(10, 10, 24)
    a.stp_q(4, 6, 10, 0)
    a.add_reg(10, 10, 24)
    a.stp_q(5, 7, 10, 0)

    a.label("syrk_j_next")
    a.add_imm(26, 26, 4)
    a.b("syrk_j_loop")

    a.label("syrk_i_next")
    a.add_imm(25, 25, 4)
    a.b("syrk_i_loop")

    a.label("syrk_done")
    a.ldp_x(27, 28, SP, 80)
    a.ldp_x(25, 26, SP, 64)
    a.ldp_x(23, 24, SP, 48)
    a.ldp_x(21, 22, SP, 32)
    a.ldp_x(19, 20, SP, 16)
    a.ldp_x(FP, LR, SP, 96, mode="post")
    a.ret()

    # ------------------------------------------------------------------
    # fn_gemm_4x4(x0=Yc_col[24 x W_pad], x1=Xs_col[P_pad x W_pad],
    #             x2=C[24 x P_pad], x3=P_pad, x4=W_pad, d0=inv_W)
    # Computes C[h, j] = inv_W * dot(Yc_col[h], Xs_col[j]) using 4x4 NEON
    # ------------------------------------------------------------------
    a.align_code(16)
    a.label("fn_gemm_4x4")
    a.stp_x(FP, LR, SP, -96, mode="pre")
    a.stp_x(19, 20, SP, 16)
    a.stp_x(21, 22, SP, 32)
    a.stp_x(23, 24, SP, 48)
    a.stp_x(25, 26, SP, 64)
    a.stp_x(27, 28, SP, 80)

    a.mov_reg(19, 0)         # Yc_col
    a.mov_reg(20, 1)         # Xs_col
    a.mov_reg(21, 2)         # C
    a.mov_reg(22, 3)         # P_pad
    a.mov_reg(23, 4)         # W_pad
    a.lsl_imm(24, 23, 3)     # W_pad * 8
    a.lsl_imm(27, 22, 3)     # P_pad * 8
    a.fmov_x_d(28, 0)        # raw bits of inv_W

    a.movz(25, 0)            # h = 0, 4, ..., 20
    a.label("gemm_h_loop")
    a.cmp_imm(25, 24)
    a.b_cond(COND_CS, "gemm_done")

    a.movz(26, 0)            # j = 0, 4, ..., P_pad - 4
    a.label("gemm_j_loop")
    a.cmp_reg(26, 22)
    a.b_cond(COND_CS, "gemm_h_next")

    a.mul(0, 25, 24)
    a.add_reg(0, 19, 0)
    a.add_reg(1, 0, 24)
    a.add_reg(2, 1, 24)
    a.add_reg(3, 2, 24)

    a.mul(4, 26, 24)
    a.add_reg(4, 20, 4)
    a.add_reg(5, 4, 24)
    a.add_reg(6, 5, 24)
    a.add_reg(7, 6, 24)

    for r in range(16, 32):
        a.movi_zero_2d(r)

    a.lsr_imm(9, 23, 2)
    a.label("gemm_k_loop")
    a.ldp_q(0, 8, 0, 32, mode="post")
    a.ldp_q(1, 9, 1, 32, mode="post")
    a.ldp_q(2, 10, 2, 32, mode="post")
    a.ldp_q(3, 11, 3, 32, mode="post")
    a.ldp_q(4, 12, 4, 32, mode="post")
    a.ldp_q(5, 13, 5, 32, mode="post")
    a.ldp_q(6, 14, 6, 32, mode="post")
    a.ldp_q(7, 15, 7, 32, mode="post")
    for row_a in range(4):
        for col_b in range(4):
            a.fmla_2d(16 + row_a * 4 + col_b, row_a, 4 + col_b)
    for row_a in range(4):
        for col_b in range(4):
            a.fmla_2d(16 + row_a * 4 + col_b, 8 + row_a, 12 + col_b)
    a.subs_imm(9, 9, 1)
    a.b_cond(COND_NE, "gemm_k_loop")

    a.fmov_d_x(15, 28)
    a.dup_2d_lane0(15, 15)
    a.faddp_2d(16, 16, 17); a.fmul_2d(16, 16, 15)
    a.faddp_2d(17, 18, 19); a.fmul_2d(17, 17, 15)
    a.faddp_2d(18, 20, 21); a.fmul_2d(18, 18, 15)
    a.faddp_2d(19, 22, 23); a.fmul_2d(19, 19, 15)
    a.faddp_2d(20, 24, 25); a.fmul_2d(20, 20, 15)
    a.faddp_2d(21, 26, 27); a.fmul_2d(21, 21, 15)
    a.faddp_2d(22, 28, 29); a.fmul_2d(22, 22, 15)
    a.faddp_2d(23, 30, 31); a.fmul_2d(23, 23, 15)

    a.mul(10, 25, 27)
    a.add_reg(10, 21, 10)
    a.add_reg(10, 10, 26, shift_amt=3)
    a.stp_q(16, 17, 10, 0)
    a.add_reg(10, 10, 27)
    a.stp_q(18, 19, 10, 0)
    a.add_reg(10, 10, 27)
    a.stp_q(20, 21, 10, 0)
    a.add_reg(10, 10, 27)
    a.stp_q(22, 23, 10, 0)

    a.add_imm(26, 26, 4)
    a.b("gemm_j_loop")

    a.label("gemm_h_next")
    a.add_imm(25, 25, 4)
    a.b("gemm_h_loop")

    a.label("gemm_done")
    a.ldp_x(27, 28, SP, 80)
    a.ldp_x(25, 26, SP, 64)
    a.ldp_x(23, 24, SP, 48)
    a.ldp_x(21, 22, SP, 32)
    a.ldp_x(19, 20, SP, 16)
    a.ldp_x(FP, LR, SP, 96, mode="post")
    a.ret()

    # ------------------------------------------------------------------
    # fn_flush_r_8(x0=r, x1=buf_g[8], x2=buf_d[8], x3=n_pad)
    # 128-byte cache-line Rank-8 fused NEON residual update.
    # Strictly preserves x11..x30 and v8..v15!
    # ------------------------------------------------------------------
    a.align_code(16)
    a.label("fn_flush_r_8")
    _emit_flush_r_8_body(a, 0, 1, 2, 3, "fl8")
    a.ret()

    # ------------------------------------------------------------------
    # fn_flush_r_k(x0=r, x1=buf_g_ptr, x2=buf_d_ptr, x3=nb, x4=n_pad)
    # 100% LEAF (ZERO stack spills, ZERO nested bl) for ALL nb in {1..7}!
    # Preserves x11..x30 and v8..v15!
    # ------------------------------------------------------------------
    a.align_code(16)
    a.label("fn_flush_r_k")
    a.cbz(3, "flk_leaf_ret")
    a.cmp_imm(3, 4)
    a.b_cond(COND_CC, "flk_small")

    # nb >= 4: 100% leaf 128B Rank-4 pass preserving x0=orig_r, x1=buf_g, x2=buf_d, x3=nb, x4=n_pad
    a.ldp_q(24, 25, 2, 0)       # v24=(d0,d1), v25=(d2,d3)
    a.ldp_x(5, 6, 1, 0)         # x5=g0, x6=g1
    a.ldp_x(7, 8, 1, 16)        # x7=g2, x8=g3
    a.mov_reg(9, 0)             # x9 = running r_ptr
    a.lsr_imm(10, 4, 4)         # x10 = n_pad / 16
    a.cbz(10, "flk4_tail8")
    a.label("flk4_loop16")
    a.ldp_q(0, 1, 9, 0)
    a.ldp_q(2, 3, 9, 32)
    a.ldp_q(16, 17, 9, 64)
    a.ldp_q(18, 19, 9, 96)
    for reg_g, reg_v, lane in [(5, 24, 0), (6, 24, 1), (7, 25, 0), (8, 25, 1)]:
        a.ldp_q(4, 5, reg_g, 0)
        a.fmls_2d_elem(0, 4, reg_v, lane)
        a.fmls_2d_elem(1, 5, reg_v, lane)
        a.ldp_q(6, 7, reg_g, 32)
        a.fmls_2d_elem(2, 6, reg_v, lane)
        a.fmls_2d_elem(3, 7, reg_v, lane)
        a.ldp_q(20, 21, reg_g, 64)
        a.fmls_2d_elem(16, 20, reg_v, lane)
        a.fmls_2d_elem(17, 21, reg_v, lane)
        a.ldp_q(22, 23, reg_g, 96)
        a.add_imm(reg_g, reg_g, 128)
        a.fmls_2d_elem(18, 22, reg_v, lane)
        a.fmls_2d_elem(19, 23, reg_v, lane)
    a.stp_q(0, 1, 9, 0)
    a.stp_q(2, 3, 9, 32)
    a.stp_q(16, 17, 9, 64)
    a.stp_q(18, 19, 9, 96)
    a.add_imm(9, 9, 128)
    a.subs_imm(10, 10, 1)
    a.b_cond(COND_NE, "flk4_loop16")

    a.label("flk4_tail8")
    a.movz(10, 8)
    a.and_reg(10, 4, 10)
    a.cbz(10, "flk4_after")
    a.ldp_q(0, 1, 9, 0); a.ldp_q(2, 3, 9, 32)
    for reg_g, reg_v, lane in [(5, 24, 0), (6, 24, 1), (7, 25, 0), (8, 25, 1)]:
        a.ldp_q(4, 5, reg_g, 0)
        a.fmls_2d_elem(0, 4, reg_v, lane)
        a.fmls_2d_elem(1, 5, reg_v, lane)
        a.ldp_q(6, 7, reg_g, 32)
        a.fmls_2d_elem(2, 6, reg_v, lane)
        a.fmls_2d_elem(3, 7, reg_v, lane)
    a.stp_q(0, 1, 9, 0); a.stp_q(2, 3, 9, 32)

    a.label("flk4_after")
    a.subs_imm(3, 3, 4)
    a.b_cond(COND_EQ, "flk_leaf_ret")
    a.add_imm(1, 1, 32)
    a.add_imm(2, 2, 32)

    a.label("flk_small")
    a.cmp_imm(3, 1)
    a.b_cond(COND_EQ, "flk_1")
    a.cmp_imm(3, 2)
    a.b_cond(COND_EQ, "flk_2")

    # nb == 3 (leaf, 128B loop + 64B tail, preserves v8..v15)
    a.ldp_x(5, 6, 1, 0)
    a.ldr_x(7, 1, 16)
    a.ldr_q(24, 2, 0)           # v24 = (d0, d1)
    a.ldr_d(25, 2, 16)          # v25[0] = d2
    a.lsr_imm(9, 4, 4)
    a.cbz(9, "flk3_tail8")
    a.label("flk3_loop16")
    a.ldp_q(0, 1, 0, 0); a.ldp_q(2, 3, 0, 32); a.ldp_q(16, 17, 0, 64); a.ldp_q(18, 19, 0, 96)
    for reg_g, reg_v, lane in [(5, 24, 0), (6, 24, 1), (7, 25, 0)]:
        a.ldp_q(4, 5, reg_g, 0); a.fmls_2d_elem(0, 4, reg_v, lane); a.fmls_2d_elem(1, 5, reg_v, lane)
        a.ldp_q(6, 7, reg_g, 32); a.fmls_2d_elem(2, 6, reg_v, lane); a.fmls_2d_elem(3, 7, reg_v, lane)
        a.ldp_q(20, 21, reg_g, 64); a.fmls_2d_elem(16, 20, reg_v, lane); a.fmls_2d_elem(17, 21, reg_v, lane)
        a.ldp_q(22, 23, reg_g, 96); a.add_imm(reg_g, reg_g, 128); a.fmls_2d_elem(18, 22, reg_v, lane); a.fmls_2d_elem(19, 23, reg_v, lane)
    a.stp_q(0, 1, 0, 0); a.stp_q(2, 3, 0, 32); a.stp_q(16, 17, 0, 64); a.stp_q(18, 19, 0, 96)
    a.add_imm(0, 0, 128)
    a.subs_imm(9, 9, 1)
    a.b_cond(COND_NE, "flk3_loop16")
    a.label("flk3_tail8")
    a.movz(9, 8)
    a.and_reg(9, 4, 9)
    a.cbz(9, "flk_leaf_ret")
    a.ldp_q(0, 1, 0, 0); a.ldp_q(2, 3, 0, 32)
    for reg_g, reg_v, lane in [(5, 24, 0), (6, 24, 1), (7, 25, 0)]:
        a.ldp_q(4, 5, reg_g, 0); a.fmls_2d_elem(0, 4, reg_v, lane); a.fmls_2d_elem(1, 5, reg_v, lane)
        a.ldp_q(6, 7, reg_g, 32); a.fmls_2d_elem(2, 6, reg_v, lane); a.fmls_2d_elem(3, 7, reg_v, lane)
    a.stp_q(0, 1, 0, 0); a.stp_q(2, 3, 0, 32)
    a.ret()

    # nb == 2 (leaf, 128B loop + 64B tail, preserves v8..v15)
    a.label("flk_2")
    a.ldp_x(5, 6, 1, 0)
    a.ldr_q(24, 2, 0)           # v24 = (d0, d1)
    a.lsr_imm(9, 4, 4)
    a.cbz(9, "flk2_tail8")
    a.label("flk2_loop16")
    a.ldp_q(0, 1, 0, 0); a.ldp_q(2, 3, 0, 32); a.ldp_q(16, 17, 0, 64); a.ldp_q(18, 19, 0, 96)
    for reg_g, reg_v, lane in [(5, 24, 0), (6, 24, 1)]:
        a.ldp_q(4, 5, reg_g, 0); a.fmls_2d_elem(0, 4, reg_v, lane); a.fmls_2d_elem(1, 5, reg_v, lane)
        a.ldp_q(6, 7, reg_g, 32); a.fmls_2d_elem(2, 6, reg_v, lane); a.fmls_2d_elem(3, 7, reg_v, lane)
        a.ldp_q(20, 21, reg_g, 64); a.fmls_2d_elem(16, 20, reg_v, lane); a.fmls_2d_elem(17, 21, reg_v, lane)
        a.ldp_q(22, 23, reg_g, 96); a.add_imm(reg_g, reg_g, 128); a.fmls_2d_elem(18, 22, reg_v, lane); a.fmls_2d_elem(19, 23, reg_v, lane)
    a.stp_q(0, 1, 0, 0); a.stp_q(2, 3, 0, 32); a.stp_q(16, 17, 0, 64); a.stp_q(18, 19, 0, 96)
    a.add_imm(0, 0, 128)
    a.subs_imm(9, 9, 1)
    a.b_cond(COND_NE, "flk2_loop16")
    a.label("flk2_tail8")
    a.movz(9, 8)
    a.and_reg(9, 4, 9)
    a.cbz(9, "flk_leaf_ret")
    a.ldp_q(0, 1, 0, 0); a.ldp_q(2, 3, 0, 32)
    for reg_g, reg_v, lane in [(5, 24, 0), (6, 24, 1)]:
        a.ldp_q(4, 5, reg_g, 0); a.fmls_2d_elem(0, 4, reg_v, lane); a.fmls_2d_elem(1, 5, reg_v, lane)
        a.ldp_q(6, 7, reg_g, 32); a.fmls_2d_elem(2, 6, reg_v, lane); a.fmls_2d_elem(3, 7, reg_v, lane)
    a.stp_q(0, 1, 0, 0); a.stp_q(2, 3, 0, 32)
    a.ret()

    # nb == 1 (leaf, 128B loop + 64B tail, preserves v8..v15)
    a.label("flk_1")
    a.ldr_x(5, 1, 0)
    a.ldr_d(24, 2, 0)           # v24[0] = d0
    a.lsr_imm(9, 4, 4)
    a.cbz(9, "flk1_tail8")
    a.label("flk1_loop16")
    a.ldp_q(0, 1, 0, 0); a.ldp_q(2, 3, 0, 32); a.ldp_q(16, 17, 0, 64); a.ldp_q(18, 19, 0, 96)
    a.ldp_q(4, 5, 5, 0); a.fmls_2d_elem(0, 4, 24, 0); a.fmls_2d_elem(1, 5, 24, 0)
    a.ldp_q(6, 7, 5, 32); a.fmls_2d_elem(2, 6, 24, 0); a.fmls_2d_elem(3, 7, 24, 0)
    a.ldp_q(20, 21, 5, 64); a.fmls_2d_elem(16, 20, 24, 0); a.fmls_2d_elem(17, 21, 24, 0)
    a.ldp_q(22, 23, 5, 96); a.add_imm(5, 5, 128); a.fmls_2d_elem(18, 22, 24, 0); a.fmls_2d_elem(19, 23, 24, 0)
    a.stp_q(0, 1, 0, 0); a.stp_q(2, 3, 0, 32); a.stp_q(16, 17, 0, 64); a.stp_q(18, 19, 0, 96)
    a.add_imm(0, 0, 128)
    a.subs_imm(9, 9, 1)
    a.b_cond(COND_NE, "flk1_loop16")
    a.label("flk1_tail8")
    a.movz(9, 8)
    a.and_reg(9, 4, 9)
    a.cbz(9, "flk_leaf_ret")
    a.ldp_q(0, 1, 0, 0); a.ldp_q(2, 3, 0, 32)
    a.ldp_q(4, 5, 5, 0); a.fmls_2d_elem(0, 4, 24, 0); a.fmls_2d_elem(1, 5, 24, 0)
    a.ldp_q(6, 7, 5, 32); a.fmls_2d_elem(2, 6, 24, 0); a.fmls_2d_elem(3, 7, 24, 0)
    a.stp_q(0, 1, 0, 0); a.stp_q(2, 3, 0, 32)
    a.label("flk_leaf_ret")
    a.ret()

    # ------------------------------------------------------------------
    # fn_dot_p_pad(x0=a, x1=b, x2=P_pad) -> d0 = sum a[i]*b[i] (P_pad mult 8)
    # ------------------------------------------------------------------
    a.align_code(16)
    a.label("fn_dot_p_pad")
    a.movi_zero_16b(0)
    a.movi_zero_16b(1)
    a.movi_zero_16b(2)
    a.movi_zero_16b(3)
    a.lsr_imm(2, 2, 3)
    a.label("dotp_loop")
    a.ldp_q(4, 5, 0, 32, mode="post")
    a.ldp_q(6, 7, 0, 32, mode="post")
    a.ldp_q(8, 9, 1, 32, mode="post")
    a.ldp_q(10, 11, 1, 32, mode="post")
    a.fmla_2d(0, 4, 8)
    a.fmla_2d(1, 5, 9)
    a.fmla_2d(2, 6, 10)
    a.fmla_2d(3, 7, 11)
    a.subs_imm(2, 2, 1)
    a.b_cond(COND_NE, "dotp_loop")
    a.fadd_2d(0, 0, 1)
    a.fadd_2d(2, 2, 3)
    a.fadd_2d(0, 0, 2)
    a.faddp_d(0, 0)
    a.ret()

    # ------------------------------------------------------------------
    # fn_dm_hln(x0=d_buf, x1=n, x2=nw_lags) -> d0=DM, d1=HLN
    # ------------------------------------------------------------------
    a.align_code(16)
    a.label("fn_dm_hln")
    a.ucvtf_d_x(7, 1)           # d7 = (double)n
    a.ldr_d_const(6, "c_one")
    a.fdiv_d(6, 6, 7)           # d6 = inv_n
    # mean
    a.fmov_d_x(2, XZR)
    a.mov_reg(3, 0)
    a.mov_reg(4, 1)
    a.label("dm_m_loop")
    a.ldr_d_post(5, 3, 8)
    a.fadd_d(2, 2, 5)
    a.subs_imm(4, 4, 1)
    a.b_cond(COND_NE, "dm_m_loop")
    a.fmul_d(2, 2, 6)           # d2 = mean
    # g0
    a.fmov_d_x(3, XZR)          # d3 = g0
    a.mov_reg(3, 0)
    a.mov_reg(4, 1)
    a.label("dm_g0_loop")
    a.ldr_d_post(5, 3, 8)
    a.fsub_d(5, 5, 2)
    a.fmadd_d(3, 5, 5, 3)
    a.subs_imm(4, 4, 1)
    a.b_cond(COND_NE, "dm_g0_loop")
    a.fmul_d(3, 3, 6)           # d3 = var_nw = g0
    # k = 1 .. nw_lags
    a.movz(5, 1)                # x5 = k
    a.add_imm(6, 2, 1)          # x6 = nw_lags + 1
    a.ucvtf_d_x(8, 6)           # d8 = (double)(nw_lags + 1)
    a.label("dm_k_loop")
    a.cmp_reg(5, 2)
    a.b_cond(COND_HI, "dm_k_done")
    a.fmov_d_x(4, XZR)          # d4 = gk
    a.sub_reg(7, 1, 5)          # cnt = n - k
    a.add_reg(8, 0, 5, shift_amt=3)  # ptr_i = d + k
    a.mov_reg(9, 0)                  # ptr_imk = d
    a.label("dm_gk_loop")
    a.ldr_d_post(9, 8, 8)
    a.ldr_d_post(10, 9, 8)
    a.fsub_d(9, 9, 2)
    a.fsub_d(10, 10, 2)
    a.fmadd_d(4, 9, 10, 4)
    a.subs_imm(7, 7, 1)
    a.b_cond(COND_NE, "dm_gk_loop")
    a.fmul_d(4, 4, 6)           # gk *= inv_n
    a.ucvtf_d_x(9, 5)           # (double)k
    a.fdiv_d(9, 9, 8)           # k / (L + 1)
    a.ldr_d_const(10, "c_one")
    a.fsub_d(9, 10, 9)          # wt = 1 - k/(L+1)
    a.fadd_d(9, 9, 9)           # 2 * wt
    a.fmadd_d(3, 9, 4, 3)       # var_nw += 2 * wt * gk
    a.add_imm(5, 5, 1)
    a.b("dm_k_loop")
    a.label("dm_k_done")
    a.ldr_d_const(4, "c_1e30m")
    a.fcmp_d(3, 4)
    a.fcsel_d(3, 3, 4, COND_GT)
    a.fmul_d(3, 3, 6)           # var_nw * inv_n
    a.fsqrt_d(3, 3)             # se
    a.fdiv_d(0, 2, 3)           # d0 = DM = mean / se
    # HLN (1997) finite-sample adjustment for day-ahead horizon h = 1 (retaining Bartlett HAC nw_lags):
    # sqrt((n + 1 - 2*h + h*(h-1)/n) / n) = sqrt((n - 1) / n) for h = 1
    a.ldr_d_const(4, "c_one")
    a.fsub_d(9, 7, 4)           # num = n - 1
    a.ldr_d_const(4, "c_1e12m")
    a.fcmp_d(9, 4)
    a.fcsel_d(9, 9, 4, COND_GT)
    a.fmul_d(9, 9, 6)           # num * inv_n
    a.fsqrt_d(9, 9)
    a.fmul_d(1, 0, 9)           # d1 = HLN
    a.ret()


def emit_solver(a: Arm64Asm) -> None:
    """Emit fn_solve_epflear: complete rolling LEAR + Ridge + metrics + DM/HLN kernel.

    Arguments:
      x0 = hdr_ptr (96-byte EpflInHeader)
      x1 = X_all
      x2 = Y_all
      x3 = Y_naive
      x4 = out_data
      x5 = scratch
    Returns:
      x0 = total_cd_updates (uint64)
      x1 = converged_fits (uint64)
    """
    FRAME = 752

    S_HDR = 160
    S_XALL = 168
    S_YALL = 176
    S_YNAIVE = 184
    S_OUT = 192
    S_XSCOL = 200
    S_YCCOL = 208
    S_G = 216
    S_LCHOL = 224
    S_C = 232
    S_MUX = 240
    S_INVSD = 248
    S_XNEW = 256
    S_BETA = 264
    S_BBETA = 272
    S_R = 280
    S_YM = 288
    S_YVAR = 296
    S_DMBUF = 304
    S_ACTIDX = 312
    S_ACTIVE = 320
    S_FCWIN = 328
    S_FCENS = 336
    S_FCRIDGE = 344
    S_SELLAM = 352
    S_ACTDF = 360
    S_MAXWIDX = 368
    S_CDUPD = 376
    S_TI = 384
    S_WI = 392
    S_W = 400
    S_WPAD = 408
    S_H = 416
    S_DFCAP = 424
    S_LOGW = 432
    S_INVW = 440
    S_BUFG = 448
    S_BUFD = 512
    S_BSCORE = 576
    S_BLAM = 584
    S_BDF = 592
    S_NACT = 600
    S_KL = 608
    S_SWEEPS = 616
    S_LAM = 624
    S_P = 632
    S_PPAD = 640
    S_NWIN = 648
    S_TSTART = 656
    S_NTEST = 664
    S_GACT = 672
    S_RACT = 680
    S_BSNAP = 688
    S_CONVFITS = 696
    S_ALLCONV = 704
    S_LAMCONV = 712
    S_ACTCONV = 720
    S_NPAD = 728
    S_EFFTOL = 736

    a.align_code(16)
    a.label("fn_solve_epflear")
    a.sub_imm(SP, SP, FRAME)
    a.stp_x(FP, LR, SP, 0)
    a.mov_sp(FP, SP)
    a.stp_x(19, 20, FP, 16)
    a.stp_x(21, 22, FP, 32)
    a.stp_x(23, 24, FP, 48)
    a.stp_x(25, 26, FP, 64)
    a.stp_x(27, 28, FP, 80)
    a.stp_d(8, 9, FP, 96)
    a.stp_d(10, 11, FP, 112)
    a.stp_d(12, 13, FP, 128)
    a.stp_d(14, 15, FP, 144)

    a.str_x(0, FP, S_HDR)
    a.str_x(1, FP, S_XALL)
    a.str_x(2, FP, S_YALL)
    a.str_x(3, FP, S_YNAIVE)
    a.str_x(4, FP, S_OUT)
    a.str_x(XZR, FP, S_CDUPD)
    a.str_x(XZR, FP, S_CONVFITS)

    # Load core dims
    a.ldr_w(19, 0, 16)          # P
    a.add_imm(20, 19, 7)
    a.movz(9, 7)
    a.bic_reg(20, 20, 9)        # P_pad = (P + 7) & ~7
    a.ldr_w(21, 0, 20)          # n_win
    a.ldr_w(22, 0, 40)          # t_start
    a.ldr_w(23, 0, 44)          # n_test
    a.str_x(19, FP, S_P)
    a.str_x(20, FP, S_PPAD)
    a.str_x(21, FP, S_NWIN)
    a.str_x(22, FP, S_TSTART)
    a.str_x(23, FP, S_NTEST)

    # Find max_w and max_w_idx
    a.movz(9, 0)   # max_w
    a.movz(10, 0)  # max_w_idx
    a.movz(11, 0)  # w
    a.add_imm(12, 0, 24)  # &hdr->win[0]
    a.label("maxw_loop")
    a.cmp_reg(11, 21)
    a.b_cond(COND_CS, "maxw_done")
    a.ldr_w_reg(13, 12, 11)
    a.cmp_reg(13, 9)
    a.b_cond(COND_CC, "maxw_skip")
    a.mov_reg(9, 13)
    a.mov_reg(10, 11)
    a.label("maxw_skip")
    a.add_imm(11, 11, 1)
    a.b("maxw_loop")
    a.label("maxw_done")
    a.str_x(10, FP, S_MAXWIDX)

    # W_pad_max = (max_w + 3) & ~3
    a.add_imm(9, 9, 3)
    a.movz(10, 3)
    a.bic_reg(9, 9, 10)  # x9 = W_pad_max

    # Carve scratch pointers starting at x5
    # Xs_col: P_pad * W_pad_max * 8
    a.str_x(5, FP, S_XSCOL)
    a.mul(10, 20, 9)
    a.add_reg(5, 5, 10, shift_amt=3)
    # Yc_col: 24 * W_pad_max * 8
    a.str_x(5, FP, S_YCCOL)
    a.movz(11, 24)
    a.mul(10, 11, 9)
    a.add_reg(5, 5, 10, shift_amt=3)
    # G: P_pad * P_pad * 8
    a.str_x(5, FP, S_G)
    a.mul(10, 20, 20)
    a.add_reg(5, 5, 10, shift_amt=3)
    # Lchol: P_pad * P_pad * 8
    a.str_x(5, FP, S_LCHOL)
    a.add_reg(5, 5, 10, shift_amt=3)
    # G_act: P_pad * P_pad * 8
    a.str_x(5, FP, S_GACT)
    a.add_reg(5, 5, 10, shift_amt=3)
    # C: 24 * P_pad * 8
    a.str_x(5, FP, S_C)
    a.mul(10, 11, 20)
    a.add_reg(5, 5, 10, shift_amt=3)
    # 1D vectors of length P_pad doubles
    for slot in (S_MUX, S_INVSD, S_XNEW, S_BETA, S_BBETA, S_R, S_RACT, S_BSNAP):
        a.str_x(5, FP, slot)
        a.add_reg(5, 5, 20, shift_amt=3)
    # ym, y_var (32 doubles each)
    a.str_x(5, FP, S_YM)
    a.add_imm(5, 5, 256)
    a.str_x(5, FP, S_YVAR)
    a.add_imm(5, 5, 256)
    # dm_buf (n_test doubles)
    a.str_x(5, FP, S_DMBUF)
    a.add_reg(5, 5, 23, shift_amt=3)
    # act_idx (P_pad doubles worth of space -> plenty for uint32[P_pad])
    a.str_x(5, FP, S_ACTIDX)
    a.add_reg(5, 5, 20, shift_amt=3)
    a.str_x(5, FP, S_ACTIVE)

    # Carve output pointers starting at x4 (out_data)
    # metrics: (n_win + 3) * 4 doubles
    # dm_daily[4], hln_daily[4], dm_hourly[96], hln_hourly[96] = 200 doubles
    a.add_imm(10, 21, 3)
    a.lsl_imm(10, 10, 2)
    a.add_imm(10, 10, 200)
    a.add_reg(6, 4, 10, shift_amt=3)  # fc_win
    a.str_x(6, FP, S_FCWIN)

    a.movz(11, 24)
    a.mul(12, 23, 11)                 # n_obs = n_test * 24
    a.mul(13, 21, 12)                 # n_win * n_obs
    a.add_reg(6, 6, 13, shift_amt=3)  # fc_ens
    a.str_x(6, FP, S_FCENS)
    a.add_reg(6, 6, 12, shift_amt=3)  # fc_ridge
    a.str_x(6, FP, S_FCRIDGE)
    a.add_reg(6, 6, 12, shift_amt=3)  # sel_lam
    a.str_x(6, FP, S_SELLAM)
    a.add_reg(6, 6, 13, shift_amt=3)  # act_df
    a.str_x(6, FP, S_ACTDF)

    # ==================================================================
    # Main rolling test-day loop: ti = 0 .. n_test - 1
    # ==================================================================
    a.str_x(XZR, FP, S_TI)
    a.label("ti_loop")
    a.ldr_x(9, FP, S_TI)
    a.ldr_x(10, FP, S_NTEST)
    a.cmp_reg(9, 10)
    a.b_cond(COND_CS, "ti_done")

    # Window loop: wi = 0 .. n_win - 1
    a.str_x(XZR, FP, S_WI)
    a.label("wi_loop")
    a.ldr_x(9, FP, S_WI)
    a.ldr_x(10, FP, S_NWIN)
    a.cmp_reg(9, 10)
    a.b_cond(COND_CS, "wi_done")

    # Load W = hdr->win[wi], W_pad = (W + 3) & ~3, inv_W = 1/W, log_W = log(W)
    a.ldr_x(11, FP, S_HDR)
    a.add_imm(11, 11, 24)
    a.ldr_w_reg(19, 11, 9)      # x19 = W
    a.add_imm(20, 19, 3)
    a.movz(12, 3)
    a.bic_reg(20, 20, 12)       # x20 = W_pad
    a.str_x(19, FP, S_W)
    a.str_x(20, FP, S_WPAD)

    a.ucvtf_d_x(0, 19)
    a.ldr_d_const(1, "c_one")
    a.fdiv_d(8, 1, 0)           # d8 = inv_W
    a.str_d(8, FP, S_INVW)
    a.bl("fn_log_f64")          # d0 = log(W)
    a.str_d(0, FP, S_LOGW)

    # ------------------------------------------------------------------
    # Step 1: Standardize X into column-major Xs_col[P_pad x W_pad]
    # ------------------------------------------------------------------
    a.ldr_x(21, FP, S_TSTART)
    a.ldr_x(9, FP, S_TI)
    a.add_reg(21, 21, 9)        # x21 = day_idx = t_start + ti
    a.sub_reg(22, 21, 19)       # x22 = w_start = day_idx - W
    a.ldr_x(23, FP, S_P)        # x23 = P
    a.ldr_x(24, FP, S_PPAD)     # x24 = P_pad
    a.ldr_x(25, FP, S_XALL)     # x25 = X_all
    a.mul(26, 21, 23)
    a.add_reg(26, 25, 26, shift_amt=3)  # x26 = x_day
    a.mul(27, 22, 23)
    a.add_reg(27, 25, 27, shift_amt=3)  # x27 = &X_all[w_start * P]
    a.lsl_imm(28, 23, 3)                # x28 = P * 8 (row stride in X_all)

    a.ldr_d(8, FP, S_INVW)
    a.movz(9, 0)                # j = 0 .. P-1
    a.label("stdx_j_loop")
    a.cmp_reg(9, 23)
    a.b_cond(COND_CS, "stdx_pad_loop")

    # col = Xs_col + j * W_pad * 8
    a.ldr_x(10, FP, S_XSCOL)
    a.mul(11, 9, 20)
    a.add_reg(10, 10, 11, shift_amt=3)  # x10 = col

    # Copy column and sum
    a.add_reg(11, 27, 9, shift_amt=3)   # src = &X_all[w_start*P + j]
    a.mov_reg(12, 10)                   # dst = col
    a.mov_reg(13, 19)                   # cnt = W
    a.fmov_d_x(0, XZR)                  # sum = 0
    a.label("stdx_sum_loop")
    a.ldr_d(1, 11, 0)
    a.add_reg(11, 11, 28)
    a.str_d_post(1, 12, 8)
    a.fadd_d(0, 0, 1)
    a.subs_imm(13, 13, 1)
    a.b_cond(COND_NE, "stdx_sum_loop")

    # Zero tail W .. W_pad - 1
    a.sub_reg(13, 20, 19)
    a.label("stdx_ztail")
    a.cbz(13, "stdx_ztail_done")
    a.str_x(XZR, 12, 0)
    a.add_imm(12, 12, 8)
    a.sub_imm(13, 13, 1)
    a.b("stdx_ztail")
    a.label("stdx_ztail_done")

    a.fmul_d(9, 0, 8)                   # d9 = mean = sum * inv_W
    a.ldr_x(14, FP, S_MUX)
    a.str_d_reg(9, 14, 9)

    # Subtract mean & compute variance using NEON (.2d for pairs, scalar for odd)
    a.dup_2d_lane0(10, 9)               # v10.2d = {mean, mean}
    a.movi_zero_16b(11)                 # v11.2d = var acc
    a.mov_reg(12, 10)                   # ptr = col
    a.lsr_imm(13, 19, 1)                # W / 2
    a.label("stdx_var_vec")
    a.cbz(13, "stdx_var_odd")
    a.ldr_q(0, 12, 0)
    a.fsub_2d(0, 0, 10)
    a.str_q_post(0, 12, 16)
    a.fmla_2d(11, 0, 0)
    a.sub_imm(13, 13, 1)
    a.b("stdx_var_vec")
    a.label("stdx_var_odd")
    a.faddp_d(11, 11)                   # d11 = scalar sum of squares
    a.movz(14, 1)
    a.and_reg(13, 19, 14)
    a.cbz(13, "stdx_var_done")
    a.ldr_d(0, 12, 0)
    a.fsub_d(0, 0, 9)
    a.str_d(0, 12, 0)
    a.fmadd_d(11, 0, 0, 11)
    a.label("stdx_var_done")

    a.fmul_d(11, 11, 8)                 # v * inv_W
    a.fsqrt_d(11, 11)                   # sd
    a.ldr_d_const(12, "c_1e12m")
    a.fcmp_d(11, 12)
    a.b_cond(COND_LE, "stdx_const_col")

    # Non-constant column: scale by isd = 1/sd
    a.ldr_d_const(12, "c_one")
    a.fdiv_d(11, 12, 11)                # d11 = isd
    a.ldr_x(14, FP, S_INVSD)
    a.str_d_reg(11, 14, 9)
    a.dup_2d_lane0(12, 11)
    a.mov_reg(12, 10)                   # ptr = col
    a.lsr_imm(13, 20, 1)                # W_pad / 2
    a.label("stdx_scale_vec")
    a.ldr_q(0, 12, 0)
    a.fmul_2d(0, 0, 12)
    a.str_q_post(0, 12, 16)
    a.subs_imm(13, 13, 1)
    a.b_cond(COND_NE, "stdx_scale_vec")

    # x_new[j] = (x_day[j] - mean) * isd
    a.ldr_d_reg(0, 26, 9)
    a.fsub_d(0, 0, 9)
    a.fmul_d(0, 0, 11)
    a.ldr_x(14, FP, S_XNEW)
    a.str_d_reg(0, 14, 9)
    a.b("stdx_j_next")

    a.label("stdx_const_col")
    a.fmov_d_x(0, XZR)
    a.ldr_x(14, FP, S_INVSD)
    a.str_d_reg(0, 14, 9)
    a.ldr_x(14, FP, S_XNEW)
    a.str_d_reg(0, 14, 9)
    a.mov_reg(0, 10)
    a.lsl_imm(1, 20, 3)
    a.bl("fn_zero_mem")

    a.label("stdx_j_next")
    a.add_imm(9, 9, 1)
    a.b("stdx_j_loop")

    # Zero padded columns P .. P_pad - 1
    a.label("stdx_pad_loop")
    a.cmp_reg(9, 24)
    a.b_cond(COND_CS, "stdx_done")
    a.fmov_d_x(0, XZR)
    a.ldr_x(14, FP, S_MUX);   a.str_d_reg(0, 14, 9)
    a.ldr_x(14, FP, S_INVSD); a.str_d_reg(0, 14, 9)
    a.ldr_x(14, FP, S_XNEW);  a.str_d_reg(0, 14, 9)
    a.ldr_x(0, FP, S_XSCOL)
    a.mul(11, 9, 20)
    a.add_reg(0, 0, 11, shift_amt=3)
    a.lsl_imm(1, 20, 3)
    a.bl("fn_zero_mem")
    a.add_imm(9, 9, 1)
    a.b("stdx_pad_loop")
    a.label("stdx_done")

    # ------------------------------------------------------------------
    # Step 2: Center Y into Yc_col[24 x W_pad], compute ym[24] & y_var[24]
    # ------------------------------------------------------------------
    a.ldr_x(25, FP, S_YALL)
    a.movz(11, 24)
    a.mul(27, 22, 11)
    a.add_reg(27, 25, 27, shift_amt=3)  # &Y_all[w_start * 24]
    a.movz(28, 24 * 8)                  # row stride in Y_all = 192 B
    a.ldr_d(8, FP, S_INVW)
    a.movz(9, 0)                        # h = 0..23
    a.label("stdy_h_loop")
    a.cmp_imm(9, 24)
    a.b_cond(COND_CS, "stdy_done")

    a.ldr_x(10, FP, S_YCCOL)
    a.mul(11, 9, 20)
    a.add_reg(10, 10, 11, shift_amt=3)  # ycol
    a.add_reg(11, 27, 9, shift_amt=3)
    a.mov_reg(12, 10)
    a.mov_reg(13, 19)
    a.fmov_d_x(0, XZR)
    a.label("stdy_sum_loop")
    a.ldr_d(1, 11, 0)
    a.add_reg(11, 11, 28)
    a.str_d_post(1, 12, 8)
    a.fadd_d(0, 0, 1)
    a.subs_imm(13, 13, 1)
    a.b_cond(COND_NE, "stdy_sum_loop")

    a.sub_reg(13, 20, 19)
    a.label("stdy_ztail")
    a.cbz(13, "stdy_ztail_done")
    a.str_x(XZR, 12, 0)
    a.add_imm(12, 12, 8)
    a.sub_imm(13, 13, 1)
    a.b("stdy_ztail")
    a.label("stdy_ztail_done")

    a.fmul_d(9, 0, 8)                   # ym[h]
    a.ldr_x(14, FP, S_YM)
    a.str_d_reg(9, 14, 9)

    a.dup_2d_lane0(10, 9)
    a.movi_zero_16b(11)
    a.mov_reg(12, 10)
    a.lsr_imm(13, 19, 1)
    a.label("stdy_var_vec")
    a.cbz(13, "stdy_var_odd")
    a.ldr_q(0, 12, 0)
    a.fsub_2d(0, 0, 10)
    a.str_q_post(0, 12, 16)
    a.fmla_2d(11, 0, 0)
    a.sub_imm(13, 13, 1)
    a.b("stdy_var_vec")
    a.label("stdy_var_odd")
    a.faddp_d(11, 11)
    a.movz(14, 1)
    a.and_reg(13, 19, 14)
    a.cbz(13, "stdy_var_done")
    a.ldr_d(0, 12, 0)
    a.fsub_d(0, 0, 9)
    a.str_d(0, 12, 0)
    a.fmadd_d(11, 0, 0, 11)
    a.label("stdy_var_done")
    a.fmul_d(11, 11, 8)
    a.ldr_x(14, FP, S_YVAR)
    a.str_d_reg(11, 14, 9)
    a.add_imm(9, 9, 1)
    a.b("stdy_h_loop")
    a.label("stdy_done")

    # ------------------------------------------------------------------
    # Step 3 & 4: 4x4 NEON SYRK G = (1/W) Xs^T Xs & GEMM C = (1/W) Yc Xs^T
    # ------------------------------------------------------------------
    a.ldr_x(0, FP, S_XSCOL)
    a.ldr_x(1, FP, S_G)
    a.ldr_x(2, FP, S_PPAD)
    a.ldr_x(3, FP, S_WPAD)
    a.ldr_d(0, FP, S_INVW)
    a.bl("fn_syrk_4x4")

    a.ldr_x(0, FP, S_YCCOL)
    a.ldr_x(1, FP, S_XSCOL)
    a.ldr_x(2, FP, S_C)
    a.ldr_x(3, FP, S_PPAD)
    a.ldr_x(4, FP, S_WPAD)
    a.ldr_d(0, FP, S_INVW)
    a.bl("fn_gemm_4x4")

    # ------------------------------------------------------------------
    # Step 5: Ridge benchmark via Cholesky on max window (wi == max_w_idx)
    # ------------------------------------------------------------------
    a.ldr_x(9, FP, S_WI)
    a.ldr_x(10, FP, S_MAXWIDX)
    a.cmp_reg(9, 10)
    a.b_cond(COND_NE, "ridge_skip")

    a.ldr_x(19, FP, S_P)        # P
    a.ldr_x(20, FP, S_PPAD)     # P_pad
    a.lsl_imm(21, 20, 3)        # P_pad * 8
    a.ldr_x(22, FP, S_G)        # G
    a.ldr_x(23, FP, S_LCHOL)    # Lchol
    a.ldr_x(11, FP, S_HDR)
    a.ldr_d(8, 11, 80)          # d8 = ridge_alpha

    # Cholesky factorization: L * L^T = G + ridge_alpha * I
    a.movz(24, 0)               # i = 0 .. P - 1
    a.label("chol_i_loop")
    a.cmp_reg(24, 19)
    a.b_cond(COND_CS, "chol_solve")
    a.mul(25, 24, 21)
    a.add_reg(26, 23, 25)       # x26 = li = Lchol + i * P_pad * 8
    a.add_reg(27, 22, 25)       # x27 = gi = G + i * P_pad * 8

    a.movz(28, 0)               # j = 0 .. i - 1
    a.label("chol_j_loop")
    a.cmp_reg(28, 24)
    a.b_cond(COND_CS, "chol_diag")
    a.mul(9, 28, 21)
    a.add_reg(9, 23, 9)         # x9 = lj = Lchol + j * P_pad * 8
    a.ldr_d_reg(0, 27, 28)      # s = gi[j]
    # 4-way unrolled NEON dot of li[0..j-1] and lj[0..j-1]
    a.movi_zero_2d(1)
    a.movi_zero_2d(5)
    a.movi_zero_2d(6)
    a.movi_zero_2d(7)
    a.mov_reg(10, 26)
    a.mov_reg(11, 9)
    a.lsr_imm(12, 28, 3)        # j / 8
    a.cbz(12, "chol_k_vec2_init")
    a.label("chol_k_vec8")
    a.ldp_q(2, 3, 10, 32, mode="post")
    a.ldp_q(16, 17, 10, 32, mode="post")
    a.ldp_q(18, 19, 11, 32, mode="post")
    a.ldp_q(20, 21, 11, 32, mode="post")
    a.fmla_2d(1, 2, 18)
    a.fmla_2d(5, 3, 19)
    a.fmla_2d(6, 16, 20)
    a.fmla_2d(7, 17, 21)
    a.subs_imm(12, 12, 1)
    a.b_cond(COND_NE, "chol_k_vec8")
    a.fadd_2d(1, 1, 5)
    a.fadd_2d(6, 6, 7)
    a.fadd_2d(1, 1, 6)
    a.label("chol_k_vec2_init")
    a.movz(13, 6)
    a.and_reg(12, 28, 13)
    a.lsr_imm(12, 12, 1)
    a.cbz(12, "chol_k_odd")
    a.label("chol_k_vec")
    a.ldr_q_post(2, 10, 16)
    a.ldr_q_post(3, 11, 16)
    a.fmla_2d(1, 2, 3)
    a.subs_imm(12, 12, 1)
    a.b_cond(COND_NE, "chol_k_vec")
    a.label("chol_k_odd")
    a.faddp_d(1, 1)
    a.fsub_d(0, 0, 1)
    a.movz(13, 1)
    a.and_reg(12, 28, 13)
    a.cbz(12, "chol_k_done")
    a.ldr_d(2, 10, 0)
    a.ldr_d(3, 11, 0)
    a.fmsub_d(0, 2, 3, 0)
    a.label("chol_k_done")
    a.ldr_d_reg(4, 9, 28)       # lj[j]
    a.fdiv_d(0, 0, 4)
    a.str_d_reg(0, 26, 28)      # li[j] = s / lj[j]
    a.add_imm(28, 28, 1)
    a.b("chol_j_loop")

    a.label("chol_diag")
    a.ldr_d_reg(0, 27, 24)      # gi[i]
    a.fadd_d(0, 0, 8)           # + ridge_alpha
    a.movi_zero_2d(1)
    a.movi_zero_2d(5)
    a.movi_zero_2d(6)
    a.movi_zero_2d(7)
    a.mov_reg(10, 26)
    a.lsr_imm(12, 24, 3)
    a.cbz(12, "chol_d_vec2_init")
    a.label("chol_d_vec8")
    a.ldp_q(2, 3, 10, 32, mode="post")
    a.ldp_q(16, 17, 10, 32, mode="post")
    a.fmla_2d(1, 2, 2)
    a.fmla_2d(5, 3, 3)
    a.fmla_2d(6, 16, 16)
    a.fmla_2d(7, 17, 17)
    a.subs_imm(12, 12, 1)
    a.b_cond(COND_NE, "chol_d_vec8")
    a.fadd_2d(1, 1, 5)
    a.fadd_2d(6, 6, 7)
    a.fadd_2d(1, 1, 6)
    a.label("chol_d_vec2_init")
    a.movz(13, 6)
    a.and_reg(12, 24, 13)
    a.lsr_imm(12, 12, 1)
    a.cbz(12, "chol_d_odd")
    a.label("chol_d_vec")
    a.ldr_q_post(2, 10, 16)
    a.fmla_2d(1, 2, 2)
    a.subs_imm(12, 12, 1)
    a.b_cond(COND_NE, "chol_d_vec")
    a.label("chol_d_odd")
    a.faddp_d(1, 1)
    a.fsub_d(0, 0, 1)
    a.movz(13, 1)
    a.and_reg(12, 24, 13)
    a.cbz(12, "chol_d_done")
    a.ldr_d(2, 10, 0)
    a.fmsub_d(0, 2, 2, 0)
    a.label("chol_d_done")
    a.ldr_d_const(4, "c_1e18m")
    a.fcmp_d(0, 4)
    a.fcsel_d(0, 0, 4, COND_GT)
    a.fsqrt_d(0, 0)
    a.str_d_reg(0, 26, 24)      # li[i] = sqrt(diag)
    a.add_imm(24, 24, 1)
    a.b("chol_i_loop")

    # Solve L * L^T * beta = C[h] for all 24 hours
    a.label("chol_solve")
    a.movz(24, 0)               # h = 0..23
    a.label("rsolve_h_loop")
    a.cmp_imm(24, 24)
    a.b_cond(COND_CS, "ridge_skip")
    a.ldr_x(25, FP, S_C)
    a.mul(9, 24, 21)
    a.add_reg(25, 25, 9)        # x25 = ch
    a.ldr_x(26, FP, S_R)        # x26 = z (reuse r)
    a.ldr_x(27, FP, S_BETA)     # x27 = beta

    # Forward solve L * z = ch (4-way unrolled NEON dot)
    a.movz(28, 0)               # i = 0 .. P - 1
    a.label("fsol_i")
    a.cmp_reg(28, 19)
    a.b_cond(COND_CS, "bsol_start")
    a.mul(9, 28, 21)
    a.add_reg(9, 23, 9)         # li
    a.ldr_d_reg(0, 25, 28)      # ch[i]
    a.movi_zero_2d(1)
    a.movi_zero_2d(5)
    a.movi_zero_2d(6)
    a.movi_zero_2d(7)
    a.mov_reg(10, 9)
    a.mov_reg(11, 26)
    a.lsr_imm(12, 28, 3)
    a.cbz(12, "fsol_vec2_init")
    a.label("fsol_vec8")
    a.ldp_q(2, 3, 10, 32, mode="post")
    a.ldp_q(16, 17, 10, 32, mode="post")
    a.ldp_q(18, 19, 11, 32, mode="post")
    a.ldp_q(20, 21, 11, 32, mode="post")
    a.fmla_2d(1, 2, 18)
    a.fmla_2d(5, 3, 19)
    a.fmla_2d(6, 16, 20)
    a.fmla_2d(7, 17, 21)
    a.subs_imm(12, 12, 1)
    a.b_cond(COND_NE, "fsol_vec8")
    a.fadd_2d(1, 1, 5)
    a.fadd_2d(6, 6, 7)
    a.fadd_2d(1, 1, 6)
    a.label("fsol_vec2_init")
    a.movz(13, 6)
    a.and_reg(12, 28, 13)
    a.lsr_imm(12, 12, 1)
    a.cbz(12, "fsol_odd")
    a.label("fsol_vec")
    a.ldr_q_post(2, 10, 16)
    a.ldr_q_post(3, 11, 16)
    a.fmla_2d(1, 2, 3)
    a.subs_imm(12, 12, 1)
    a.b_cond(COND_NE, "fsol_vec")
    a.label("fsol_odd")
    a.faddp_d(1, 1)
    a.fsub_d(0, 0, 1)
    a.movz(13, 1)
    a.and_reg(12, 28, 13)
    a.cbz(12, "fsol_done")
    a.ldr_d(2, 10, 0)
    a.ldr_d(3, 11, 0)
    a.fmsub_d(0, 2, 3, 0)
    a.label("fsol_done")
    a.ldr_d_reg(4, 9, 28)       # li[i]
    a.fdiv_d(0, 0, 4)
    a.str_d_reg(0, 26, 28)      # z[i]
    a.add_imm(28, 28, 1)
    a.b("fsol_i")

    # Backward solve L^T * beta = z (4-way unrolled independent FMA accumulators)
    a.label("bsol_start")
    a.sub_imm(28, 19, 1)        # i = P - 1 down to 0
    a.label("bsol_i")
    a.ldr_d_reg(0, 26, 28)      # s = z[i]
    a.add_imm(9, 28, 1)         # k = i + 1
    a.sub_reg(13, 19, 9)        # rem = P - (i + 1)
    a.cbz(13, "bsol_k_done")
    a.mul(10, 9, 21)
    a.add_reg(10, 23, 10)
    a.add_reg(10, 10, 28, shift_amt=3)  # &Lchol[k*P_pad + i]
    a.add_reg(11, 27, 9, shift_amt=3)   # &beta[k]
    a.lsr_imm(12, 13, 2)        # rem / 4
    a.cbz(12, "bsol_k_tail")
    a.movi_zero_2d(5)
    a.movi_zero_2d(6)
    a.movi_zero_2d(7)
    a.movi_zero_2d(16)
    a.label("bsol_k4")
    a.ldp_d(3, 4, 11, 16, mode="post")
    a.ldp_d(17, 18, 11, 16, mode="post")
    a.ldr_d(2, 10, 0); a.add_reg(10, 10, 21)
    a.fmadd_d(5, 2, 3, 5)
    a.ldr_d(19, 10, 0); a.add_reg(10, 10, 21)
    a.fmadd_d(6, 19, 4, 6)
    a.ldr_d(20, 10, 0); a.add_reg(10, 10, 21)
    a.fmadd_d(7, 20, 17, 7)
    a.ldr_d(21, 10, 0); a.add_reg(10, 10, 21)
    a.fmadd_d(16, 21, 18, 16)
    a.subs_imm(12, 12, 1)
    a.b_cond(COND_NE, "bsol_k4")
    a.fadd_d(5, 5, 6)
    a.fadd_d(7, 7, 16)
    a.fadd_d(5, 5, 7)
    a.fsub_d(0, 0, 5)
    a.label("bsol_k_tail")
    a.movz(14, 3)
    a.and_reg(12, 13, 14)
    a.cbz(12, "bsol_k_done")
    a.label("bsol_k")
    a.ldr_d(2, 10, 0)
    a.add_reg(10, 10, 21)
    a.ldr_d_post(3, 11, 8)
    a.fmsub_d(0, 2, 3, 0)
    a.subs_imm(12, 12, 1)
    a.b_cond(COND_NE, "bsol_k")
    a.label("bsol_k_done")
    a.mul(10, 28, 21)
    a.add_reg(10, 23, 10)
    a.ldr_d_reg(4, 10, 28)      # Lchol[i, i]
    a.fdiv_d(0, 0, 4)
    a.str_d_reg(0, 27, 28)      # beta[i]
    a.cbz(28, "bsol_done")
    a.sub_imm(28, 28, 1)
    a.b("bsol_i")

    a.label("bsol_done")
    # Zero tail beta[P..P_pad-1]
    a.mov_reg(9, 19)
    a.label("bsol_ztail")
    a.cmp_reg(9, 20)
    a.b_cond(COND_CS, "bsol_pred")
    a.str_x_reg(XZR, 27, 9)
    a.add_imm(9, 9, 1)
    a.b("bsol_ztail")
    a.label("bsol_pred")
    a.ldr_x(0, FP, S_XNEW)
    a.mov_reg(1, 27)
    a.mov_reg(2, 20)
    a.bl("fn_dot_p_pad")
    a.ldr_x(9, FP, S_YM)
    a.ldr_d_reg(1, 9, 24)
    a.fadd_d(0, 0, 1)
    # fc_ridge[ti * 24 + h] = pred
    a.ldr_x(9, FP, S_TI)
    a.movz(10, 24)
    a.mul(9, 9, 10)
    a.add_reg(9, 9, 24)
    a.ldr_x(10, FP, S_FCRIDGE)
    a.str_d_reg(0, 10, 9)
    a.add_imm(24, 24, 1)
    a.b("rsolve_h_loop")

    a.label("ridge_skip")

    # ------------------------------------------------------------------
    # Step 6: Per-hour Lasso path (Active-submatrix G_act + Rank-8 delayed-flush CD)
    # ------------------------------------------------------------------
    # df_cap = clamp((uint32)(df_cap_frac * W), 1, W - 2)
    a.ldr_x(19, FP, S_W)
    a.ucvtf_d_x(0, 19)
    a.ldr_x(9, FP, S_HDR)
    a.ldr_d(1, 9, 88)           # df_cap_frac
    a.fmul_d(0, 0, 1)
    a.fcvtzs_x_d(10, 0)
    a.cmp_imm(10, 1)
    a.b_cond(COND_GE, "dfcap_lo_ok")
    a.movz(10, 1)
    a.label("dfcap_lo_ok")
    a.sub_imm(11, 19, 2)
    a.cmp_reg(10, 11)
    a.b_cond(COND_LE, "dfcap_hi_ok")
    a.mov_reg(10, 11)
    a.label("dfcap_hi_ok")
    a.str_x(10, FP, S_DFCAP)

    a.str_x(XZR, FP, S_H)
    a.label("lasso_h_loop")
    a.ldr_x(9, FP, S_H)
    a.cmp_imm(9, 24)
    a.b_cond(COND_CS, "wi_next")

    a.ldr_x(19, FP, S_P)        # P
    a.ldr_x(20, FP, S_PPAD)     # P_pad
    a.lsl_imm(21, 20, 3)        # P_pad * 8
    a.ldr_x(22, FP, S_C)
    a.mul(10, 9, 21)
    a.add_reg(22, 22, 10)       # x22 = ch = C + h * P_pad * 8

    # lam_max = max(|ch[0..P-1]|)
    a.fmov_d_x(8, XZR)
    a.movz(10, 0)
    a.label("lmax_loop")
    a.cmp_reg(10, 19)
    a.b_cond(COND_CS, "lmax_done")
    a.ldr_d_reg(0, 22, 10)
    a.fabs_d(0, 0)
    a.fcmp_d(0, 8)
    a.fcsel_d(8, 0, 8, COND_GT)
    a.add_imm(10, 10, 1)
    a.b("lmax_loop")
    a.label("lmax_done")

    # out_idx = ((wi * n_test) + ti) * 24 + h
    a.ldr_x(10, FP, S_WI)
    a.ldr_x(11, FP, S_NTEST)
    a.mul(10, 10, 11)
    a.ldr_x(11, FP, S_TI)
    a.add_reg(10, 10, 11)
    a.movz(11, 24)
    a.mul(10, 10, 11)
    a.add_reg(10, 10, 9)        # x10 = out_idx

    a.ldr_d_const(0, "c_1e15m")
    a.fcmp_d(8, 0)
    a.b_cond(COND_GT, "lasso_run_path")

    # Trivial lam_max <= 1e-15: pred = ym[h], sel_lam = 0, act_df = 0 (converged)
    a.ldr_x(11, FP, S_YM)
    a.ldr_d_reg(0, 11, 9)
    a.ldr_x(11, FP, S_FCWIN);  a.str_d_reg(0, 11, 10)
    a.fmov_d_x(1, XZR)
    a.ldr_x(11, FP, S_SELLAM); a.str_d_reg(1, 11, 10)
    a.ldr_x(11, FP, S_ACTDF);  a.str_d_reg(1, 11, 10)
    a.ldr_x(11, FP, S_CONVFITS)
    a.add_imm(11, 11, 1)
    a.str_x(11, FP, S_CONVFITS)
    a.b("lasso_h_next")

    a.label("lasso_run_path")
    # Compute eff_tol = cd_tol * max(sqrt(y_var[h]), 1.0)
    a.ldr_x(11, FP, S_YVAR)
    a.ldr_d_reg(0, 11, 9)
    a.fsqrt_d(0, 0)
    a.ldr_d_const(1, "c_one")
    a.fcmp_d(0, 1)
    a.fcsel_d(0, 0, 1, COND_GT)
    a.ldr_x(11, FP, S_HDR)
    a.ldr_d(1, 11, 72)          # cd_tol
    a.fmul_d(0, 0, 1)
    a.str_d(0, FP, S_EFFTOL)

    # Initialize beta=0, best_beta=0, r=ch, active=0
    a.ldr_x(0, FP, S_BETA);  a.mov_reg(1, 21); a.bl("fn_zero_mem")
    a.ldr_x(0, FP, S_BBETA); a.mov_reg(1, 21); a.bl("fn_zero_mem")
    a.ldr_x(0, FP, S_R);     a.mov_reg(1, 22); a.mov_reg(2, 20); a.bl("fn_copy_f64")
    a.ldr_x(0, FP, S_ACTIVE); a.mov_reg(1, 20); a.bl("fn_zero_mem")

    a.str_x(XZR, FP, S_NACT)
    a.movz(9, 1)
    a.str_x(9, FP, S_ALLCONV)
    a.ldr_d_const(0, "c_1e300")
    a.str_d(0, FP, S_BSCORE)
    a.str_d(8, FP, S_BLAM)
    a.str_x(XZR, FP, S_BDF)
    a.str_d(8, FP, S_LAM)
    a.str_x(XZR, FP, S_KL)

    # Pin hot pointers across lambda path:
    # x19 = P, x20 = P_pad, x21 = P_pad*8, x22 = ch
    # x23 = G, x24 = r, x25 = beta, x26 = act_idx, x27 = active
    a.ldr_x(23, FP, S_G)
    a.ldr_x(24, FP, S_R)
    a.ldr_x(25, FP, S_BETA)
    a.ldr_x(26, FP, S_ACTIDX)
    a.ldr_x(27, FP, S_ACTIVE)

    a.label("kl_loop")
    a.ldr_x(9, FP, S_KL)
    a.ldr_x(10, FP, S_HDR)
    a.ldr_w(11, 10, 48)         # n_lam
    a.cmp_reg(9, 11)
    a.b_cond(COND_CS, "kl_done")

    a.ldr_d(8, FP, S_LAM)       # d8 = lam
    a.ldr_d(9, FP, S_EFFTOL)    # d9 = eff_tol
    a.fneg_d(11, 8)             # d11 = -lam (pinned across cd_act_while)
    a.movi_zero_2d(12)          # d12 = +0.0 (pinned across cd_act_while)
    a.ldr_w(28, 10, 52)         # x28 = max_iter
    a.str_x(XZR, FP, S_SWEEPS)
    a.str_x(XZR, FP, S_LAMCONV)

    # Outer while (sweeps < max_iter)
    a.label("cd_outer_loop")
    a.ldr_x(9, FP, S_SWEEPS)
    a.cmp_reg(9, 28)
    a.b_cond(COND_CS, "cd_path_conv")

    # If n_act == 0, skip active-submatrix phase straight to KKT pass
    a.ldr_x(13, FP, S_NACT)
    a.cbz(13, "cd_kkt_pass")

    # Compute n_pad = (n_act + 7) & ~7 and snapshot beta_snap[m], r_act[m]
    a.add_imm(14, 13, 7)
    a.movz(15, 7)
    a.bic_reg(14, 14, 15)
    a.str_x(14, FP, S_NPAD)

    a.ldr_x(15, FP, S_BSNAP)
    a.ldr_x(16, FP, S_RACT)
    a.movz(11, 0)
    a.label("cd_snap_loop")
    a.ldr_w_reg(17, 26, 11)     # j = act_idx[m]
    a.ldr_d_reg(0, 25, 17)      # beta[j]
    a.str_d_reg(0, 15, 11)      # beta_snap[m]
    a.ldr_d_reg(1, 24, 17)      # r[j]
    a.str_d_reg(1, 16, 11)      # r_act[m]
    a.add_imm(11, 11, 1)
    a.cmp_reg(11, 13)
    a.b_cond(COND_CC, "cd_snap_loop")
    a.label("cd_snap_zpad")
    a.cmp_reg(11, 14)
    a.b_cond(COND_CS, "cd_snap_done")
    a.str_x_reg(XZR, 16, 11)
    a.add_imm(11, 11, 1)
    a.b("cd_snap_zpad")

    a.label("cd_snap_done")
    a.str_x(XZR, FP, S_ACTCONV)
    # Pin ALL hot loop state in registers across cd_act_while (preserved by inlined fl8 & fn_flush_r_k!):
    # x13 = n_act (>0), x15 = &buf_g, x16 = &buf_d, x17 = n_pad
    # x19 = sweeps (restored from S_P after), x20 = local_cd_upd (restored from S_PPAD after)
    # x23 = G_act row ptr, x24 = r_act, x25 = beta, x26 = act_idx, x28 = max_iter
    # d8 = lam, d9 = eff_tol, d10 = max_diff, d11 = -lam, d12 = +0.0
    a.ldr_x(19, FP, S_SWEEPS)
    a.movz(20, 0)               # local_cd_upd = 0
    a.add_imm(15, FP, S_BUFG)
    a.add_imm(16, FP, S_BUFD)
    a.mov_reg(17, 14)           # x17 = n_pad
    a.ldr_x(24, FP, S_RACT)

    a.label("cd_act_while")
    a.cmp_reg(19, 28)
    a.b_cond(COND_CS, "cd_act_flush_full")

    a.add_imm(19, 19, 1)

    a.movi_zero_2d(10)          # d10 = max_diff = 0.0 (zero-cycle idiom)
    a.movz(11, 0)               # x11 = m = 0 .. n_act - 1
    a.movz(12, 0)               # x12 = nb = 0 (pending Rank-8 flush count)
    a.ldr_x(23, FP, S_GACT)     # x23 = running G_act + m * P_pad * 8 pointer

    # Bottom-tested active-coordinate loop (n_act > 0 guaranteed)
    a.label("cd_act_m_loop")
    a.ldr_w_reg(14, 26, 11)     # x14 = j = act_idx[m]
    a.ldr_d_reg(0, 24, 11)      # d0 = rj = r_act[m]
    a.ldr_d_reg(4, 25, 14)      # d4 = old_b = beta[j] (hoisted to hide load latency)

    # Apply delayed pending updates b = 0 .. nb-1 in exact sequential IEEE-754 order (bottom-tested)
    a.cbz(12, "cd_act_rj_ready")
    a.mov_reg(0, 15)            # ptr_g = &buf_g[0]
    a.mov_reg(1, 16)            # ptr_d = &buf_d[0]
    a.mov_reg(2, 12)            # cnt = nb
    a.label("cd_act_fix_loop")
    a.ldr_x_post(3, 0, 8)
    a.ldr_d_reg(1, 3, 11)
    a.ldr_d_post(2, 1, 8)
    a.fmsub_d(0, 1, 2, 0)
    a.subs_imm(2, 2, 1)
    a.b_cond(COND_NE, "cd_act_fix_loop")
    a.label("cd_act_rj_ready")

    # Branchless 6-insn critical-path-optimal soft-thresholding (d8=+lam, d11=-lam, d12=0.0)
    a.fadd_d(0, 0, 4)           # d0 = z = rj + old_b
    a.fcmp_d(0, 11)             # z vs -lam
    a.fadd_d(1, 0, 8)           # z + lam
    a.fcsel_d(1, 12, 1, COND_PL)  # (z >= -lam) ? 0.0 : z + lam
    a.fsub_d(3, 0, 8)           # z - lam
    a.fcmp_d(0, 8)              # z vs +lam
    a.fcsel_d(1, 1, 3, COND_LE) # d1 = new_b

    a.fsub_d(5, 1, 4)           # d5 = diff = new_b - old_b
    a.fcmp_d_zero(5)
    a.b_cond(COND_EQ, "cd_act_m_next")

    a.str_d_reg(1, 25, 14)      # beta[j] = new_b
    a.fabs_d(6, 5)
    a.fcmp_d(6, 10)
    a.fcsel_d(10, 6, 10, COND_GT)  # max_diff = max(max_diff, |diff|)

    # Queue (x23 = G_act + m*P_pad*8, diff) into buf_g[nb], buf_d[nb]
    a.str_x_reg(23, 15, 12)
    a.str_d_reg(5, 16, 12)
    a.add_imm(12, 12, 1)

    a.cmp_imm(12, 8)
    a.b_cond(COND_CC, "cd_act_m_next")

    # Inlined Rank-8 128B flush into r_act (zero bl/ret call overhead; preserves x11..x30 & v8..v15)
    a.add_imm(20, 20, 8)
    _emit_flush_r_8_body(a, 24, 15, 16, 17, "cdfl8")
    a.movz(12, 0)

    a.label("cd_act_m_next")
    a.add_imm(11, 11, 1)
    a.add_reg(23, 23, 21)       # advance running G_act row pointer
    a.cmp_reg(11, 13)
    a.b_cond(COND_CC, "cd_act_m_loop")

    a.label("cd_act_m_done")
    a.cbz(12, "cd_act_chk_tol")
    a.add_reg(20, 20, 12)
    a.mov_reg(0, 24)
    a.mov_reg(1, 15)
    a.mov_reg(2, 16)
    a.mov_reg(3, 12)
    a.mov_reg(4, 17)
    a.bl("fn_flush_r_k")

    a.label("cd_act_chk_tol")
    a.fcmp_d(10, 9)             # max_diff < eff_tol ?
    a.b_cond(COND_GE, "cd_act_while")
    a.movz(9, 1)
    a.str_x(9, FP, S_ACTCONV)

    # Restore x19=P, x20=P_pad, x23=G, x24=r, write back sweeps & local_cd_upd
    a.label("cd_act_flush_full")
    a.str_x(19, FP, S_SWEEPS)
    a.ldr_x(9, FP, S_CDUPD)
    a.add_reg(9, 9, 20)
    a.str_x(9, FP, S_CDUPD)
    a.ldr_x(19, FP, S_P)
    a.ldr_x(20, FP, S_PPAD)
    a.ldr_x(23, FP, S_G)
    a.ldr_x(24, FP, S_R)
    a.movz(11, 0)               # m = 0 .. n_act - 1
    a.movz(12, 0)               # nb = 0
    a.ldr_x(13, FP, S_NACT)
    a.ldr_x(17, FP, S_BSNAP)    # hoist beta_snap ptr out of loop
    a.add_imm(15, FP, S_BUFG)   # hoist &buf_g out of loop
    a.add_imm(16, FP, S_BUFD)   # hoist &buf_d out of loop
    a.label("cd_net_loop")
    a.ldr_w_reg(14, 26, 11)     # j = act_idx[m]
    a.ldr_d_reg(0, 25, 14)      # beta[j]
    a.ldr_d_reg(1, 17, 11)      # beta_snap[m]
    a.fsub_d(0, 0, 1)           # delta = beta[j] - beta_snap[m]
    a.fcmp_d_zero(0)
    a.b_cond(COND_EQ, "cd_net_next")
    a.mul(14, 14, 21)
    a.add_reg(14, 23, 14)
    a.str_x_reg(14, 15, 12)
    a.str_d_reg(0, 16, 12)
    a.add_imm(12, 12, 1)
    a.cmp_imm(12, 8)
    a.b_cond(COND_CC, "cd_net_next")
    a.mov_reg(0, 24)
    a.mov_reg(1, 15)
    a.mov_reg(2, 16)
    a.mov_reg(3, 20)
    a.bl("fn_flush_r_8")
    a.movz(12, 0)
    a.label("cd_net_next")
    a.add_imm(11, 11, 1)
    a.cmp_reg(11, 13)
    a.b_cond(COND_CC, "cd_net_loop")

    a.label("cd_net_done")
    a.cbz(12, "cd_net_chk_conv")
    a.mov_reg(0, 24)
    a.mov_reg(1, 15)
    a.mov_reg(2, 16)
    a.mov_reg(3, 12)
    a.mov_reg(4, 20)
    a.bl("fn_flush_r_k")

    a.label("cd_net_chk_conv")
    a.ldr_x(9, FP, S_ACTCONV)
    a.cbz(9, "cd_path_conv")

    # Full KKT check & active-set entry pass (j = 0 .. P - 1, P >= 1 guaranteed)
    a.label("cd_kkt_pass")
    a.movz(11, 0)               # j = 0 .. P - 1
    a.movz(12, 0)               # nb = 0
    a.movz(13, 0)               # entered = 0
    a.add_imm(15, FP, S_BUFG)   # hoist &buf_g (preserved by fl8/flk)
    a.add_imm(16, FP, S_BUFD)   # hoist &buf_d (preserved by fl8/flk)
    a.ldr_x(17, FP, S_INVSD)    # hoist inv_sd (preserved by fl8/flk)
    a.label("cd_kkt_j_loop")
    a.ldrb_reg(14, 27, 11)      # active[j]
    a.cbnz(14, "cd_kkt_j_next")
    a.ldr_d_reg(0, 17, 11)      # inv_sd[j]
    a.fcmp_d_zero(0)
    a.b_cond(COND_EQ, "cd_kkt_j_next")

    # Compute effective rj with pending KKT entries (bottom-tested)
    a.ldr_d_reg(0, 24, 11)
    a.cbz(12, "cd_kkt_rj_ready")
    a.mov_reg(0, 15)
    a.mov_reg(1, 16)
    a.mov_reg(2, 12)
    a.label("cd_kkt_fix_rj")
    a.ldr_x_post(3, 0, 8)
    a.ldr_d_reg(1, 3, 11)
    a.ldr_d_post(2, 1, 8)
    a.fmsub_d(0, 1, 2, 0)
    a.subs_imm(2, 2, 1)
    a.b_cond(COND_NE, "cd_kkt_fix_rj")
    a.label("cd_kkt_rj_ready")

    a.fabs_d(1, 0)
    a.fcmp_d(1, 8)              # |rj| > lam ?
    a.b_cond(COND_LE, "cd_kkt_j_next")

    # Enter j into active set and populate G_act row/col idx!
    a.movz(14, 1)
    a.strb_reg(14, 27, 11)      # active[j] = 1
    a.ldr_x(14, FP, S_NACT)     # x14 = idx = n_act
    a.str_w_reg(11, 26, 14)     # act_idx[idx] = j
    a.add_imm(5, 14, 1)
    a.str_x(5, FP, S_NACT)

    # Populate symmetric G_act row idx and column idx from G[j, act_idx[0..idx]]
    a.mul(5, 11, 21)
    a.add_reg(5, 23, 5)         # x5 = gj = G + j * P_pad * 8
    a.ldr_x(0, FP, S_GACT)      # x0 = G_act
    a.mul(1, 14, 21)
    a.add_reg(1, 0, 1)          # x1 = gact_new = G_act + idx * P_pad * 8
    a.movz(2, 0)                # k = 0 .. idx - 1
    a.label("cd_kkt_gact_loop")
    a.cmp_reg(2, 14)
    a.b_cond(COND_CS, "cd_kkt_gact_diag")
    a.ldr_w_reg(3, 26, 2)       # act_idx[k]
    a.ldr_d_reg(4, 5, 3)        # v = gj[act_idx[k]]
    a.str_d_reg(4, 1, 2)        # gact_new[k] = v
    a.mul(4, 2, 21)
    a.add_reg(4, 0, 4)
    a.str_d_reg(4, 4, 14)       # G_act[k * P_pad + idx] = v
    a.add_imm(2, 2, 1)
    a.b("cd_kkt_gact_loop")
    a.label("cd_kkt_gact_diag")
    a.ldr_d_reg(4, 5, 11)       # gj[j]
    a.str_d_reg(4, 1, 14)       # gact_new[idx] = gj[j]

    # new_b = soft_thresh(rj, lam) (already know |rj| > lam; d0=rj, d1=|rj|)
    a.fsub_d(1, 1, 8)
    a.fneg_d(3, 1)
    a.fcmp_d_zero(0)
    a.fcsel_d(1, 1, 3, COND_GE)
    a.str_d_reg(1, 25, 11)      # beta[j] = new_b
    a.movz(13, 1)               # entered = 1

    a.str_x_reg(5, 15, 12)
    a.str_d_reg(1, 16, 12)
    a.add_imm(12, 12, 1)
    a.cmp_imm(12, 8)
    a.b_cond(COND_CC, "cd_kkt_j_next")

    a.ldr_x(5, FP, S_CDUPD)
    a.add_imm(5, 5, 8)
    a.str_x(5, FP, S_CDUPD)
    a.mov_reg(0, 24)
    a.mov_reg(1, 15)
    a.mov_reg(2, 16)
    a.mov_reg(3, 20)
    a.bl("fn_flush_r_8")
    a.movz(12, 0)

    a.label("cd_kkt_j_next")
    a.add_imm(11, 11, 1)
    a.cmp_reg(11, 19)
    a.b_cond(COND_CC, "cd_kkt_j_loop")

    a.label("cd_kkt_done")
    a.cbz(12, "cd_kkt_chk_ent")
    a.ldr_x(5, FP, S_CDUPD)
    a.add_reg(5, 5, 12)
    a.str_x(5, FP, S_CDUPD)
    a.mov_reg(0, 24)
    a.mov_reg(1, 15)
    a.mov_reg(2, 16)
    a.mov_reg(3, 12)
    a.mov_reg(4, 20)
    a.bl("fn_flush_r_k")

    a.label("cd_kkt_chk_ent")
    a.cbnz(13, "cd_kkt_reenter")
    a.movz(9, 1)
    a.str_x(9, FP, S_LAMCONV)
    a.b("cd_path_conv")
    a.label("cd_kkt_reenter")
    a.ldr_x(9, FP, S_SWEEPS)
    a.add_imm(9, 9, 1)
    a.str_x(9, FP, S_SWEEPS)
    a.b("cd_outer_loop")

    # ------------------------------------------------------------------
    # Score converged lambda_k via AICc / BIC: MSE = y_var[h] - beta.(c+r)
    # ------------------------------------------------------------------
    a.label("cd_path_conv")
    a.ldr_x(9, FP, S_LAMCONV)
    a.cbnz(9, "cd_conv_ok")
    a.str_x(XZR, FP, S_ALLCONV)
    a.label("cd_conv_ok")
    # Branchless 4-way NEON df count over beta[0..P_pad-1] (beta[P..P_pad-1] == 0.0):
    # fcmeq.2d yields -1 for == 0.0 and 0 for != 0.0, so df = P_pad + sum(fcmeq.2d).
    a.movi_zero_2d(0)
    a.movi_zero_2d(1)
    a.movi_zero_2d(2)
    a.movi_zero_2d(3)
    a.mov_reg(12, 25)           # beta
    a.lsr_imm(13, 20, 3)        # P_pad / 8 (>= 1)
    a.label("df_cnt_loop")
    a.ldp_q(4, 5, 12, 32, mode="post")
    a.ldp_q(6, 7, 12, 32, mode="post")
    a.fcmeq_2d_zero(4, 4)
    a.fcmeq_2d_zero(5, 5)
    a.fcmeq_2d_zero(6, 6)
    a.fcmeq_2d_zero(7, 7)
    a.add_2d(0, 0, 4)
    a.add_2d(1, 1, 5)
    a.add_2d(2, 2, 6)
    a.add_2d(3, 3, 7)
    a.subs_imm(13, 13, 1)
    a.b_cond(COND_NE, "df_cnt_loop")
    a.add_2d(0, 0, 1)
    a.add_2d(2, 2, 3)
    a.add_2d(0, 0, 2)
    a.addp_d(0, 0)
    a.fmov_x_d(11, 0)           # -count_zeros_in_P_pad
    a.add_reg(11, 20, 11)       # x11 = df = P_pad - count_zeros_in_P_pad

    a.movi_zero_16b(0)
    a.movi_zero_16b(1)
    a.mov_reg(12, 25)           # beta
    a.mov_reg(13, 22)           # ch
    a.mov_reg(14, 24)           # r
    a.lsr_imm(15, 20, 2)        # P_pad / 4
    a.label("mse_dot_loop")
    a.ldp_q(2, 3, 12, 32, mode="post")
    a.ldp_q(4, 5, 13, 32, mode="post")
    a.ldp_q(6, 7, 14, 32, mode="post")
    a.fadd_2d(4, 4, 6)
    a.fadd_2d(5, 5, 7)
    a.fmla_2d(0, 2, 4)
    a.fmla_2d(1, 3, 5)
    a.subs_imm(15, 15, 1)
    a.b_cond(COND_NE, "mse_dot_loop")
    a.fadd_2d(0, 0, 1)
    a.faddp_d(0, 0)             # d0 = beta.(c + r)

    a.ldr_x(12, FP, S_YVAR)
    a.ldr_x(13, FP, S_H)
    a.ldr_d_reg(1, 12, 13)      # y_var[h]
    a.fsub_d(0, 1, 0)           # mse
    a.ldr_d_const(2, "c_1e12m")
    a.fcmp_d(0, 2)
    a.fcsel_d(0, 0, 2, COND_GT) # max(mse, 1e-12)

    # Require true convergence before accepting AICc/BIC candidate
    a.ldr_x(12, FP, S_LAMCONV)
    a.cbz(12, "score_skip")
    # Check if kl == 0 || df < df_cap
    a.ldr_x(12, FP, S_KL)
    a.ldr_x(13, FP, S_DFCAP)
    a.cbz(12, "score_eval")
    a.cmp_reg(11, 13)
    a.b_cond(COND_CS, "score_skip")

    a.label("score_eval")
    # Save df (x11) in x12 across fn_log_f64 (fn_log_f64 only clobbers x0..x2, d0..d6!)
    a.bl("fn_log_f64")          # d0 = ln(mse)
    a.ldr_x(12, FP, S_W)
    a.ucvtf_d_x(1, 12)          # d1 = (double)W
    a.fmul_d(0, 0, 1)           # d0 = W * ln(mse)
    a.ucvtf_d_x(2, 11)          # d2 = (double)df
    a.ldr_x(13, FP, S_HDR)
    a.ldr_w(14, 13, 56)         # criterion
    a.cbnz(14, "score_bic")

    # AICc: W*ln(mse) + 2*df + 2*df*(df+1)/(W - df - 1)
    a.fadd_d(3, 2, 2)           # 2*df
    a.fadd_d(0, 0, 3)
    a.ldr_d_const(4, "c_one")
    a.fadd_d(5, 2, 4)           # df + 1
    a.fmul_d(3, 3, 5)           # 2*df*(df+1)
    a.sub_reg(14, 12, 11)
    a.sub_imm(14, 14, 1)        # W - df - 1
    a.ucvtf_d_x(5, 14)
    a.fdiv_d(3, 3, 5)
    a.fadd_d(0, 0, 3)
    a.b("score_cmp")

    a.label("score_bic")
    a.ldr_d(3, FP, S_LOGW)
    a.fmadd_d(0, 2, 3, 0)       # W*ln(mse) + df * ln(W)

    a.label("score_cmp")
    a.ldr_d(1, FP, S_BSCORE)
    a.fcmp_d(0, 1)
    a.b_cond(COND_GE, "score_skip")
    a.str_d(0, FP, S_BSCORE)
    a.ldr_d(2, FP, S_LAM)
    a.str_d(2, FP, S_BLAM)
    a.str_x(11, FP, S_BDF)
    a.ldr_x(0, FP, S_BBETA)
    a.mov_reg(1, 25)
    a.mov_reg(2, 20)
    a.bl("fn_copy_f64")

    a.label("score_skip")
    # Early stop if df >= df_cap (canonical glmnet dfmax stopping rule)
    a.ldr_x(13, FP, S_DFCAP)
    a.cmp_reg(11, 13)
    a.b_cond(COND_CS, "kl_done")

    # lam *= lambda_ratio; kl++
    a.ldr_d(0, FP, S_LAM)
    a.ldr_x(13, FP, S_HDR)
    a.ldr_d(1, 13, 64)          # lambda_ratio
    a.fmul_d(0, 0, 1)
    a.str_d(0, FP, S_LAM)
    a.ldr_x(12, FP, S_KL)
    a.add_imm(12, 12, 1)
    a.str_x(12, FP, S_KL)
    a.b("kl_loop")

    # Store window forecast, selected lambda, active df
    a.label("kl_done")
    a.ldr_x(9, FP, S_ALLCONV)
    a.cbz(9, "kl_done_no_inc")
    a.ldr_x(10, FP, S_CONVFITS)
    a.add_imm(10, 10, 1)
    a.str_x(10, FP, S_CONVFITS)
    a.label("kl_done_no_inc")
    a.ldr_x(0, FP, S_XNEW)
    a.ldr_x(1, FP, S_BBETA)
    a.mov_reg(2, 20)
    a.bl("fn_dot_p_pad")
    a.ldr_x(9, FP, S_H)
    a.ldr_x(10, FP, S_YM)
    a.ldr_d_reg(1, 10, 9)
    a.fadd_d(0, 0, 1)

    a.ldr_x(10, FP, S_WI)
    a.ldr_x(11, FP, S_NTEST)
    a.mul(10, 10, 11)
    a.ldr_x(11, FP, S_TI)
    a.add_reg(10, 10, 11)
    a.movz(11, 24)
    a.mul(10, 10, 11)
    a.add_reg(10, 10, 9)        # out_idx

    a.ldr_x(11, FP, S_FCWIN);  a.str_d_reg(0, 11, 10)
    a.ldr_d(1, FP, S_BLAM)
    a.ldr_x(11, FP, S_SELLAM); a.str_d_reg(1, 11, 10)
    a.ldr_x(12, FP, S_BDF)
    a.ucvtf_d_x(2, 12)
    a.ldr_x(11, FP, S_ACTDF);  a.str_d_reg(2, 11, 10)

    a.label("lasso_h_next")
    a.ldr_x(9, FP, S_H)
    a.add_imm(9, 9, 1)
    a.str_x(9, FP, S_H)
    a.b("lasso_h_loop")

    a.label("wi_next")
    a.ldr_x(9, FP, S_WI)
    a.add_imm(9, 9, 1)
    a.str_x(9, FP, S_WI)
    a.b("wi_loop")

    # ------------------------------------------------------------------
    # Step 7: Equal-weight LEAR multi-window ensemble for day ti
    # ------------------------------------------------------------------
    a.label("wi_done")
    a.ldr_x(19, FP, S_NWIN)
    a.ucvtf_d_x(8, 19)
    a.ldr_d_const(0, "c_one")
    a.fdiv_d(8, 0, 8)           # d8 = 1.0 / n_win
    a.ldr_x(20, FP, S_TI)
    a.ldr_x(21, FP, S_NTEST)
    a.movz(22, 24)
    a.mul(23, 21, 22)           # n_obs = n_test * 24
    a.mul(24, 20, 22)           # ti * 24
    a.ldr_x(25, FP, S_FCWIN)
    a.ldr_x(26, FP, S_FCENS)

    a.movz(9, 0)                # h = 0..23
    a.label("ens_h_loop")
    a.cmp_imm(9, 24)
    a.b_cond(COND_CS, "ti_next")
    a.fmov_d_x(0, XZR)
    a.movz(10, 0)               # wi
    a.add_reg(11, 24, 9)        # ti*24 + h
    a.label("ens_w_loop")
    a.cmp_reg(10, 19)
    a.b_cond(COND_CS, "ens_w_done")
    a.mul(12, 10, 23)
    a.add_reg(12, 12, 11)
    a.ldr_d_reg(1, 25, 12)
    a.fadd_d(0, 0, 1)
    a.add_imm(10, 10, 1)
    a.b("ens_w_loop")
    a.label("ens_w_done")
    a.fmul_d(0, 0, 8)
    a.str_d_reg(0, 26, 11)
    a.add_imm(9, 9, 1)
    a.b("ens_h_loop")

    a.label("ti_next")
    a.ldr_x(9, FP, S_TI)
    a.add_imm(9, 9, 1)
    a.str_x(9, FP, S_TI)
    a.b("ti_loop")

    # ==================================================================
    # Step 8: Forecast Accuracy Metrics across (n_win + 3) models
    # ==================================================================
    a.label("ti_done")
    a.ldr_x(19, FP, S_NTEST)
    a.movz(9, 24)
    a.mul(20, 19, 9)            # x20 = n_obs = n_test * 24
    a.ucvtf_d_x(8, 20)
    a.ldr_d_const(0, "c_one")
    a.fdiv_d(8, 0, 8)           # d8 = inv_obs
    a.ldr_x(21, FP, S_YALL)
    a.ldr_x(10, FP, S_TSTART)
    a.mul(10, 10, 9)
    a.add_reg(21, 21, 10, shift_amt=3)  # x21 = Y_test
    a.ldr_x(22, FP, S_YNAIVE)           # x22 = Y_naive

    # Compute mae_naive for rMAE denominator (d9)
    a.fmov_d_x(9, XZR)
    a.movz(10, 0)
    a.label("naive_mae_loop")
    a.cmp_reg(10, 20)
    a.b_cond(COND_CS, "naive_mae_done")
    a.ldr_d_reg(0, 21, 10)
    a.ldr_d_reg(1, 22, 10)
    a.fsub_d(0, 0, 1)
    a.fabs_d(0, 0)
    a.fadd_d(9, 9, 0)
    a.add_imm(10, 10, 1)
    a.b("naive_mae_loop")
    a.label("naive_mae_done")
    a.fmul_d(9, 9, 8)
    a.ldr_d_const(0, "c_1e12m")
    a.fcmp_d(9, 0)
    a.fcsel_d(9, 9, 0, COND_GT)         # d9 = naive_den

    a.ldr_x(23, FP, S_NWIN)
    a.add_imm(24, 23, 3)                # total models = n_win + 3
    a.ldr_x(25, FP, S_OUT)              # metrics base
    a.movz(26, 0)                       # m = 0 .. n_win + 2
    a.label("met_m_loop")
    a.cmp_reg(26, 24)
    a.b_cond(COND_CS, "met_done")

    # Select pred pointer in x27
    a.cmp_reg(26, 23)
    a.b_cond(COND_CS, "met_not_win")
    a.ldr_x(27, FP, S_FCWIN)
    a.mul(10, 26, 20)
    a.add_reg(27, 27, 10, shift_amt=3)
    a.b("met_have_pred")
    a.label("met_not_win")
    a.b_cond(COND_NE, "met_not_ens")
    a.ldr_x(27, FP, S_FCENS)
    a.b("met_have_pred")
    a.label("met_not_ens")
    a.add_imm(10, 23, 1)
    a.cmp_reg(26, 10)
    a.b_cond(COND_NE, "met_use_naive")
    a.ldr_x(27, FP, S_FCRIDGE)
    a.b("met_have_pred")
    a.label("met_use_naive")
    a.mov_reg(27, 22)

    a.label("met_have_pred")
    a.fmov_d_x(10, XZR)                 # mae
    a.fmov_d_x(11, XZR)                 # sq
    a.fmov_d_x(12, XZR)                 # smape
    a.ldr_d_const(13, "c_1e12m")
    a.ldr_d_const(14, "c_200")
    a.movz(10, 0)
    a.label("met_obs_loop")
    a.cmp_reg(10, 20)
    a.b_cond(COND_CS, "met_obs_done")
    a.ldr_d_reg(0, 21, 10)              # y
    a.ldr_d_reg(1, 27, 10)              # yh
    a.fsub_d(2, 0, 1)
    a.fabs_d(2, 2)                      # e = |y - yh|
    a.fadd_d(10, 10, 2)
    a.fmadd_d(11, 2, 2, 11)
    a.fabs_d(3, 0)
    a.fabs_d(4, 1)
    a.fadd_d(3, 3, 4)
    a.fcmp_d(3, 13)
    a.fcsel_d(3, 3, 13, COND_GT)
    a.fmul_d(4, 2, 14)
    a.fdiv_d(4, 4, 3)
    a.fadd_d(12, 12, 4)
    a.add_imm(10, 10, 1)
    a.b("met_obs_loop")
    a.label("met_obs_done")

    a.fmul_d(10, 10, 8)                 # MAE
    a.fmul_d(11, 11, 8)
    a.fsqrt_d(11, 11)                   # RMSE
    a.fmul_d(12, 12, 8)                 # sMAPE
    a.fdiv_d(15, 10, 9)                 # rMAE

    a.lsl_imm(10, 26, 2)
    a.add_reg(11, 25, 10, shift_amt=3)
    a.str_d(10, 11, 0)
    a.str_d(11, 11, 8)
    a.str_d(12, 11, 16)
    a.str_d(15, 11, 24)

    a.add_imm(26, 26, 1)
    a.b("met_m_loop")

    # ==================================================================
    # Step 9: Diebold-Mariano & Harvey-Leybourne-Newbold Tests
    # ==================================================================
    a.label("met_done")
    # Out offsets: dm_daily = out + (n_win + 3)*4*8
    a.ldr_x(9, FP, S_NWIN)
    a.add_imm(9, 9, 3)
    a.lsl_imm(9, 9, 2)
    a.ldr_x(25, FP, S_OUT)
    a.add_reg(25, 25, 9, shift_amt=3)   # x25 = dm_daily (4 doubles)
    # hln_daily = x25 + 32, dm_hourly = x25 + 64, hln_hourly = x25 + 64 + 96*8 = x25 + 832
    a.ldr_x(23, FP, S_FCENS)            # x23 = fc_ens
    a.ldr_x(24, FP, S_DMBUF)            # x24 = dm_buf
    a.ldr_x(9, FP, S_HDR)
    a.ldr_w(28, 9, 60)                  # x28 = nw_lags

    a.movz(26, 0)                       # c = 0..3
    a.label("dm_c_loop")
    a.cmp_imm(26, 4)
    a.b_cond(COND_CS, "solver_done")

    # B = (c < 2) ? Y_naive : fc_ridge
    a.cmp_imm(26, 2)
    a.b_cond(COND_CS, "dm_use_ridge")
    a.ldr_x(27, FP, S_YNAIVE)
    a.b("dm_have_b")
    a.label("dm_use_ridge")
    a.ldr_x(27, FP, S_FCRIDGE)
    a.label("dm_have_b")

    # Daily multivariate differential d_t = L(e_ens_t) - L(e_B_t)
    a.movz(9, 0)                        # ti = 0 .. n_test - 1
    a.label("dm_day_ti")
    a.cmp_reg(9, 19)
    a.b_cond(COND_CS, "dm_day_call")
    a.movz(10, 24)
    a.mul(10, 9, 10)                    # base idx = ti * 24
    a.fmov_d_x(0, XZR)                  # la
    a.fmov_d_x(1, XZR)                  # lb
    a.movz(11, 0)                       # h = 0..23
    a.label("dm_day_h")
    a.cmp_imm(11, 24)
    a.b_cond(COND_CS, "dm_day_store")
    a.add_reg(12, 10, 11)
    a.ldr_d_reg(2, 21, 12)              # y
    a.ldr_d_reg(3, 23, 12)              # ens
    a.ldr_d_reg(4, 27, 12)              # B
    a.fsub_d(3, 2, 3); a.fabs_d(3, 3)   # ea
    a.fsub_d(4, 2, 4); a.fabs_d(4, 4)   # eb
    a.movz(13, 1)
    a.and_reg(13, 26, 13)               # is_l2 = c & 1
    a.cbz(13, "dm_day_l1")
    a.fmul_d(3, 3, 3)
    a.fmul_d(4, 4, 4)
    a.label("dm_day_l1")
    a.fadd_d(0, 0, 3)
    a.fadd_d(1, 1, 4)
    a.add_imm(11, 11, 1)
    a.b("dm_day_h")
    a.label("dm_day_store")
    a.movz(13, 1)
    a.and_reg(13, 26, 13)
    a.cbz(13, "dm_day_diff")
    # Daily Euclidean L2 norm (Lago et al. 2021): sqrt(sum e_A^2) - sqrt(sum e_B^2)
    a.fsqrt_d(0, 0)
    a.fsqrt_d(1, 1)
    a.label("dm_day_diff")
    a.fsub_d(0, 0, 1)
    a.str_d_reg(0, 24, 9)
    a.add_imm(9, 9, 1)
    a.b("dm_day_ti")

    a.label("dm_day_call")
    a.mov_reg(0, 24)
    a.mov_reg(1, 19)
    a.mov_reg(2, 28)
    a.bl("fn_dm_hln")
    a.str_d_reg(0, 25, 26)              # dm_daily[c]
    a.add_imm(9, 25, 32)
    a.str_d_reg(1, 9, 26)               # hln_daily[c]

    # Per-hour DM & HLN (h = 0..23)
    a.movz(14, 0)                       # h
    a.label("dm_hr_loop")
    a.cmp_imm(14, 24)
    a.b_cond(COND_CS, "dm_c_next")
    a.movz(9, 0)                        # ti
    a.label("dm_hr_ti")
    a.cmp_reg(9, 19)
    a.b_cond(COND_CS, "dm_hr_call")
    a.movz(10, 24)
    a.mul(10, 9, 10)
    a.add_reg(12, 10, 14)
    a.ldr_d_reg(2, 21, 12)
    a.ldr_d_reg(3, 23, 12)
    a.ldr_d_reg(4, 27, 12)
    a.fsub_d(3, 2, 3); a.fabs_d(3, 3)
    a.fsub_d(4, 2, 4); a.fabs_d(4, 4)
    a.movz(13, 1)
    a.and_reg(13, 26, 13)
    a.cbz(13, "dm_hr_l1")
    a.fmul_d(3, 3, 3)
    a.fmul_d(4, 4, 4)
    a.label("dm_hr_l1")
    a.fsub_d(0, 3, 4)
    a.str_d_reg(0, 24, 9)
    a.add_imm(9, 9, 1)
    a.b("dm_hr_ti")

    a.label("dm_hr_call")
    a.mov_reg(0, 24)
    a.mov_reg(1, 19)
    a.mov_reg(2, 28)
    a.bl("fn_dm_hln")
    a.movz(9, 24)
    a.mul(9, 26, 9)
    a.add_reg(9, 9, 14)                 # c*24 + h
    a.add_imm(10, 25, 64)
    a.str_d_reg(0, 10, 9)               # dm_hourly[c*24 + h]
    a.add_imm(10, 25, 832)
    a.str_d_reg(1, 10, 9)               # hln_hourly[c*24 + h]
    a.add_imm(14, 14, 1)
    a.b("dm_hr_loop")

    a.label("dm_c_next")
    a.add_imm(26, 26, 1)
    a.b("dm_c_loop")

    a.label("solver_done")
    a.ldr_x(0, FP, S_CDUPD)
    a.ldr_x(1, FP, S_CONVFITS)
    a.ldp_d(14, 15, FP, 144)
    a.ldp_d(12, 13, FP, 128)
    a.ldp_d(10, 11, FP, 112)
    a.ldp_d(8, 9, FP, 96)
    a.ldp_x(27, 28, FP, 80)
    a.ldp_x(25, 26, FP, 64)
    a.ldp_x(23, 24, FP, 48)
    a.ldp_x(21, 22, FP, 32)
    a.ldp_x(19, 20, FP, 16)
    a.ldp_x(FP, LR, FP, 0)
    a.add_imm(SP, SP, FRAME)
    a.ret()


def emit_entry(a: Arm64Asm) -> None:
    """Emit _start: hardened CLI entry point with exact exit codes 0..9."""
    # Stack frame at _start:
    # Initial SP points to: [sp+0]=argc, [sp+8]=argv[0], [sp+16]=argv[1], [sp+24]=argv[2]
    # Allocate 512 bytes local frame (aligned 16B):
    # [FP +   0 .. 143]: in_stat (144 bytes)
    # [FP + 144 .. 287]: out_stat (144 bytes)
    # [FP + 288]: in_path
    # [FP + 296]: out_path
    # [FP + 304]: in_fd
    # [FP + 312]: out_fd
    # [FP + 320]: in_buf
    # [FP + 328]: in_size
    # [FP + 336]: out_buf
    # [FP + 344]: out_size
    # [FP + 352]: out_doubles
    # [FP + 360]: scratch_buf
    # [FP + 368]: scratch_size
    # [FP + 376]: t0
    # [FP + 384]: freq
    M_INSTAT = 0
    M_OUTSTAT = 144
    M_INPATH = 288
    M_OUTPATH = 296
    M_INFD = 304
    M_OUTFD = 312
    M_INBUF = 320
    M_INSIZE = 328
    M_OUTBUF = 336
    M_OUTSIZE = 344
    M_OUTDBL = 352
    M_SCRBUF = 360
    M_SCRSIZE = 368
    M_T0 = 376
    M_FREQ = 384

    a.align_code(16)
    a.label("_start")
    # dyld LC_MAIN entry ABI: x0 = argc, x1 = argv
    a.cmp_imm(0, 3)
    a.b_cond(COND_EQ, "argc_ok")
    a.movz(0, RC_USAGE)
    a.b("do_exit")

    a.label("argc_ok")
    a.ldr_x(19, 1, 8)           # argv[1] = in_path
    a.ldr_x(20, 1, 16)          # argv[2] = out_path
    a.sub_imm(SP, SP, 512)
    a.mov_sp(FP, SP)
    a.str_x(19, FP, M_INPATH)
    a.str_x(20, FP, M_OUTPATH)

    # open(in_path, O_RDONLY, 0)
    a.mov_reg(0, 19)
    a.movz(1, O_RDONLY)
    a.movz(2, 0)
    a.movz(16, SYS_OPEN)
    a.svc(0x80)
    a.b_cond(COND_CC, "in_open_ok")
    a.movz(0, RC_IN_IO)
    a.b("do_exit")

    a.label("in_open_ok")
    a.str_x(0, FP, M_INFD)

    # fstat64(in_fd, &in_stat)
    a.add_imm(1, FP, M_INSTAT)
    a.movz(16, SYS_FSTAT64)
    a.svc(0x80)
    a.b_cond(COND_CC, "in_stat_ok")
    a.movz(0, RC_IN_IO)
    a.b("do_exit")

    a.label("in_stat_ok")
    a.ldr_x(21, FP, M_INSTAT + STAT_OFF_SIZE)  # x21 = in_size (int64)
    a.cmp_imm(21, IN_HDR_SIZE)
    a.b_cond(COND_GE, "in_sz_ge_hdr")
    a.movz(0, RC_BAD_MAGIC)
    a.b("do_exit")

    a.label("in_sz_ge_hdr")
    a.ldr_x_const(9, "max_in_bytes")
    a.cmp_reg(21, 9)
    a.b_cond(COND_LS, "in_sz_ok")
    a.movz(0, RC_BAD_SIZE)
    a.b("do_exit")

    a.label("in_sz_ok")
    a.str_x(21, FP, M_INSIZE)

    # Private input copy: mmap(NULL, in_size, PROT_RW, MAP_PRIV_ANON, -1, 0)
    a.movz(0, 0)
    a.mov_reg(1, 21)
    a.movz(2, PROT_RW)
    a.movz(3, MAP_PRIV_ANON)
    a.movn(4, 0)                # fd = -1
    a.movz(5, 0)                # offset = 0
    a.movz(16, SYS_MMAP)
    a.svc(0x80)
    a.b_cond(COND_CC, "in_mmap_ok")
    a.movz(0, RC_IN_IO)
    a.b("do_exit")

    a.label("in_mmap_ok")
    a.str_x(0, FP, M_INBUF)
    a.mov_reg(22, 0)            # x22 = in_buf

    # read_all(in_fd, in_buf, in_size)
    a.ldr_x(0, FP, M_INFD)
    a.mov_reg(1, 22)
    a.mov_reg(2, 21)
    a.bl("fn_read_all")
    a.cbz(0, "in_read_ok")
    a.movz(0, RC_IN_IO)
    a.b("do_exit")

    # Validate header magic, dims, domain, exact file size
    a.label("in_read_ok")
    a.ldr_x(9, 22, 0)
    a.ldr_x_const(10, "in_magic")
    a.cmp_reg(9, 10)
    a.b_cond(COND_EQ, "hdr_magic_ok")
    a.movz(0, RC_BAD_MAGIC)
    a.b("do_exit")

    a.label("hdr_magic_ok")
    # T in [16, 4096]
    a.ldr_w(9, 22, 8)
    a.cmp_imm(9, 16)
    a.b_cond(COND_CC, "bad_dims")
    a.movz(10, 4096)
    a.cmp_reg(9, 10)
    a.b_cond(COND_HI, "bad_dims")
    # H == 24
    a.ldr_w(10, 22, 12)
    a.cmp_imm(10, 24)
    a.b_cond(COND_NE, "bad_dims")
    # P in [1, 512]
    a.ldr_w(11, 22, 16)
    a.cmp_imm(11, 1)
    a.b_cond(COND_CC, "bad_dims")
    a.cmp_imm(11, 512)
    a.b_cond(COND_HI, "bad_dims")
    # n_win in [1, 4]
    a.ldr_w(12, 22, 20)
    a.cmp_imm(12, 1)
    a.b_cond(COND_CC, "bad_dims")
    a.cmp_imm(12, 4)
    a.b_cond(COND_HI, "bad_dims")
    # t_start < T
    a.ldr_w(13, 22, 40)
    a.cmp_reg(13, 9)
    a.b_cond(COND_CS, "bad_dims")
    # n_test >= 2 && n_test <= T - t_start
    a.ldr_w(14, 22, 44)
    a.cmp_imm(14, 2)
    a.b_cond(COND_CC, "bad_dims")
    a.sub_reg(15, 9, 13)
    a.cmp_reg(14, 15)
    a.b_cond(COND_HI, "bad_dims")
    # win[w] in [14, t_start] for w = 0 .. n_win - 1
    a.movz(15, 0)
    a.add_imm(16, 22, 24)
    a.label("val_win_loop")
    a.cmp_reg(15, 12)
    a.b_cond(COND_CS, "val_win_ok")
    a.ldr_w_reg(17, 16, 15)
    a.cmp_imm(17, 14)
    a.b_cond(COND_CC, "bad_dims")
    a.cmp_reg(17, 13)
    a.b_cond(COND_HI, "bad_dims")
    a.add_imm(15, 15, 1)
    a.b("val_win_loop")
    a.label("val_win_ok")
    # n_lam in [2, 100]
    a.ldr_w(15, 22, 48)
    a.cmp_imm(15, 2)
    a.b_cond(COND_CC, "bad_dims")
    a.cmp_imm(15, 100)
    a.b_cond(COND_HI, "bad_dims")
    # max_iter in [1, 2000]
    a.ldr_w(15, 22, 52)
    a.cmp_imm(15, 1)
    a.b_cond(COND_CC, "bad_dims")
    a.movz(16, 2000)
    a.cmp_reg(15, 16)
    a.b_cond(COND_HI, "bad_dims")
    # criterion <= 1
    a.ldr_w(15, 22, 56)
    a.cmp_imm(15, 1)
    a.b_cond(COND_HI, "bad_dims")
    # nw_lags <= 20 && nw_lags < n_test
    a.ldr_w(15, 22, 60)
    a.cmp_imm(15, 20)
    a.b_cond(COND_HI, "bad_dims")
    a.cmp_reg(15, 14)
    a.b_cond(COND_CS, "bad_dims")

    # Validate 4 float header params finite & in domain
    a.add_imm(0, 22, 64)
    a.movz(1, 4)
    a.bl("fn_check_finite_buf")
    a.cbz(0, "bad_dims")

    a.ldr_d_const(1, "c_one")
    # lambda_ratio in (0, 1)
    a.ldr_d(0, 22, 64)
    a.fcmp_d_zero(0); a.b_cond(COND_LE, "bad_dims")
    a.fcmp_d(0, 1);   a.b_cond(COND_GE, "bad_dims")
    # cd_tol > 0
    a.ldr_d(0, 22, 72)
    a.fcmp_d_zero(0); a.b_cond(COND_LE, "bad_dims")
    # ridge_alpha > 0
    a.ldr_d(0, 22, 80)
    a.fcmp_d_zero(0); a.b_cond(COND_LE, "bad_dims")
    # df_cap_frac in (0, 1)
    a.ldr_d(0, 22, 88)
    a.fcmp_d_zero(0); a.b_cond(COND_LE, "bad_dims")
    a.fcmp_d(0, 1);   a.b_cond(COND_GE, "bad_dims")

    # Exact expected byte size: 96 + (T*P + T*24 + n_test*24) * 8
    a.ldr_w(9, 22, 8)           # T
    a.ldr_w(10, 22, 12)         # H=24
    a.ldr_w(11, 22, 16)         # P
    a.ldr_w(14, 22, 44)         # n_test
    a.mul(15, 9, 11)            # T * P
    a.madd(15, 9, 10, 15)       # + T * H
    a.madd(15, 14, 10, 15)      # + n_test * H = total input doubles
    a.lsl_imm(16, 15, 3)
    a.add_imm(16, 16, IN_HDR_SIZE)
    a.cmp_reg(21, 16)
    a.b_cond(COND_EQ, "in_size_exact")
    a.movz(0, RC_BAD_SIZE)
    a.b("do_exit")

    a.label("bad_dims")
    a.movz(0, RC_BAD_DIMS)
    a.b("do_exit")

    # Input finiteness guard across ALL input doubles
    a.label("in_size_exact")
    a.add_imm(0, 22, IN_HDR_SIZE)
    a.mov_reg(1, 15)
    a.bl("fn_check_finite_buf")
    a.cbnz(0, "in_fin_ok")
    a.movz(0, RC_IN_NONFINITE)
    a.b("do_exit")

    # TOCTOU-free aliasing guard: open(out_path, O_WRONLY|O_CREAT, 0644) NO O_TRUNC!
    a.label("in_fin_ok")
    a.ldr_x(0, FP, M_OUTPATH)
    a.movz(1, O_WRONLY_CREAT)
    a.movz(2, 0o644)
    a.movz(16, SYS_OPEN)
    a.svc(0x80)
    a.b_cond(COND_CC, "out_open_ok")
    a.movz(0, RC_OUT_IO)
    a.b("do_exit")

    a.label("out_open_ok")
    a.str_x(0, FP, M_OUTFD)

    # fstat64(out_fd, &out_stat) fail-closed
    a.add_imm(1, FP, M_OUTSTAT)
    a.movz(16, SYS_FSTAT64)
    a.svc(0x80)
    a.b_cond(COND_CC, "out_stat_ok")
    a.movz(0, RC_OUT_IO)
    a.b("do_exit")

    a.label("out_stat_ok")
    a.ldr_w(9, FP, M_INSTAT + STAT_OFF_DEV)
    a.ldr_w(10, FP, M_OUTSTAT + STAT_OFF_DEV)
    a.cmp_reg(9, 10)
    a.b_cond(COND_NE, "alias_ok")
    a.ldr_x(9, FP, M_INSTAT + STAT_OFF_INO)
    a.ldr_x(10, FP, M_OUTSTAT + STAT_OFF_INO)
    a.cmp_reg(9, 10)
    a.b_cond(COND_NE, "alias_ok")
    # Alias detected! Close both without truncating and exit RC_ALIAS!
    a.ldr_x(0, FP, M_OUTFD); a.movz(16, SYS_CLOSE); a.svc(0x80)
    a.ldr_x(0, FP, M_INFD);  a.movz(16, SYS_CLOSE); a.svc(0x80)
    a.movz(0, RC_ALIAS)
    a.b("do_exit")

    a.label("alias_ok")
    # Close in_fd and check rc
    a.ldr_x(0, FP, M_INFD)
    a.movz(16, SYS_CLOSE)
    a.svc(0x80)
    a.b_cond(COND_CC, "in_close_ok")
    a.movz(0, RC_IN_IO)
    a.b("do_exit")

    # Compute out_doubles and allocate/pre-touch output + scratch buffers BEFORE timer
    a.label("in_close_ok")
    a.ldr_w(9, 22, 20)          # n_win
    a.ldr_w(10, 22, 44)         # n_test
    a.add_imm(11, 9, 3)
    a.lsl_imm(11, 11, 2)        # (n_win + 3) * 4
    a.add_imm(11, 11, 200)      # + 8 + 192
    a.movz(12, 3)
    a.mul(12, 12, 9)
    a.add_imm(12, 12, 2)        # 3*n_win + 2
    a.mul(12, 12, 10)           # * n_test
    a.movz(13, 24)
    a.madd(11, 12, 13, 11)      # x11 = out_doubles
    a.str_x(11, FP, M_OUTDBL)
    a.lsl_imm(12, 11, 3)
    a.add_imm(12, 12, OUT_HDR_SIZE)
    a.str_x(12, FP, M_OUTSIZE)

    a.movz(0, 0)
    a.mov_reg(1, 12)
    a.movz(2, PROT_RW)
    a.movz(3, MAP_PRIV_ANON)
    a.movn(4, 0)
    a.movz(5, 0)
    a.movz(16, SYS_MMAP)
    a.svc(0x80)
    a.b_cond(COND_CC, "out_mmap_ok")
    a.movz(0, RC_OUT_IO)
    a.b("do_exit")

    a.label("out_mmap_ok")
    a.str_x(0, FP, M_OUTBUF)
    # Pre-touch output buffer (zero)
    a.ldr_x(1, FP, M_OUTSIZE)
    a.bl("fn_zero_mem")

    # Compute scratch_size & allocate + pre-touch
    a.ldr_w(9, 22, 16)          # P
    a.add_imm(9, 9, 7)
    a.movz(10, 7)
    a.bic_reg(9, 9, 10)         # P_pad
    a.ldr_w(10, 22, 20)         # n_win
    a.movz(11, 0)               # max_w
    a.movz(12, 0)               # w
    a.add_imm(13, 22, 24)
    a.label("scr_mw_loop")
    a.cmp_reg(12, 10)
    a.b_cond(COND_CS, "scr_mw_done")
    a.ldr_w_reg(14, 13, 12)
    a.cmp_reg(14, 11)
    a.b_cond(COND_CC, "scr_mw_skip")
    a.mov_reg(11, 14)
    a.label("scr_mw_skip")
    a.add_imm(12, 12, 1)
    a.b("scr_mw_loop")
    a.label("scr_mw_done")
    a.add_imm(11, 11, 3)
    a.movz(12, 3)
    a.bic_reg(11, 11, 12)       # W_pad_max

    a.mul(12, 9, 11)            # P_pad * W_pad_max
    a.movz(13, 24)
    a.madd(12, 13, 11, 12)      # + 24 * W_pad_max
    a.mul(14, 9, 9)
    a.movz(15, 3)
    a.madd(12, 14, 15, 12)      # + 3 * P_pad^2 (G, Lchol, G_act)
    a.madd(12, 13, 9, 12)       # + 24 * P_pad
    a.movz(14, 11)
    a.madd(12, 14, 9, 12)       # + 11 * P_pad
    a.ldr_w(14, 22, 44)         # n_test
    a.add_reg(12, 12, 14)
    a.add_imm(12, 12, 128)
    a.lsl_imm(12, 12, 3)
    a.add_imm(12, 12, 1, shift12=1)  # + 4096 bytes (mult of 8)
    a.str_x(12, FP, M_SCRSIZE)

    a.movz(0, 0)
    a.mov_reg(1, 12)
    a.movz(2, PROT_RW)
    a.movz(3, MAP_PRIV_ANON)
    a.movn(4, 0)
    a.movz(5, 0)
    a.movz(16, SYS_MMAP)
    a.svc(0x80)
    a.b_cond(COND_CC, "scr_mmap_ok")
    a.movz(0, RC_OUT_IO)
    a.b("do_exit")

    a.label("scr_mmap_ok")
    a.str_x(0, FP, M_SCRBUF)
    a.ldr_x(1, FP, M_SCRSIZE)
    a.bl("fn_zero_mem")

    # Set up solver arguments & time ONLY the compute kernel with CNTVCT_EL0
    a.mrs_cntfrq(9)
    a.str_x(9, FP, M_FREQ)

    a.mov_reg(0, 22)                        # hdr
    a.add_imm(1, 22, IN_HDR_SIZE)           # X_all
    a.ldr_w(9, 22, 8)                       # T
    a.ldr_w(10, 22, 16)                     # P
    a.mul(11, 9, 10)
    a.add_reg(2, 1, 11, shift_amt=3)        # Y_all
    a.movz(10, 24)
    a.mul(11, 9, 10)
    a.add_reg(3, 2, 11, shift_amt=3)        # Y_naive
    a.ldr_x(4, FP, M_OUTBUF)
    a.add_imm(4, 4, OUT_HDR_SIZE)           # out_data
    a.ldr_x(5, FP, M_SCRBUF)                # scratch

    a.isb()
    a.mrs_cntvct(9)
    a.str_x(9, FP, M_T0)
    a.bl("fn_solve_epflear")
    a.mov_reg(23, 0)                        # x23 = total_cd_updates
    a.mov_reg(27, 1)                        # x27 = converged_fits
    a.isb()
    a.mrs_cntvct(10)
    a.ldr_x(9, FP, M_T0)
    a.sub_reg(24, 10, 9)                    # x24 = ticks
    a.ldr_x(25, FP, M_FREQ)                 # x25 = freq
    a.ucvtf_d_x(0, 24)
    a.ucvtf_d_x(1, 25)
    a.fdiv_d(8, 0, 1)                       # d8 = elapsed_sec

    # Post-compute output finiteness guard: check elapsed_sec AND every output double!
    a.fmov_x_d(9, 8)
    a.ldr_x_const(10, "exp_mask")
    a.and_reg(9, 9, 10)
    a.cmp_reg(9, 10)
    a.b_cond(COND_EQ, "out_nonfinite")

    a.ldr_x(0, FP, M_OUTBUF)
    a.add_imm(0, 0, OUT_HDR_SIZE)
    a.ldr_x(1, FP, M_OUTDBL)
    a.bl("fn_check_finite_buf")
    a.cbnz(0, "out_fin_ok")

    a.label("out_nonfinite")
    a.ldr_x(0, FP, M_OUTFD); a.movz(16, SYS_CLOSE); a.svc(0x80)
    a.movz(0, RC_OUT_NONFINITE)
    a.b("do_exit")

    # Populate 64-byte EpflOutHeader
    a.label("out_fin_ok")
    a.ldr_x(26, FP, M_OUTBUF)
    a.ldr_x_const(9, "out_magic"); a.str_x(9, 26, 0)
    a.ldr_w(9, 22, 44);            a.str_w(9, 26, 8)   # n_test
    a.ldr_w(9, 22, 12);            a.str_w(9, 26, 12)  # H
    a.ldr_w(9, 22, 20);            a.str_w(9, 26, 16)  # n_win
    a.str_w(27, 26, 20)                                # converged_fits
    a.str_x(24, 26, 24)                                # ticks
    a.str_x(25, 26, 32)                                # freq
    a.str_x(23, 26, 40)                                # cd_updates
    a.str_d(8, 26, 48)                                 # elapsed_sec
    a.movz(9, 1);                  a.str_x(9, 26, 56)  # flags = 1

    # ONLY NOW: ftruncate(out_fd, 0) -> write_all -> close(out_fd) checking every rc!
    a.ldr_x(0, FP, M_OUTFD)
    a.movz(1, 0)
    a.movz(16, SYS_FTRUNCATE)
    a.svc(0x80)
    a.b_cond(COND_CC, "trunc_ok")
    a.movz(0, RC_OUT_IO)
    a.b("do_exit")

    a.label("trunc_ok")
    a.ldr_x(0, FP, M_OUTFD)
    a.mov_reg(1, 26)
    a.ldr_x(2, FP, M_OUTSIZE)
    a.bl("fn_write_all")
    a.cbz(0, "out_write_ok")
    a.movz(0, RC_OUT_IO)
    a.b("do_exit")

    a.label("out_write_ok")
    a.ldr_x(0, FP, M_OUTFD)
    a.movz(16, SYS_CLOSE)
    a.svc(0x80)
    a.b_cond(COND_CC, "out_close_ok")
    a.movz(0, RC_OUT_IO)
    a.b("do_exit")

    a.label("out_close_ok")
    a.movz(0, RC_OK)

    a.label("do_exit")
    a.movz(16, SYS_EXIT)
    a.svc(0x80)


def build_macho_arm64(text_bytes: bytes, const_bytes: bytes, entry_offset_in_text: int) -> bytes:
    """Wrap raw ARM64 __text and __const into a minimal macOS ARM64 Mach-O binary.

    Uses LC_LOAD_DYLINKER (/usr/lib/dyld) + LC_MAIN + LC_BUILD_VERSION with ZERO
    LC_LOAD_DYLIB entries (otool -L empty, nm -u empty, zero libc/libm imports).
    """
    PAGE = 0x4000
    VM_BASE = 0x100000000

    # Load commands:
    # 1. LC_SEGMENT_64 __PAGEZERO (72)
    # 2. LC_SEGMENT_64 __TEXT + 2 sections (__text, __const) (72 + 80*2 = 232)
    # 3. LC_SEGMENT_64 __LINKEDIT (72)
    # 4. LC_SYMTAB (24) - empty symtab so `nm -u` returns rc=0 with empty stdout
    # 5. LC_DYSYMTAB (80) - empty
    # 6. LC_LOAD_DYLINKER (/usr/lib/dyld) (32)
    # 7. LC_BUILD_VERSION (24) - macOS 14.0
    # 8. LC_MAIN (24) - entry offset relative to __TEXT
    hdr_size = 32
    dylinker_path = b"/usr/lib/dyld\x00"
    dylinker_size = (12 + len(dylinker_path) + 7) & ~7  # 32 bytes
    cmds_size = 72 + 232 + 72 + 24 + 80 + dylinker_size + 24 + 24
    text_file_off = 0x400  # Leave generous headroom for codesign's LC_CODE_SIGNATURE
    assert text_file_off >= hdr_size + cmds_size + 64
    const_file_off = (text_file_off + len(text_bytes) + 15) & ~15
    payload_end = const_file_off + len(const_bytes)
    text_seg_size = (payload_end + PAGE - 1) & ~(PAGE - 1)

    if text_seg_size > 49152:
        raise RuntimeError(f"__TEXT segment {text_seg_size} B exceeds budget (keep <= 48 KB for <= 64 KB signed)")

    # Mach-O header (32 bytes): MH_NOUNDEFS | MH_DYLDLINK | MH_TWOLEVEL | MH_PIE
    mach_hdr = struct.pack(
        "<IIIIIIII",
        0xFEEDFACF,  # MH_MAGIC_64
        0x0100000C,  # CPU_TYPE_ARM64
        0,           # CPU_SUBTYPE_ARM64_ALL
        2,           # MH_EXECUTE
        8,           # ncmds
        cmds_size,   # sizeofcmds
        0x00200085,  # MH_NOUNDEFS | MH_DYLDLINK | MH_TWOLEVEL | MH_PIE
        0,
    )

    # 1. __PAGEZERO
    lc_pagezero = struct.pack(
        "<II16sQQQQIIII",
        0x19, 72, b"__PAGEZERO".ljust(16, b"\x00"),
        0, VM_BASE, 0, 0, 0, 0, 0, 0,
    )

    # 2. __TEXT + __text + __const
    lc_text_seg = struct.pack(
        "<II16sQQQQIIII",
        0x19, 232, b"__TEXT".ljust(16, b"\x00"),
        VM_BASE, text_seg_size, 0, text_seg_size,
        5, 5, 2, 0,
    )
    sect_text = struct.pack(
        "<16s16sQQIIIIIIII",
        b"__text".ljust(16, b"\x00"),
        b"__TEXT".ljust(16, b"\x00"),
        VM_BASE + text_file_off,
        len(text_bytes),
        text_file_off,
        4,           # align 2^4 = 16
        0, 0,
        0x80000400,  # S_ATTR_PURE_INSTRUCTIONS | S_ATTR_SOME_INSTRUCTIONS
        0, 0, 0,
    )
    sect_const = struct.pack(
        "<16s16sQQIIIIIIII",
        b"__const".ljust(16, b"\x00"),
        b"__TEXT".ljust(16, b"\x00"),
        VM_BASE + const_file_off,
        len(const_bytes),
        const_file_off,
        4,
        0, 0,
        0,
        0, 0, 0,
    )

    # 3. __LINKEDIT (for ad-hoc codesign)
    lc_linkedit = struct.pack(
        "<II16sQQQQIIII",
        0x19, 72, b"__LINKEDIT".ljust(16, b"\x00"),
        VM_BASE + text_seg_size, PAGE, text_seg_size, 0,
        1, 1, 0, 0,
    )

    # 4. LC_SYMTAB (empty)
    lc_symtab = struct.pack("<IIIIII", 0x02, 24, 0, 0, 0, 0)

    # 5. LC_DYSYMTAB (empty)
    lc_dysymtab = struct.pack("<20I", 0x0B, 80, *([0] * 18))

    # 6. LC_LOAD_DYLINKER (/usr/lib/dyld)
    lc_dylinker = struct.pack("<III", 0x0E, dylinker_size, 12) + dylinker_path.ljust(dylinker_size - 12, b"\x00")

    # 7. LC_BUILD_VERSION (PLATFORM_MACOS=1, minos=14.0.0, sdk=14.0.0, ntools=0)
    lc_build_ver = struct.pack("<IIIIII", 0x32, 24, 1, 0x000E0000, 0x000E0000, 0)

    # 8. LC_MAIN (entryoff relative to __TEXT file offset 0, stacksize=0)
    lc_main = struct.pack("<IIQQ", 0x80000028, 24, text_file_off + entry_offset_in_text, 0)

    header_blob = (
        mach_hdr + lc_pagezero + lc_text_seg + sect_text + sect_const
        + lc_linkedit + lc_symtab + lc_dysymtab + lc_dylinker + lc_build_ver + lc_main
    )
    assert len(header_blob) == hdr_size + cmds_size

    out = bytearray(text_seg_size)
    out[: len(header_blob)] = header_blob
    out[text_file_off : text_file_off + len(text_bytes)] = text_bytes
    out[const_file_off : const_file_off + len(const_bytes)] = const_bytes
    return bytes(out)


def main() -> int:
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("dist/epflear_arm64")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    a = Arm64Asm()
    emit_constants(a)
    emit_helpers(a)
    emit_neon_kernels(a)
    emit_solver(a)
    emit_entry(a)
    text_bytes, const_bytes = a.finalize()
    entry_off = a.labels["_start"] * 4

    macho = build_macho_arm64(text_bytes, const_bytes, entry_off)
    out_path.write_bytes(macho)
    os.chmod(out_path, 0o755)

    # Ad-hoc codesign for Apple Silicon execution
    subprocess.run(["codesign", "-f", "-s", "-", str(out_path)], check=True)
    final_size = out_path.stat().st_size
    print(
        f"Emitted {out_path} ({final_size} B, text={len(text_bytes)} B, "
        f"const={len(const_bytes)} B, insns={len(text_bytes) // 4})"
    )
    if final_size > 65536:
        print(f"FAIL: binary size {final_size} > 65536 B", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
