#!/usr/bin/env python3
"""Fetch, build, and verify real NYISO 2024-2025 day-ahead electricity market data.

Primary Public Sources (NYISO Market Information System, mis.nyiso.com):
  1. Day-Ahead Market Zonal LBMP (`damlbmp_zone_csv.zip`), zone N.Y.C. (PTID 61761)
  2. ISO Load Forecast (`isolf_csv.zip`): for each delivery day d, reads the archived
     member named `(d-1)isolf.csv` for zones N.Y.C. and NYISO (NYCA system total).
     Vintage note: in the archived ZIPs, 727/731 selected members carry modification
     timestamps on day d-2 (07:00-09:00), while 4 selected members (delivery days
     2024-03-26, 2024-04-28, 2025-02-07, 2025-05-09; 5 across all 25 archives
     including 20231227isolf.csv) are stamped 6-24 seconds after 05:00 on d-1.
     NYISO's operating timeline closes DAM bids at 05:00 and publishes official
     load forecasts at 08:00; archived ZIP timestamps cannot independently certify
     historical public release times.

DST Normalization (explicitly flagged in panel & manifest):
  - Spring-forward 23-hour days (2024-03-10, 2025-03-09): missing hour 02:00 is
    linearly interpolated as 0.5 * (hour 01:00 + hour 03:00), flagged `spring_interp`.
  - Fall-back 25-hour days (2024-11-03, 2025-11-02): duplicate hour 01:00 (EDT/EST)
    is averaged as 0.5 * (first 01:00 + second 01:00), flagged `fall_avg`.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import io
import json
import math
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PANEL_PATH = DATA_DIR / "nyiso_nyc_panel_2024_2025.csv"
MANIFEST_PATH = DATA_DIR / "manifest.json"

NYISO_BASE = "https://mis.nyiso.com/public/csv"
START_DATE = dt.date(2024, 1, 1)
END_DATE = dt.date(2025, 12, 31)
TARGET_ZONE = "N.Y.C."
TARGET_PTID = "61761"


def expected_raw_specs() -> list[tuple[str, str]]:
    """Return ordered list of (filename, url) for all 49 raw monthly NYISO ZIPs."""
    specs: list[tuple[str, str]] = []
    # December 2023 isolf is needed so 2024-01-01 uses the true day-ahead forecast from 2023-12-31.
    specs.append((
        "20231201isolf_csv.zip",
        f"{NYISO_BASE}/isolf/20231201isolf_csv.zip",
    ))
    for year in (2024, 2025):
        for month in range(1, 13):
            ym = f"{year:04d}{month:02d}01"
            specs.append((
                f"{ym}damlbmp_zone_csv.zip",
                f"{NYISO_BASE}/damlbmp/{ym}damlbmp_zone_csv.zip",
            ))
            specs.append((
                f"{ym}isolf_csv.zip",
                f"{NYISO_BASE}/isolf/{ym}isolf_csv.zip",
            ))
    specs.sort(key=lambda item: item[0])
    return specs


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def download_one(filename: str, url: str, dest: Path, refresh: bool) -> tuple[str, int]:
    if dest.exists() and not refresh:
        return filename, dest.stat().st_size
    tmp = dest.with_suffix(".zip.tmp")
    if shutil.which("curl"):
        subprocess.run(
            ["curl", "-fsSL", "--retry", "3", "--retry-delay", "1", "-o", str(tmp), url],
            check=True,
        )
    else:
        with urllib.request.urlopen(url, timeout=60) as resp:
            tmp.write_bytes(resp.read())
    # Validate ZIP integrity before moving into place
    with zipfile.ZipFile(tmp, "r") as zf:
        if not zf.namelist():
            raise RuntimeError(f"Empty ZIP archive downloaded from {url}")
    tmp.replace(dest)
    return filename, dest.stat().st_size


def normalize_day_24h(
    day: dt.date,
    hour_buckets: dict[int, list[tuple[float, ...]]],
    n_fields: int,
    series_label: str,
) -> tuple[list[tuple[float, ...]], list[str], dict[str, int]]:
    """Normalize a calendar day's hourly observations to exact 24 hours (0..23)."""
    total_obs = sum(len(v) for v in hour_buckets.values())
    flags = ["normal"] * 24
    counts = {"spring_interp": 0, "fall_avg": 0}
    out: list[tuple[float, ...]] = [tuple(math.nan for _ in range(n_fields)) for _ in range(24)]

    if total_obs == 24 and all(len(hour_buckets.get(h, [])) == 1 for h in range(24)):
        for h in range(24):
            out[h] = hour_buckets[h][0]
        return out, flags, counts

    if total_obs == 23 and 2 not in hour_buckets and all(
        len(hour_buckets.get(h, [])) == 1 for h in range(24) if h != 2
    ):
        for h in range(24):
            if h == 2:
                v1 = hour_buckets[1][0]
                v3 = hour_buckets[3][0]
                out[h] = tuple(0.5 * (v1[k] + v3[k]) for k in range(n_fields))
                flags[h] = "spring_interp"
                counts["spring_interp"] += 1
            else:
                out[h] = hour_buckets[h][0]
        return out, flags, counts

    if total_obs == 25 and len(hour_buckets.get(1, [])) == 2 and all(
        len(hour_buckets.get(h, [])) == 1 for h in range(24) if h != 1
    ):
        for h in range(24):
            if h == 1:
                a, b = hour_buckets[1][0], hour_buckets[1][1]
                out[h] = tuple(0.5 * (a[k] + b[k]) for k in range(n_fields))
                flags[h] = "fall_avg"
                counts["fall_avg"] += 1
            else:
                out[h] = hour_buckets[h][0]
        return out, flags, counts

    raise ValueError(
        f"Unexpected hourly structure for {series_label} on {day.isoformat()}: "
        f"total_obs={total_obs}, hours={sorted((h, len(v)) for h, v in hour_buckets.items())}"
    )


def parse_damlbmp_for_month(zip_path: Path) -> dict[dt.date, dict[int, list[tuple[float, float, float]]]]:
    by_day: dict[dt.date, dict[int, list[tuple[float, float, float]]]] = {}
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in sorted(zf.namelist()):
            if not member.endswith(".csv"):
                continue
            text = zf.read(member).decode("utf-8-sig")
            reader = csv.DictReader(io.StringIO(text))
            for row in reader:
                if row["Name"].strip() != TARGET_ZONE:
                    continue
                if row["PTID"].strip() != TARGET_PTID:
                    raise ValueError(f"PTID mismatch in {member}: {row['PTID']}")
                ts = dt.datetime.strptime(row["Time Stamp"].strip(), "%m/%d/%Y %H:%M")
                day = ts.date()
                hour = ts.hour
                vals = (
                    float(row["LBMP ($/MWHr)"]),
                    float(row["Marginal Cost Losses ($/MWHr)"]),
                    float(row["Marginal Cost Congestion ($/MWHr)"]),
                )
                if not all(math.isfinite(x) for x in vals):
                    raise ValueError(f"Non-finite LBMP in {member} at {ts}")
                by_day.setdefault(day, {}).setdefault(hour, []).append(vals)
    return by_day


def parse_isolf_index() -> dict[dt.date, dict[int, list[tuple[float, float]]]]:
    """Load archived load forecasts for each delivery day d from member `(d-1)isolf.csv`.

    Note: filename date (d-1) indexes the archived member; ZIP member modification
    timestamps are predominantly on d-2 (727/731 selected days, 07:00-09:00) with
    4 selected members stamped 6-24s after 05:00 on d-1.
    """
    # Map filename_date -> (zip_path, member_name)
    issue_map: dict[dt.date, tuple[Path, str]] = {}
    for zip_path in sorted(RAW_DIR.glob("*isolf_csv.zip")):
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.namelist():
                if member.endswith("isolf.csv") and len(member) >= 17:
                    ymd = member[:8]
                    if ymd.isdigit():
                        issue_date = dt.date(int(ymd[:4]), int(ymd[4:6]), int(ymd[6:8]))
                        issue_map[issue_date] = (zip_path, member)

    by_delivery_day: dict[dt.date, dict[int, list[tuple[float, float]]]] = {}
    cur = START_DATE
    while cur <= END_DATE:
        file_date = cur - dt.timedelta(days=1)
        if file_date not in issue_map:
            raise ValueError(f"Missing archived isolf file for filename_date={file_date.isoformat()}")
        zip_path, member = issue_map[file_date]
        target_prefix = cur.strftime("%m/%d/%Y")
        buckets: dict[int, list[tuple[float, float]]] = {}
        with zipfile.ZipFile(zip_path, "r") as zf:
            text = zf.read(member).decode("utf-8-sig")
            reader = csv.DictReader(io.StringIO(text))
            for row in reader:
                ts_str = row["Time Stamp"].strip()
                if not ts_str.startswith(target_prefix):
                    continue
                ts = dt.datetime.strptime(ts_str, "%m/%d/%Y %H:%M")
                if ts.date() != cur:
                    continue
                nyc_load = float(row["N.Y.C."])
                nyca_load = float(row["NYISO"])
                if not (math.isfinite(nyc_load) and math.isfinite(nyca_load)):
                    raise ValueError(f"Non-finite load forecast in {member} at {ts_str}")
                buckets.setdefault(ts.hour, []).append((nyc_load, nyca_load))
        by_delivery_day[cur] = buckets
        cur += dt.timedelta(days=1)
    return by_delivery_day


def build_panel() -> dict[str, object]:
    damlbmp_all: dict[dt.date, dict[int, list[tuple[float, float, float]]]] = {}
    for zip_path in sorted(RAW_DIR.glob("*damlbmp_zone_csv.zip")):
        month_data = parse_damlbmp_for_month(zip_path)
        for day, buckets in month_data.items():
            damlbmp_all[day] = buckets

    isolf_all = parse_isolf_index()

    n_days = (END_DATE - START_DATE).days + 1
    spring_days: list[str] = []
    fall_days: list[str] = []
    rows_out: list[list[str]] = []

    cur = START_DATE
    while cur <= END_DATE:
        if cur not in damlbmp_all:
            raise ValueError(f"Missing damlbmp data for {cur.isoformat()}")
        lbmp_24, lbmp_flags, lbmp_counts = normalize_day_24h(cur, damlbmp_all[cur], 3, "damlbmp")
        load_24, load_flags, _load_counts = normalize_day_24h(cur, isolf_all[cur], 2, "isolf")
        if lbmp_flags != load_flags:
            raise ValueError(f"DST flag mismatch between damlbmp and isolf on {cur.isoformat()}")
        if lbmp_counts["spring_interp"] > 0:
            spring_days.append(cur.isoformat())
        if lbmp_counts["fall_avg"] > 0:
            fall_days.append(cur.isoformat())
        dow = cur.weekday()  # 0=Mon .. 6=Sun
        for h in range(24):
            lbmp, losses, congestion = lbmp_24[h]
            nyc_load, nyca_load = load_24[h]
            rows_out.append([
                cur.isoformat(),
                str(h),
                str(dow),
                f"{lbmp:.4f}",
                f"{losses:.4f}",
                f"{congestion:.4f}",
                f"{nyc_load:.2f}",
                f"{nyca_load:.2f}",
                lbmp_flags[h],
            ])
        cur += dt.timedelta(days=1)

    header = [
        "date",
        "hour",
        "day_of_week",
        "nyc_lbmp_usd_mwh",
        "nyc_losses_usd_mwh",
        "nyc_congestion_usd_mwh",
        "nyc_load_fcst_mw",
        "nyca_load_fcst_mw",
        "dst_flag",
    ]
    tmp_panel = PANEL_PATH.with_suffix(".csv.tmp")
    with tmp_panel.open("w", encoding="utf-8", newline="\n") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows_out)
    tmp_panel.replace(PANEL_PATH)

    return {
        "n_days": n_days,
        "n_rows": len(rows_out),
        "start_date": START_DATE.isoformat(),
        "end_date": END_DATE.isoformat(),
        "spring_forward_days_interpolated_h02": spring_days,
        "fall_back_days_averaged_h01": fall_days,
    }


def write_manifest(panel_meta: dict[str, object]) -> None:
    specs = dict(expected_raw_specs())
    files: dict[str, dict[str, object]] = {}

    for fname in sorted(specs):
        fpath = RAW_DIR / fname
        rel = f"raw/{fname}"
        files[rel] = {
            "sha256": sha256_file(fpath),
            "bytes": fpath.stat().st_size,
            "source_url": specs[fname],
            "role": "raw_nyiso_zip",
        }

    files[PANEL_PATH.name] = {
        "sha256": sha256_file(PANEL_PATH),
        "bytes": PANEL_PATH.stat().st_size,
        "role": "derived_panel_csv",
    }

    manifest = {
        "schema_version": 1,
        "dataset": "NYISO Day-Ahead Zonal LBMP (N.Y.C.) + Day-Ahead ISO Load Forecast (N.Y.C. & NYCA)",
        "source_authority": "New York Independent System Operator (NYISO) MIS Public CSV Archive",
        "zone": TARGET_ZONE,
        "ptid": int(TARGET_PTID),
        "load_forecast_alignment": "archived_member_d_minus_1_isolf_csv",
        "load_forecast_vintage_note": (
            "727/731 selected ZIP members carry d-2 modification timestamps (07:00-09:00); "
            "4 selected members (delivery days 2024-03-26, 2024-04-28, 2025-02-07, 2025-05-09; "
            "5 across all 25 archives including 20231227isolf.csv) carry timestamps 6-24s after "
            "05:00 on d-1. NYISO closes DAM bids at 05:00 and publishes official load forecasts at "
            "08:00; archived ZIP mtimes cannot independently certify historical public release times."
        ),
        "dst_policy": {
            "spring_forward": "Missing hour 02:00 linearly interpolated as 0.5*(h01 + h03); flagged spring_interp",
            "fall_back": "Duplicate hour 01:00 (EDT/EST) averaged as 0.5*(h01_a + h01_b); flagged fall_avg",
        },
        "panel": panel_meta,
        "files": files,
    }
    tmp = MANIFEST_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(MANIFEST_PATH)


def verify_manifest() -> int:
    """Strictly read-only, fail-closed verification of exact expected file set and SHA-256s."""
    if not MANIFEST_PATH.is_file():
        print(f"FAIL: missing manifest {MANIFEST_PATH.name}", file=sys.stderr)
        return 1

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    manifest_files: dict[str, dict[str, object]] = manifest.get("files", {})

    expected_keys = {f"raw/{name}" for name, _ in expected_raw_specs()} | {PANEL_PATH.name}
    manifest_keys = set(manifest_files.keys())
    if manifest_keys != expected_keys:
        missing = sorted(expected_keys - manifest_keys)
        extra = sorted(manifest_keys - expected_keys)
        print(f"FAIL: manifest key set mismatch: missing={missing}, extra={extra}", file=sys.stderr)
        return 1

    # Walk data/ and enforce exact file set (reject missing OR extra files!)
    actual_keys: set[str] = set()
    for p in sorted(DATA_DIR.rglob("*")):
        if p.is_dir():
            continue
        rel = p.relative_to(DATA_DIR).as_posix()
        if rel == MANIFEST_PATH.name:
            continue
        actual_keys.add(rel)

    if actual_keys != expected_keys:
        missing = sorted(expected_keys - actual_keys)
        extra = sorted(actual_keys - expected_keys)
        print(f"FAIL: data/ directory file set mismatch: missing={missing}, extra={extra}", file=sys.stderr)
        return 1

    # Verify size and SHA-256 of every pinned file
    for rel in sorted(expected_keys):
        fpath = DATA_DIR / rel
        meta = manifest_files[rel]
        actual_size = fpath.stat().st_size
        actual_hash = sha256_file(fpath)
        if actual_size != meta["bytes"]:
            print(f"FAIL: size mismatch on {rel}: got {actual_size}, expected {meta['bytes']}", file=sys.stderr)
            return 1
        if actual_hash != meta["sha256"]:
            print(f"FAIL: sha256 mismatch on {rel}: got {actual_hash}, expected {meta['sha256']}", file=sys.stderr)
            return 1

    # Verify panel row count and finiteness
    with PANEL_PATH.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    expected_rows = int(manifest["panel"]["n_rows"])
    if len(rows) != expected_rows or expected_rows != 731 * 24:
        print(f"FAIL: panel row count {len(rows)} != expected {expected_rows}", file=sys.stderr)
        return 1
    for idx, row in enumerate(rows):
        for col in ("nyc_lbmp_usd_mwh", "nyc_load_fcst_mw", "nyca_load_fcst_mw"):
            val = float(row[col])
            if not math.isfinite(val):
                print(f"FAIL: non-finite {col} at row {idx}", file=sys.stderr)
                return 1

    print(
        f"OK: verified exact set of {len(expected_keys)} pinned files "
        f"(49 raw NYISO ZIPs + 1 derived panel, {len(rows)} hourly rows, 731 days)"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="NYISO 2024-2025 day-ahead electricity data manager")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--download", action="store_true", help="Download missing NYISO ZIPs and build panel")
    group.add_argument("--refresh", action="store_true", help="Re-download all NYISO ZIPs and rebuild panel")
    group.add_argument("--verify", action="store_true", help="Read-only exact-set SHA-256 verification")
    args = parser.parse_args()

    if args.verify:
        return verify_manifest()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    specs = expected_raw_specs()
    print(f"Fetching {len(specs)} NYISO monthly ZIP archives (refresh={args.refresh})...")
    total_bytes = 0
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = {
            pool.submit(download_one, fname, url, RAW_DIR / fname, args.refresh): fname
            for fname, url in specs
        }
        for fut in as_completed(futs):
            _fname, nbytes = fut.result()
            total_bytes += nbytes
    print(f"Downloaded/verified {len(specs)} ZIPs ({total_bytes / (1024 * 1024):.2f} MiB). Building panel...")
    panel_meta = build_panel()
    write_manifest(panel_meta)
    print(f"Built {PANEL_PATH.name}: {panel_meta['n_days']} days ({panel_meta['n_rows']} rows)")
    return verify_manifest()


if __name__ == "__main__":
    raise SystemExit(main())
