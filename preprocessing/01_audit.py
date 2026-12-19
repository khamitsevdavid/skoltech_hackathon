import csv
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

DATA_DIR = Path("data_ok/Data")
OUT_MANIFEST = Path("manifest.csv")
OUT_PAIRS = Path("pairs.csv")

ADC_MAX = 10_400_000.0
R_COLS = [f"R{i}" for i in range(1, 18)]
TEMP_COLS = ["Chip_T(R1)", "Chip_T(R2)", "Chip_T0_C", "Chip_T1_C"]
CTRL_COLS = [
    "Valve 0",
    "Valve 1",
    "Valve 2",
    "Valve 3",
    "Chip_heater_state",
    "Chip_function_set",
    "Chip_grad_set",
]
META_COLS = [
    "Timestamp",
    "UserLabel",
    "Output_interval_ms",
    "Profile_offset_ms",
    "Profile_length_ms",
    "MFC_set",
    "Pump",
    *TEMP_COLS,
]
WANT_COLS = set(META_COLS + R_COLS)
PATTERN = re.compile(
    r"^(exp\d+)_(Analyte_\d+|air)_(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})$"
)

B_LP, A_LP = butter(1, 1.0 / (40.0 / 2.0), btype="low")
GRID = np.linspace(168.0, 395.0, 100)


def collect_files(data_dir: Path) -> list[Path]:
    return sorted(
        f
        for pack_dir in sorted(data_dir.iterdir())
        if pack_dir.is_dir()
        for f in pack_dir.rglob("*.csv")
    )


def inspect_raw_csv_sample(
    data_dir: Path, files: list[Path], n_per_key: int = 5
) -> None:
    grouped = defaultdict(list)
    for f in files:
        pack = f.relative_to(data_dir).parts[0]
        m = PATTERN.match(f.stem)
        exp_id = m.group(1) if m else "UNKNOWN"
        grouped[(pack, exp_id)].append(f)

    rng = np.random.default_rng(42)
    print("\n=== RAW CSV SAMPLE CHECK (5 files / pack x exp_id) ===")
    for (pack, exp_id), flist in sorted(grouped.items()):
        idxs = rng.choice(len(flist), size=min(n_per_key, len(flist)), replace=False)
        bad_len_files, dup_hdr_files = 0, 0
        empty_cnt, nonnum_tokens, nonfin_tokens = (
            Counter(),
            defaultdict(Counter),
            defaultdict(Counter),
        )
        ul_vals, ctrl_vals = Counter(), defaultdict(Counter)
        bad_example = None

        for idx in idxs:
            f = flist[int(idx)]
            with open(f, "r", encoding="utf-8", errors="replace", newline="") as fh:
                rdr = csv.reader(fh)
                raw_hdr = next(rdr, [])
                hdr = [c.strip() for c in raw_hdr]
                if len(hdr) != len(set(hdr)):
                    dup_hdr_files += 1
                col_idx = {c: i for i, c in enumerate(hdr)}
                n_hdr = len(hdr)
                file_bad = 0
                for row in rdr:
                    if len(row) != n_hdr:
                        file_bad += 1
                        if bad_example is None:
                            bad_example = (f.name, len(row), n_hdr, row[:6])
                        continue
                    for rcol in R_COLS:
                        i = col_idx.get(rcol)
                        if i is None:
                            continue
                        val = row[i].strip()
                        if val == "":
                            empty_cnt[rcol] += 1
                        else:
                            try:
                                fv = float(val)
                                if not np.isfinite(fv):
                                    nonfin_tokens[rcol][val] += 1
                            except ValueError:
                                nonnum_tokens[rcol][val] += 1
                    iu = col_idx.get("UserLabel")
                    if iu is not None and row[iu].strip() != "":
                        ul_vals[row[iu].strip()] += 1
                    for cc in CTRL_COLS:
                        ic = col_idx.get(cc)
                        if ic is not None:
                            ctrl_vals[cc][row[ic].strip()] += 1
                if file_bad:
                    bad_len_files += 1

        print(
            f"\n[{pack} / {exp_id}] sample={len(idxs)}, bad_len_files={bad_len_files}, dup_hdr_files={dup_hdr_files}"
        )
        if bad_example:
            print("  bad_row_example:", bad_example)
        print("  empty R counts:", {k: empty_cnt[k] for k in R_COLS if empty_cnt[k]})
        print(
            "  non-numeric R tokens:",
            {k: dict(v.most_common(5)) for k, v in nonnum_tokens.items()},
        )
        print(
            "  non-finite R tokens:",
            {k: dict(v.most_common(5)) for k, v in nonfin_tokens.items()},
        )
        print("  UserLabel top10:", ul_vals.most_common(10))
        print(
            "  CTRL unique:", {k: dict(v.most_common(4)) for k, v in ctrl_vals.items()}
        )


def parse_user_label(s: pd.Series):
    txt = s.astype("string").str.strip()
    has_comma = txt.notna() & txt.str.contains(",", regex=False)
    ul = pd.Series(pd.NA, index=s.index, dtype="string")
    cy = pd.Series(pd.NA, index=s.index, dtype="string")
    if has_comma.any():
        parts = txt.loc[has_comma].str.split(",", n=1, expand=True)
        ul.loc[has_comma] = parts[0].str.strip()
        cy.loc[has_comma] = parts[1].str.strip()
    valid = ul.notna() & (ul != "") & cy.notna() & (cy != "")
    return ul, cy, valid


def longest_run(mask: np.ndarray) -> tuple[int, int]:
    if len(mask) == 0 or not mask.any():
        return (0, 0)
    padded = np.concatenate(([False], mask, [False]))
    diffs = np.diff(padded.astype(np.int8))
    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0]
    i = int(np.argmax(ends - starts))
    return int(starts[i]), int(ends[i])


def dry_run_baseline(dedup: pd.DataFrame) -> dict:
    out = {
        "bl_status": "unknown",
        "ul_nonnull_frac": np.nan,
        "ul_valid_frac": np.nan,
        "n_groups": 0,
        "group_order": "",
        "t_mean_src": "none",
        "t_diff_max": np.nan,
        "t_mean_min": np.nan,
        "t_mean_max": np.nan,
        "min_raw_seg_len": 0,
        "min_rng_seg_len": 0,
        "n_raw_mono": 0,
        "n_filt_mono": 0,
        "cool_inter_pts": 0,
        "heat_inter_pts": 0,
    }
    if len(dedup) == 0:
        out["bl_status"] = "empty_df"
        return out

    # Точный T_mean по data_preprocessing_pipeline.md §1.5
    t_adc_cols = [c for c in ("Chip_T(R1)", "Chip_T(R2)") if c in dedup]
    if t_adc_cols:
        t_adc = dedup[t_adc_cols].apply(pd.to_numeric, errors="coerce").mean(axis=1)
    else:
        t_adc = pd.Series(np.nan, index=dedup.index)

    if "Chip_T0_C" in dedup and "Chip_T1_C" in dedup:
        t0 = pd.to_numeric(dedup["Chip_T0_C"], errors="coerce")
        t1 = pd.to_numeric(dedup["Chip_T1_C"], errors="coerce")
        t_mean = (t0 + t1) / 2.0
        out["t_mean_src"] = "Chip_T0/T1_C"
    elif t_adc_cols:
        t_mean = t_adc
        out["t_mean_src"] = "T_mean_adc"
    else:
        out["bl_status"] = "no_temp_cols"
        return out

    t_diff = (t_mean - t_adc).abs()
    out["t_diff_max"] = float(t_diff.max()) if t_diff.notna().any() else np.nan
    out["t_mean_min"] = float(t_mean.min()) if t_mean.notna().any() else np.nan
    out["t_mean_max"] = float(t_mean.max()) if t_mean.notna().any() else np.nan

    if "UserLabel" not in dedup:
        out["bl_status"] = "no_userlabel_col"
        return out

    ul, cy, valid = parse_user_label(dedup["UserLabel"])
    out["ul_nonnull_frac"] = float(dedup["UserLabel"].notna().mean())
    out["ul_valid_frac"] = float(valid.mean())
    if not valid.any():
        out["bl_status"] = "no_valid_userlabel"
        return out

    sub = pd.DataFrame({"_ul": ul[valid], "_cy": cy[valid], "_t": t_mean[valid]})
    groups = list(sub.groupby(["_ul", "_cy"], sort=False))
    out["n_groups"] = len(groups)
    out["group_order"] = " | ".join(f"{u}:{c}" for (u, c), _ in groups)
    if len(groups) < 3:
        out["bl_status"] = "lt3_groups"
        return out

    raw_lens, rng_lens = [], []
    n_raw_mono, n_filt_mono = 0, 0
    cool_masks, heat_masks = [], []

    for (_, _), g in groups[:3]:
        t = g["_t"].to_numpy(dtype=float)
        dt = np.diff(t)
        cs, ce = longest_run(dt < -0.2)
        hs, he = longest_run(dt > 0.2)
        for kind, (s0, e0) in (("cool", (cs, ce)), ("heat", (hs, he))):
            seg_t = t[s0 : e0 + 1] if e0 > s0 else np.array([], dtype=float)
            raw_lens.append(len(seg_t))
            seg_rng = seg_t[(seg_t >= 168.0) & (seg_t <= 395.0)]
            rng_lens.append(len(seg_rng))

            if len(seg_rng) >= 2:
                chk = (
                    seg_rng[::-1]
                    if (kind == "cool" and seg_rng[0] > seg_rng[-1])
                    else seg_rng
                )
                if np.all(np.diff(chk) > 0):
                    n_raw_mono += 1

            # Допущение: zero-phase filtfilt; для butter(1) padlen=6 -> нужно len >= 7
            if len(seg_rng) <= 6:
                filt_ok = False
                mask = np.zeros(100, dtype=bool)
            else:
                tf = filtfilt(B_LP, A_LP, seg_rng)
                if kind == "cool" and tf[0] > tf[-1]:
                    tf = tf[::-1]
                filt_ok = bool(np.all(np.diff(tf) > 0))
                mask = (
                    (GRID >= tf.min()) & (GRID <= tf.max())
                    if filt_ok
                    else np.zeros(100, dtype=bool)
                )
                if filt_ok:
                    n_filt_mono += 1

            if kind == "cool":
                cool_masks.append(mask)
            else:
                heat_masks.append(mask)

    out["min_raw_seg_len"] = int(min(raw_lens))
    out["min_rng_seg_len"] = int(min(rng_lens))
    out["n_raw_mono"] = n_raw_mono
    out["n_filt_mono"] = n_filt_mono
    out["cool_inter_pts"] = int((cool_masks[0] & cool_masks[1] & cool_masks[2]).sum())
    out["heat_inter_pts"] = int((heat_masks[0] & heat_masks[1] & heat_masks[2]).sum())

    if out["min_rng_seg_len"] <= 6:
        out["bl_status"] = "short_seg_le6"
    elif n_filt_mono < 6:
        out["bl_status"] = "nonmono_after_butter"
    elif out["cool_inter_pts"] == 0 or out["heat_inter_pts"] == 0:
        out["bl_status"] = "empty_grid_mask"
    else:
        out["bl_status"] = "ok"
    return out


def scan_dataset(data_dir: Path, files: list[Path]) -> pd.DataFrame:
    rows = []
    for idx, f in enumerate(files, 1):
        pack = f.relative_to(data_dir).parts[0]
        rel = str(f.relative_to(data_dir))
        m = PATTERN.match(f.stem)
        if not m:
            rows.append(
                {"pack": pack, "file": f.name, "path": rel, "error": "unmatched_name"}
            )
            continue
        exp_id, label, file_dt_str = m.groups()
        try:
            header = [c.strip() for c in pd.read_csv(f, nrows=0).columns]
            df = pd.read_csv(
                f, usecols=lambda c: c.strip() in WANT_COLS, low_memory=False
            )
            df.columns = df.columns.str.strip()
        except Exception as e:
            rows.append(
                {
                    "pack": pack,
                    "exp_id": exp_id,
                    "label": label,
                    "file": f.name,
                    "path": rel,
                    "error": f"{type(e).__name__}: {e}",
                }
            )
            continue

        ts_raw = pd.to_numeric(df["Timestamp"], errors="coerce")
        df["Timestamp"] = ts_raw
        n_rows = len(df)
        n_ts_na = int(ts_raw.isna().sum())
        n_unique_ts = int(ts_raw.nunique(dropna=True))
        n_dup_ts = int(ts_raw.duplicated().sum())

        dup_ts_mask = ts_raw.duplicated(keep=False) & ts_raw.notna()
        n_conflict_ts = (
            int(df.loc[dup_ts_mask].drop_duplicates()["Timestamp"].duplicated().sum())
            if dup_ts_mask.any()
            else 0
        )

        dedup = (
            df.dropna(subset=["Timestamp"])
            .sort_values("Timestamp")
            .drop_duplicates("Timestamp", keep="first")
        )
        dt = dedup["Timestamp"].diff().dropna()
        file_naive_ms = (
            pd.to_datetime(file_dt_str, format="%Y-%m-%d_%H-%M-%S", utc=True).value
            // 10**6
        )
        ts_min = float(dedup["Timestamp"].min()) if len(dedup) else np.nan
        ts_max = float(dedup["Timestamp"].max()) if len(dedup) else np.nan

        rec = {
            "pack": pack,
            "exp_id": exp_id,
            "label": label,
            "file": f.name,
            "path": rel,
            "file_dt": file_dt_str,
            "n_cols": len(header),
            "n_rows": n_rows,
            "n_unique_ts": n_unique_ts,
            "n_ts_na": n_ts_na,
            "n_dup_ts": n_dup_ts,
            "n_conflict_ts": n_conflict_ts,
            "n_nonmono_raw": int((ts_raw.diff() < 0).sum()),
            "ts_min": ts_min,
            "ts_max": ts_max,
            "ts_minus_file_h": (ts_min - file_naive_ms) / 3_600_000.0
            if np.isfinite(ts_min)
            else np.nan,
            "duration_s": (ts_max - ts_min) / 1000.0 if np.isfinite(ts_min) else np.nan,
            "dt_median_ms": float(dt.median()) if len(dt) else np.nan,
            "dt_p95_ms": float(dt.quantile(0.95)) if len(dt) else np.nan,
            "dt_max_ms": float(dt.max()) if len(dt) else np.nan,
            "output_interval_ms": float(
                pd.to_numeric(dedup["Output_interval_ms"], errors="coerce").median()
            )
            if "Output_interval_ms" in dedup and len(dedup)
            else np.nan,
            "profile_len_ms": float(
                pd.to_numeric(dedup["Profile_length_ms"], errors="coerce").max()
            )
            if "Profile_length_ms" in dedup and len(dedup)
            else np.nan,
            "profile_off_max_ms": float(
                pd.to_numeric(dedup["Profile_offset_ms"], errors="coerce").max()
            )
            if "Profile_offset_ms" in dedup and len(dedup)
            else np.nan,
            "mfc_set_median": float(
                pd.to_numeric(dedup["MFC_set"], errors="coerce").median()
            )
            if "MFC_set" in dedup and len(dedup)
            else np.nan,
            "pump_on_frac": float(
                dedup["Pump"].astype(str).str.upper().isin(["ON", "1", "1.0"]).mean()
            )
            if "Pump" in dedup and len(dedup)
            else np.nan,
            "error": None,
        }
        rec.update(dry_run_baseline(dedup))

        for tcol in TEMP_COLS:
            if tcol in dedup and len(dedup):
                s = pd.to_numeric(dedup[tcol], errors="coerce")
                rec[f"{tcol}_na"] = float(s.isna().mean())
                rec[f"{tcol}_min"] = float(s.min()) if s.notna().any() else np.nan
                rec[f"{tcol}_max"] = float(s.max()) if s.notna().any() else np.nan
            else:
                rec[f"{tcol}_na"] = 1.0

        for c in R_COLS:
            if c in dedup and len(dedup):
                s = pd.to_numeric(dedup[c], errors="coerce")
                rec[f"{c}_na"] = float(s.isna().mean())
                rec[f"{c}_lt1"] = int((s < 1.0).sum())
                rec[f"{c}_gt_adc"] = int((s > ADC_MAX).sum())
                rec[f"{c}_eq_adc"] = int((s == ADC_MAX).sum())
                rec[f"{c}_inf"] = int(np.isinf(s.dropna()).sum())
            else:
                rec[f"{c}_na"] = 1.0
                rec[f"{c}_lt1"] = 0
                rec[f"{c}_gt_adc"] = 0
                rec[f"{c}_eq_adc"] = 0
                rec[f"{c}_inf"] = 0

        rows.append(rec)
        if idx % 500 == 0 or idx == len(files):
            print(f"Scanned {idx}/{len(files)}")
    return pd.DataFrame(rows)


def match_pairs(ok: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for pack, g in ok.dropna(subset=["ts_min"]).groupby("pack"):
        exps = sorted(g["exp_id"].unique())
        if len(exps) != 2:
            print(f"SKIP {pack}: exp_ids={exps}")
            continue
        a = g[g["exp_id"] == exps[0]][
            ["file", "label", "ts_min", "ts_max", "duration_s"]
        ].copy()
        b = g[g["exp_id"] == exps[1]][
            ["file", "label", "ts_min", "ts_max", "duration_s"]
        ].copy()
        if a.empty or b.empty:
            continue
        a["ts_min_a"] = a["ts_min"].astype("int64")
        b["ts_min_b"] = b["ts_min"].astype("int64")
        a = a.sort_values("ts_min_a").reset_index(drop=True)
        b = b.sort_values("ts_min_b").reset_index(drop=True)

        # Без tolerance — чтобы увидеть реальный сдвиг часов, даже если > 5 с
        m = pd.merge_asof(
            a.drop(columns="ts_min"),
            b.drop(columns="ts_min"),
            left_on="ts_min_a",
            right_on="ts_min_b",
            direction="nearest",
            suffixes=("_a", "_b"),
        )
        m["pack"] = pack
        m["exp_a"], m["exp_b"] = exps[0], exps[1]
        m["dt_start_ms"] = m["ts_min_b"] - m["ts_min_a"]
        m["label_match"] = m["label_a"] == m["label_b"]
        parts.append(m)

        abs_dt = m["dt_start_ms"].abs()
        print(
            f"\n[{pack}] {exps[0]}({len(a)}) vs {exps[1]}({len(b)}): "
            f"|dt| median={abs_dt.median():.0f} ms, p95={abs_dt.quantile(0.95):.0f} ms, max={abs_dt.max():.0f} ms"
        )
        for tol in (1000, 5000, 10000):
            hit = abs_dt <= tol
            b_ok = hit & ~m["file_b"].where(hit).duplicated(keep=False)
            print(
                f"  tol<={tol // 1000:>2}s: hit={int(hit.sum())}, 1to1={int(b_ok.sum())}, label_match={int((b_ok & m['label_match']).sum())}"
            )
        matched_b = set(m.loc[abs_dt <= 5000, "file_b"].dropna())
        extra_b = b[~b["file"].isin(matched_b)]
        if len(extra_b):
            print(
                "  extra_b (>5s from any a) labels:",
                extra_b["label"].value_counts().to_dict(),
            )
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def check_nan_vs_temp(
    data_dir: Path,
    ok: pd.DataFrame,
    channels=("R1", "R2", "R11", "R12", "R16", "R17"),
    n_per_exp: int = 5,
) -> pd.DataFrame:
    rows = []
    for (pack, exp_id), g in ok.groupby(["pack", "exp_id"]):
        partial = g[
            g[[f"{c}_na" for c in channels]]
            .apply(lambda s: (s > 0) & (s < 1))
            .any(axis=1)
        ]
        if partial.empty:
            continue
        for _, r in partial.sample(
            min(n_per_exp, len(partial)), random_state=42
        ).iterrows():
            want = {"Timestamp", *TEMP_COLS, *channels}
            df = pd.read_csv(
                data_dir / r["path"],
                usecols=lambda c: c.strip() in want,
                low_memory=False,
            )
            df.columns = df.columns.str.strip()
            df = df.dropna(subset=["Timestamp"]).drop_duplicates("Timestamp")
            if "Chip_T0_C" in df and "Chip_T1_C" in df:
                t = (
                    pd.to_numeric(df["Chip_T0_C"], errors="coerce")
                    + pd.to_numeric(df["Chip_T1_C"], errors="coerce")
                ) / 2.0
            elif "Chip_T(R1)" in df:
                t = pd.to_numeric(df["Chip_T(R1)"], errors="coerce")
            else:
                continue
            bins = pd.cut(t, bins=[0, 200, 250, 300, 350, 500])
            for c in channels:
                if c in df:
                    s_col = pd.to_numeric(df[c], errors="coerce")
                    if 0 < s_col.isna().mean() < 1:
                        s = s_col.isna().groupby(bins, observed=True).mean() * 100
                        rec = {
                            "pack": pack,
                            "exp_id": exp_id,
                            "channel": c,
                            "file": r["file"],
                        }
                        rec.update({str(k): round(float(v), 1) for k, v in s.items()})
                        rows.append(rec)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    files = collect_files(DATA_DIR)
    print(f"Total CSV found: {len(files)}")
    inspect_raw_csv_sample(DATA_DIR, files, n_per_key=5)

    manifest = scan_dataset(DATA_DIR, files)
    manifest.to_csv(OUT_MANIFEST, index=False)

    print("\n=== ERRORS / ANOMALIES ===")
    print("Errors:", int(manifest["error"].notna().sum()))
    if manifest["error"].notna().any():
        print(manifest.loc[manifest["error"].notna(), "error"].value_counts().head(10))
    ok = manifest[manifest["error"].isna()].copy()
    print("n_cols != 59:", int((ok["n_cols"] != 59).sum()))
    print("n_ts_na > 0:", int((ok["n_ts_na"] > 0).sum()))
    print("n_conflict_ts > 0:", int((ok["n_conflict_ts"] > 0).sum()))
    print("n_nonmono_raw > 0:", int((ok["n_nonmono_raw"] > 0).sum()))
    print(
        "Bad duration (<175s or >195s):",
        int(((ok["duration_s"] < 175) | (ok["duration_s"] > 195)).sum()),
    )
    print("ts_minus_file_h median by pack/exp:")
    print(ok.groupby(["pack", "exp_id"])["ts_minus_file_h"].median().round(2))

    print("\n=== SAMPLING BY (pack, exp_id) [after dedup] ===")
    print(
        ok.groupby(["pack", "exp_id"])
        .agg(
            n_files=("file", "count"),
            rows_med=("n_rows", "median"),
            uniq_min=("n_unique_ts", "min"),
            uniq_med=("n_unique_ts", "median"),
            uniq_max=("n_unique_ts", "max"),
            dup_med=("n_dup_ts", "median"),
            dt_med_ms=("dt_median_ms", "median"),
            out_int_med=("output_interval_ms", "median"),
            dur_min=("duration_s", "min"),
            dur_max=("duration_s", "max"),
        )
        .round(1)
    )
    print("\nPack_1 dt_median_ms (rounded to 10 ms):")
    print(
        ok[ok["pack"] == "Pack_1"]
        .groupby("exp_id")["dt_median_ms"]
        .apply(lambda s: s.round(-1).value_counts().sort_index())
    )

    print("\n=== BASELINE DRY-RUN STATUS ===")
    print(pd.crosstab([ok["pack"], ok["exp_id"]], ok["bl_status"]))
    print("\nBaseline segment / mask metrics (median / min):")
    print(
        ok.groupby(["pack", "exp_id"])[
            [
                "ul_nonnull_frac",
                "ul_valid_frac",
                "n_groups",
                "min_raw_seg_len",
                "min_rng_seg_len",
                "cool_inter_pts",
                "heat_inter_pts",
            ]
        ]
        .agg(["median", "min"])
        .round(2)
    )
    print("\nTop group_order signatures per (pack, exp_id):")
    for (p, e), g in ok.groupby(["pack", "exp_id"]):
        print(f"  {p}/{e}:", g["group_order"].value_counts().head(3).to_dict())

    print("\n=== TEMP COLUMNS: NaN %, range, |T_mean - T_mean_adc| max ===")
    print(
        (
            ok.groupby(["pack", "exp_id"])[[f"{c}_na" for c in TEMP_COLS]].mean() * 100
        ).round(2)
    )
    print(
        ok.groupby(["pack", "exp_id"])[["t_mean_min", "t_mean_max", "t_diff_max"]]
        .agg(["min", "max"])
        .round(2)
    )

    print("\n=== ACTIVE CHANNELS BY (pack, exp_id): mean NaN % ===")
    print(
        (
            ok.groupby(["pack", "exp_id"])[[f"{c}_na" for c in R_COLS]].mean() * 100
        ).round(1)
    )
    print("\n=== R CLIPPING / SATURATION / INF ===")
    for k in ("lt1", "gt_adc", "eq_adc", "inf"):
        vals = ok[[f"{c}_{k}" for c in R_COLS]].sum().loc[lambda s: s > 0].to_dict()
        print(f"  {k}:", vals)

    print("\n=== PAIRING (no tolerance first) ===")
    pairs = match_pairs(ok)
    pairs.to_csv(OUT_PAIRS, index=False)

    print("\n=== NaN % vs T_mean (sample of partial-NaN files) ===")
    print(check_nan_vs_temp(DATA_DIR, ok).head(30).to_string(index=False))
