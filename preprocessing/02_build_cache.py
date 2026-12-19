from pathlib import Path
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.signal import butter, filtfilt

DATA_DIR = Path("Data")
OUT_DIR = Path("cache")
OUT_DIR.mkdir(exist_ok=True)

ADC_MAX = 10_400_000.0
SMOOTH_WINDOWS = (1, 5)  # 1 = строгий baseline, 5 = фикс сегментации на 50 мс (Pack_4)
B_LP, A_LP = butter(1, 1.0 / (40.0 / 2.0), btype="low")
GRID = np.linspace(168.0, 395.0, 100)

PACK_R_COLS = {
    "Pack_1": ["R1", "R2", "R11", "R12", "R16", "R17"],
    "Pack_2": ["R1", "R2", "R11", "R12"],
    "Pack_3": ["R1", "R2", "R11", "R12"],
    "Pack_4": ["R1", "R2"],
}
PACK_COMMON_COLS = {
    "Pack_1": ["R1", "R2", "R11", "R12"],  # R16 и R17 есть только в exp150
    "Pack_2": ["R1", "R2", "R11", "R12"],
    "Pack_3": ["R1", "R2", "R11", "R12"],
    "Pack_4": ["R1", "R2"],
}


def longest_run(mask: np.ndarray) -> tuple[int, int]:
    if len(mask) == 0 or not mask.any():
        return (0, 0)
    p = np.concatenate(([False], mask, [False]))
    d = np.diff(p.astype(np.int8))
    s = np.where(d == 1)[0]
    e = np.where(d == -1)[0]
    i = int(np.argmax(e - s))
    return int(s[i]), int(e[i])


def parse_user_label(s: pd.Series):
    txt = s.astype("string").str.strip()
    has_comma = txt.notna() & txt.str.contains(",", regex=False)
    ul = pd.Series(pd.NA, index=s.index, dtype="string")
    cy = pd.Series(pd.NA, index=s.index, dtype="string")
    if has_comma.any():
        parts = txt.loc[has_comma].str.split(",", n=1, expand=True)
        ul.loc[has_comma] = parts[0].str.strip()
        cy.loc[has_comma] = parts[1].str.strip()
    valid = (
        (ul.notna() & (ul != "") & cy.notna() & (cy != "")).fillna(False).astype(bool)
    )
    return ul, cy, valid


def load_and_prepare(path: Path, r_cols: list[str]):
    want = {"Timestamp", "UserLabel", "Chip_T0_C", "Chip_T1_C", *r_cols}
    df = pd.read_csv(path, usecols=lambda c: c.strip() in want, low_memory=False)
    df.columns = df.columns.str.strip()

    df["Timestamp"] = pd.to_numeric(df["Timestamp"], errors="coerce")
    dup_m = df["Timestamp"].duplicated(keep=False) & df["Timestamp"].notna()
    mox_cols = [
        c
        for c in ["Timestamp", "UserLabel", "Chip_T0_C", "Chip_T1_C", *r_cols]
        if c in df
    ]
    mox_conflict = (
        int(df.loc[dup_m, mox_cols].drop_duplicates()["Timestamp"].duplicated().sum())
        if dup_m.any()
        else 0
    )

    dedup = (
        df.dropna(subset=["Timestamp"])
        .sort_values("Timestamp", kind="stable")
        .drop_duplicates("Timestamp", keep="first")
    )
    t_mean = (
        pd.to_numeric(dedup["Chip_T0_C"], errors="coerce")
        + pd.to_numeric(dedup["Chip_T1_C"], errors="coerce")
    ) / 2.0

    ul, cy, valid = parse_user_label(dedup["UserLabel"])
    if not valid.any():
        return None, mox_conflict

    sub = dedup.loc[valid].copy()
    sub["_ul"] = ul.loc[valid]
    sub["_cy"] = cy.loc[valid]
    sub["_t"] = t_mean.loc[valid]
    for c in r_cols:
        sub[c] = pd.to_numeric(sub[c], errors="coerce").fillna(ADC_MAX)

    groups = []
    for (_, _), grp in sub.groupby(["_ul", "_cy"], sort=False):
        groups.append(
            (
                grp["_t"].to_numpy(dtype=float),
                grp[r_cols].to_numpy(dtype=float).T,
            )
        )
    return groups, mox_conflict


def extract_from_groups(groups, n_ch: int, smooth_window: int):
    if groups is None:
        return None, None, "no_valid_ul", 0, 0
    if len(groups) < 3:
        return None, None, "lt3_groups", 0, 0

    g_segs = np.zeros((6, n_ch, 100), dtype=np.float32)
    seg_masks = np.zeros((6, 100), dtype=bool)
    out_idx = 0

    for t, r_mat in groups[:3]:
        t_det = (
            pd.Series(t)
            .rolling(smooth_window, center=True, min_periods=1)
            .mean()
            .to_numpy()
            if smooth_window > 1
            else t
        )
        dt = np.diff(t_det)
        cs_i, ce_i = longest_run(dt < -0.2)
        hs_i, he_i = longest_run(dt > 0.2)

        for kind, (s0, e0) in (("cool", (cs_i, ce_i)), ("heat", (hs_i, he_i))):
            if e0 <= s0:
                return None, None, f"empty_{kind}", 0, 0
            t_seg = t[s0 : e0 + 1]
            r_seg = r_mat[:, s0 : e0 + 1]
            in_rng = (t_seg >= 168.0) & (t_seg <= 395.0)
            t_rng = t_seg[in_rng]
            r_rng = r_seg[:, in_rng]
            if len(t_rng) <= 6:
                return None, None, "short_seg_le6", 0, 0

            tf = filtfilt(B_LP, A_LP, t_rng)
            if kind == "cool" and tf[0] > tf[-1]:
                tf = tf[::-1]
                r_rng = r_rng[:, ::-1]
            if not np.all(np.diff(tf) > 0):
                return None, None, "nonmono_after_butter", 0, 0

            mask = (GRID >= tf[0]) & (GRID <= tf[-1])
            if not mask.any():
                return None, None, "empty_seg_mask", 0, 0

            cs = CubicSpline(tf, r_rng, axis=1)
            r_grid = np.clip(cs(GRID[mask]), 1.0, ADC_MAX)

            tmp = np.zeros((n_ch, 100), dtype=np.float32)
            tmp[:, mask] = np.minimum(1.0 / r_grid, 1.0).astype(np.float32)
            g_segs[out_idx] = tmp
            seg_masks[out_idx] = mask
            out_idx += 1

    cool_pts = int((seg_masks[0] & seg_masks[2] & seg_masks[4]).sum())
    heat_pts = int((seg_masks[1] & seg_masks[3] & seg_masks[5]).sum())
    if cool_pts == 0 or heat_pts == 0:
        return None, None, "empty_grid_mask", cool_pts, heat_pts
    return g_segs, seg_masks, "ok", cool_pts, heat_pts


if __name__ == "__main__":
    manifest = pd.read_csv("manifest.csv", low_memory=False)
    pairs = pd.read_csv("pairs.csv", low_memory=False)
    pv = pairs[pairs["dt_start_ms"].abs() <= 5000].copy()

    total_mox_conflicts = 0
    for pack in ["Pack_1", "Pack_2", "Pack_3", "Pack_4"]:
        r_cols = PACK_R_COLS[pack]
        common_cols = PACK_COMMON_COLS[pack]
        pm = manifest[
            (manifest["pack"] == pack) & (manifest["error"].isna())
        ].reset_index(drop=True)
        pp = pv[pv["pack"] == pack].reset_index(drop=True)

        pid_map = {}
        for pid, row in pp.iterrows():
            pid_map[(row["exp_a"], row["file_a"])] = pid
            pid_map[(row["exp_b"], row["file_b"])] = pid

        buckets = {
            sw: {"g": [], "m": [], "rows": [], "status": [], "cool": [], "heat": []}
            for sw in SMOOTH_WINDOWS
        }
        pack_conflicts = 0

        for idx, row in pm.iterrows():
            groups, conf = load_and_prepare(DATA_DIR / row["path"], r_cols)
            pack_conflicts += conf
            for sw in SMOOTH_WINDOWS:
                g, msk, st, cp, hp = extract_from_groups(groups, len(r_cols), sw)
                b = buckets[sw]
                b["status"].append(st)
                b["cool"].append(cp)
                b["heat"].append(hp)
                if st == "ok":
                    b["g"].append(g)
                    b["m"].append(msk)
                    b["rows"].append(
                        {
                            "exp_id": row["exp_id"],
                            "label": row["label"],
                            "file": row["file"],
                            "pair_id": pid_map.get((row["exp_id"], row["file"]), -1),
                            "ts_min": row["ts_min"],
                            "dt_median_ms": row["dt_median_ms"],
                        }
                    )
            if (idx + 1) % 500 == 0 or (idx + 1) == len(pm):
                print(f"[{pack}] {idx + 1}/{len(pm)}")

        total_mox_conflicts += pack_conflicts

        for sw in SMOOTH_WINDOWS:
            b = buckets[sw]
            kdf = pd.DataFrame(b["rows"])
            st_s = pd.Series(b["status"])
            if len(kdf) == 0:
                print(
                    f"  => {pack} [sm{sw}]: ПУСТО! statuses={st_s.value_counts().to_dict()}"
                )
                continue

            both_pids = kdf[kdf["pair_id"] >= 0].groupby("pair_id")["exp_id"].nunique()
            n_both = int((both_pids == 2).sum())

            np.savez_compressed(
                OUT_DIR / f"{pack}_sm{sw}.npz",
                g_segs=np.stack(b["g"], axis=0),
                seg_masks=np.stack(b["m"], axis=0),
                exp_id=kdf["exp_id"].to_numpy(dtype=str),
                label=kdf["label"].to_numpy(dtype=str),
                filename=kdf["file"].to_numpy(dtype=str),
                pair_id=kdf["pair_id"].to_numpy(dtype=np.int32),
                ts_min=kdf["ts_min"].to_numpy(dtype=np.float64),
                dt_median_ms=kdf["dt_median_ms"].to_numpy(dtype=np.float32),
                r_cols=np.array(r_cols, dtype=str),
                common_cols=np.array(common_cols, dtype=str),
                grid=GRID.astype(np.float32),
            )
            ok_idx = (st_s == "ok").to_numpy()
            cool_med = (
                float(np.median(np.array(b["cool"])[ok_idx])) if ok_idx.any() else 0.0
            )
            heat_med = (
                float(np.median(np.array(b["heat"])[ok_idx])) if ok_idx.any() else 0.0
            )
            print(
                f"  => {pack} [sm{sw}]: saved={len(kdf)}/{len(pm)}, both_ok_pairs={n_both}/{len(pp)}, "
                f"mox_conflicts={pack_conflicts}, cool_med={cool_med:.0f}, heat_med={heat_med:.0f}"
            )
            print("     statuses:", st_s.value_counts().to_dict())

    print(f"\nDONE. Total MOX/T/UserLabel duplicate conflicts: {total_mox_conflicts}")
