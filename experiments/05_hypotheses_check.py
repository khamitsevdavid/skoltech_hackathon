from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

SEED = 42
ADC_MAX = 10_400_000.0
EPS_G = np.float32(1e-8)
DATA_DIR = Path("Data")
CACHE_DIR = Path("cache")


def longest_run(mask: np.ndarray) -> tuple[int, int]:
    if len(mask) == 0 or not mask.any():
        return (0, 0)
    p = np.concatenate(([False], mask, [False]))
    d = np.diff(p.astype(np.int8))
    s, e = np.where(d == 1)[0], np.where(d == -1)[0]
    i = int(np.argmax(e - s))
    return int(s[i]), int(e[i])


def load_train70(pack: str):
    """Загружает кэш пака и возвращает ТОЛЬКО первые 70% пар по времени (hold-out 30% не трогаем)."""
    d = np.load(CACHE_DIR / f"{pack}_sm5.npz", allow_pickle=False)
    r_cols = list(d["r_cols"])
    c_names = list(d["common_cols"])
    c_idx = [r_cols.index(c) for c in c_names]
    g = d["g_segs"][:, :, c_idx, :]  # (N, 6, C, 100)
    msk = d["seg_masks"]
    grid = d["grid"]
    exp_all, lbl_all, pid_all = d["exp_id"], d["label"], d["pair_id"]
    ts_all, fn_all = d["ts_min"], d["filename"]

    e0, e1 = sorted(np.unique(exp_all))
    meta = pd.DataFrame(
        {"idx": np.arange(len(pid_all)), "exp": exp_all, "pid": pid_all, "lbl": lbl_all}
    )
    meta = meta[meta["pid"] >= 0]
    a = meta[meta["exp"] == e0].set_index("pid")
    b = meta[meta["exp"] == e1].set_index("pid")
    pids = np.array(sorted(set(a.index) & set(b.index)))
    i0, i1 = a.loc[pids, "idx"].to_numpy(), b.loc[pids, "idx"].to_numpy()
    y = a.loc[pids, "lbl"].to_numpy()
    pair_ts = np.minimum(ts_all[i0], ts_all[i1])

    order = np.argsort(pair_ts)
    i0, i1, y, pair_ts = i0[order], i1[order], y[order], pair_ts[order]
    k = int(0.7 * len(y))
    return {
        "g": g,
        "msk": msk,
        "grid": grid,
        "cols": c_names,
        "e0": e0,
        "e1": e1,
        "i0": i0[:k],
        "i1": i1[:k],
        "y": y[:k],
        "pair_ts": pair_ts[:k],
        "n_total": len(y),
        "n_train70": k,
        "fn0": fn_all[i0[:k]],
        "fn1": fn_all[i1[:k]],
    }


def make_log_xy(d, chans: list[str], win: tuple[float, float], clip_abs=None):
    ci = [d["cols"].index(c) for c in chans if c in d["cols"]]
    g = d["g"][:, :, ci, :]
    msk = d["msk"]
    cool_m = msk[:, 0] & msk[:, 2] & msk[:, 4]
    heat_m = msk[:, 1] & msk[:, 3] & msk[:, 5]
    zero = np.float32(0.0)
    ac = (g[:, 0] + g[:, 4]) / np.float32(2.0)
    ah = (g[:, 1] + g[:, 5]) / np.float32(2.0)
    lc = np.where(
        cool_m[:, None, :],
        np.log(np.maximum(ac, EPS_G)) - np.log(np.maximum(g[:, 2], EPS_G)),
        zero,
    )
    lh = np.where(
        heat_m[:, None, :],
        np.log(np.maximum(ah, EPS_G)) - np.log(np.maximum(g[:, 3], EPS_G)),
        zero,
    )
    w = (d["grid"] >= win[0]) & (d["grid"] <= win[1])
    X = np.concatenate([lc[:, :, w], lh[:, :, w]], axis=1).reshape(len(g), -1)
    if clip_abs is not None:
        X = np.clip(X, -clip_abs, clip_abs)
    return X


# --- 1. ТОЧНЫЙ СДВИГ ФРОНТА (R1, нагрев) НА ОСИ T_mean VS Chip_temp_set (1 пара Pack_1 и Pack_2) ---
print("=== 1. ФРОНТ R1 (НАГРЕВ): T_mean vs Chip_temp_set (1 пара Analyte_5) ===")
manifest = pd.read_csv("manifest.csv", low_memory=False)
path_map = dict(zip(zip(manifest["pack"], manifest["file"]), manifest["path"]))
bins = np.arange(175, 405, 5)


def binned_log_r1(csv_path: Path, axis_col: str):
    df = pd.read_csv(
        csv_path,
        usecols=lambda c: (
            c.strip()
            in {
                "Timestamp",
                "UserLabel",
                "Chip_T0_C",
                "Chip_T1_C",
                "Chip_temp_set",
                "R1",
            }
        ),
        low_memory=False,
    )
    df.columns = df.columns.str.strip()
    df["Timestamp"] = pd.to_numeric(df["Timestamp"], errors="coerce")
    df = (
        df.dropna(subset=["Timestamp"])
        .sort_values("Timestamp", kind="stable")
        .drop_duplicates("Timestamp", keep="first")
    )
    df["T_mean"] = (
        pd.to_numeric(df["Chip_T0_C"], errors="coerce")
        + pd.to_numeric(df["Chip_T1_C"], errors="coerce")
    ) / 2.0
    df["Chip_temp_set"] = pd.to_numeric(df["Chip_temp_set"], errors="coerce")
    df["R1"] = (
        pd.to_numeric(df["R1"], errors="coerce").fillna(ADC_MAX).clip(1.0, ADC_MAX)
    )
    df["logG"] = -np.log(df["R1"])
    ul = df["UserLabel"].astype("string").str.strip()
    df = df[ul.notna() & ul.str.contains(",", regex=False)]
    groups = list(df.groupby(ul, sort=False))
    if len(groups) < 3:
        return None
    series_list = []
    for _, grp in groups[:3]:
        t = grp["T_mean"].to_numpy(float)
        t_det = pd.Series(t).rolling(5, center=True, min_periods=1).mean().to_numpy()
        hs, he = longest_run(np.diff(t_det) > 0.2)
        seg = grp.iloc[hs : he + 1]
        seg = seg[(seg["T_mean"] >= 175) & (seg["T_mean"] <= 395)]
        b = pd.cut(seg[axis_col], bins=bins)
        s = seg["logG"].groupby(b, observed=True).mean()
        series_list.append(s)
    air = (series_list[0] + series_list[2]) / 2.0
    diff = (air - series_list[1]).dropna()
    return diff


def first_cross(s: pd.Series, thr: float):
    hit = s[s >= thr]
    return float(hit.index[0].mid) if len(hit) else None


for pack in ["Pack_1", "Pack_2"]:
    d = load_train70(pack)
    pos = np.where(d["y"] == "Analyte_5")[0][
        len(np.where(d["y"] == "Analyte_5")[0]) // 2
    ]
    f0, f1 = d["fn0"][pos], d["fn1"][pos]
    for axis in ("T_mean", "Chip_temp_set"):
        s0 = binned_log_r1(DATA_DIR / path_map[(pack, f0)], axis)
        s1 = binned_log_r1(DATA_DIR / path_map[(pack, f1)], axis)
        print(
            f"  {pack} [{axis:13s}] | {d['e0']}: >=0.05@{first_cross(s0, 0.05)}, >=0.10@{first_cross(s0, 0.10)}, maxT={s0.index[-1].mid:.1f} | "
            f"{d['e1']}: >=0.05@{first_cross(s1, 0.05)}, >=0.10@{first_cross(s1, 0.10)}, maxT={s1.index[-1].mid:.1f}"
        )


# --- 2. ТОЧНЫЙ СДВИГ МЕДИАН R1 (215-355 °C, нагрев) И ОТНОШЕНИЯ S2/S1 ПО КЛАССАМ (train 70%) ---
print(
    "\n=== 2. ПЕР-КЛАССОВЫЕ МЕДИАНЫ R1 (нагрев, 215-355°C) И ОТНОШЕНИЕ S2/S1 (train 70%) ==="
)
for pack in ["Pack_1", "Pack_2", "Pack_3", "Pack_4"]:
    d = load_train70(pack)
    ci = d["cols"].index("R1")
    tk = (d["grid"] >= 215) & (d["grid"] <= 355)
    msk = d["msk"]
    hm = msk[:, 1] & msk[:, 3] & msk[:, 5]
    g = d["g"][:, :, ci, :]
    ah = (g[:, 1] + g[:, 5]) / np.float32(2.0)
    lh = np.where(
        hm, np.log(np.maximum(ah, EPS_G)) - np.log(np.maximum(g[:, 3], EPS_G)), np.nan
    )
    v0 = np.nanmedian(lh[d["i0"]][:, tk], axis=1)
    v1 = np.nanmedian(lh[d["i1"]][:, tk], axis=1)
    ratios = {}
    for cls in sorted(np.unique(d["y"])):
        m = d["y"] == cls
        m0, m1 = float(np.nanmedian(v0[m])), float(np.nanmedian(v1[m]))
        ratios[cls.replace("Analyte_", "A")] = (
            round(m1 / m0, 2)
            if (cls != "air" and abs(m0) > 1e-3)
            else (round(m0, 3), round(m1, 3))
        )
    # Точный сдвиг фронта по медианам R1 (первые 70% пар)
    c_med0 = np.nanmedian(lh[d["i0"]][d["y"] == "Analyte_5"], axis=0)
    c_med1 = np.nanmedian(lh[d["i1"]][d["y"] == "Analyte_5"], axis=0)

    def grid_cross(arr, thr):
        idx = np.where(arr >= thr)[0]
        return round(float(d["grid"][idx[0]]), 1) if len(idx) else None

    print(f"  {pack} ({d['e1']}/{d['e0']}): {ratios}")
    print(
        f"     A5 фронт R1: {d['e0']} >=0.05@{grid_cross(c_med0, 0.05)} / >=0.10@{grid_cross(c_med0, 0.10)} | "
        f"{d['e1']} >=0.05@{grid_cross(c_med1, 0.05)} / >=0.10@{grid_cross(c_med1, 0.10)}"
    )


# --- 3. ПРОВЕРКА ХВОСТА A6 ПО ВРЕМЕНИ И СПАЙКОВ |x|>2 В train 70% ---
print(
    "\n=== 3. ВРЕМЯ / СПАЙКИ (train 70%): A6 медиана по четвертям времени и кол-во |x|>2 ==="
)
for pack in ["Pack_1", "Pack_2", "Pack_3", "Pack_4"]:
    d = load_train70(pack)
    X_all = make_log_xy(d, ["R1", "R2"], (215, 355))
    n_sp0 = int((np.abs(X_all[d["i0"]]).max(axis=1) > 2.0).sum())
    n_sp1 = int((np.abs(X_all[d["i1"]]).max(axis=1) > 2.0).sum())
    print(
        f"  {pack}: файлов с max|x|>2 (R1,R2, 215-355°C): {d['e0']}={n_sp0}, {d['e1']}={n_sp1}"
    )
    if pack in ("Pack_3", "Pack_4"):
        ci = d["cols"].index("R1")
        tk = (d["grid"] >= 215) & (d["grid"] <= 355)
        hm = d["msk"][:, 1] & d["msk"][:, 3] & d["msk"][:, 5]
        g = d["g"][:, :, ci, :]
        ah = (g[:, 1] + g[:, 5]) / np.float32(2.0)
        lh = np.where(
            hm,
            np.log(np.maximum(ah, EPS_G)) - np.log(np.maximum(g[:, 3], EPS_G)),
            np.nan,
        )
        m_a6 = d["y"] == "Analyte_6"
        for name, ii in [(d["e0"], d["i0"]), (d["e1"], d["i1"])]:
            amp = np.nanmedian(lh[ii[m_a6]][:, tk], axis=1)
            chunks = np.array_split(amp, 4)
            print(
                f"     {name} A6 по 4 отрезкам времени (train 70%): {[round(float(np.nanmedian(c)), 3) for c in chunks]}"
            )


# --- 4. ЧЕСТНЫЙ CV ВНУТРИ ПЕРВЫХ 70% ПАР (hold-out 30% НЕ ТРОГАЕМ!) ---
print(
    "\n=== 4. CV ВНУТРИ ПЕРВЫХ 70% ПАР (LogisticRegression, C=1.0, balanced, 5-fold по pair_id) ==="
)
EXPS = [
    ("A_all_168_395", None, (168, 395), None, False),
    ("B_R1R2_168_395", ["R1", "R2"], (168, 395), None, False),
    ("C_R1R2_215_355", ["R1", "R2"], (215, 355), None, False),
    ("D_R1R2_215_355_clip2", ["R1", "R2"], (215, 355), 2.0, False),
    ("E_R1R2_215_355_scale", ["R1", "R2"], (215, 355), None, True),
]

rows = []
for pack in ["Pack_1", "Pack_2", "Pack_3", "Pack_4"]:
    d = load_train70(pack)
    y = d["y"]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for ename, chans, win, clip_abs, do_scale in EXPS:
        use_ch = d["cols"] if chans is None else chans
        X_all = make_log_xy(d, use_ch, win, clip_abs=clip_abs)
        X0, X1 = X_all[d["i0"]], X_all[d["i1"]]
        for s_name, X_src, t_name, X_tgt in [
            (d["e0"], X0, d["e1"], X1),
            (d["e1"], X1, d["e0"], X0),
        ]:
            ba1s, ba2s = [], []
            for tr, va in skf.split(X_src, y):
                if do_scale:
                    sc = StandardScaler().fit(X_src[tr])
                    Xtr, Xv1, Xv2 = (
                        sc.transform(X_src[tr]),
                        sc.transform(X_src[va]),
                        sc.transform(X_tgt[va]),
                    )
                else:
                    Xtr, Xv1, Xv2 = X_src[tr], X_src[va], X_tgt[va]
                clf = LogisticRegression(
                    max_iter=2000, C=1.0, class_weight="balanced", random_state=SEED
                )
                clf.fit(Xtr, y[tr])
                ba1s.append(balanced_accuracy_score(y[va], clf.predict(Xv1)))
                ba2s.append(balanced_accuracy_score(y[va], clf.predict(Xv2)))
            ba1, ba2 = float(np.mean(ba1s)), float(np.mean(ba2s))
            rows.append(
                {
                    "exp": ename,
                    "pack": pack,
                    "dir": f"{s_name}->{t_name}",
                    "n70": len(y),
                    "BA1": ba1,
                    "BA2": ba2,
                    "T": 100 * (ba1 + ba2),
                }
            )

res = pd.DataFrame(rows)
print("\nСреднее по всем 4 пакам и 8 направлениям (train 70% CV):")
print(res.groupby("exp", sort=False)[["BA1", "BA2", "T"]].mean().round(3).to_string())
print("\nT по пакам (среднее 2 направлений, train 70% CV):")
print(
    res.pivot_table(index="exp", columns="pack", values="T", sort=False)
    .round(1)
    .to_string()
)
print("\nBA2 min / mean / max (train 70% CV):")
print(
    res.groupby("exp", sort=False)["BA2"]
    .agg(["min", "mean", "max"])
    .round(3)
    .to_string()
)
