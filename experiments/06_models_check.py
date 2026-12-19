from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

SEED = 42
EPS_G = np.float32(1e-8)
CACHE_DIR = Path("cache")


def load_train70(pack: str):
    d = np.load(CACHE_DIR / f"{pack}_sm5.npz", allow_pickle=False)
    r_cols = list(d["r_cols"])
    ci = [r_cols.index(c) for c in ["R1", "R2"]]
    g = d["g_segs"][:, :, ci, :]  # (N, 6, 2, 100)
    msk = d["seg_masks"]
    grid = d["grid"]
    exp_all, lbl_all, pid_all, ts_all = (
        d["exp_id"],
        d["label"],
        d["pair_id"],
        d["ts_min"],
    )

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
    i0, i1, y = i0[order], i1[order], y[order]
    k = int(0.7 * len(y))  # СТРОГО первые 70% пар! hold-out 30% не открываем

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
    w = (grid >= 215.0) & (grid <= 355.0)
    return lc[:, :, w], lh[:, :, w], e0, e1, i0[:k], i1[:k], y[:k]


def build_x(lc, lh, feat: str) -> np.ndarray:
    if feat == "base":
        parts = [lc, lh]
    elif feat == "smooth3":
        parts = [
            uniform_filter1d(lc, size=3, axis=2, mode="nearest"),
            uniform_filter1d(lh, size=3, axis=2, mode="nearest"),
        ]
    elif feat == "deriv":
        parts = [lc, lh, np.gradient(lc, axis=2), np.gradient(lh, axis=2)]
    elif feat == "deriv_only":
        lc_s = uniform_filter1d(lc, size=3, axis=2, mode="nearest")
        lh_s = uniform_filter1d(lh, size=3, axis=2, mode="nearest")
        parts = [np.gradient(lc_s, axis=2), np.gradient(lh_s, axis=2)]
    else:
        raise ValueError(feat)
    return np.concatenate(parts, axis=1).reshape(len(lc), -1)


def make_model(kind: str):
    if kind.startswith("logreg_"):
        c = float(kind.split("_")[1])
        return LogisticRegression(
            max_iter=2000, C=c, class_weight="balanced", random_state=SEED
        )
    if kind == "lda":
        return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    raise ValueError(kind)


EXPS = [
    ("1_LogReg_C1.0", "base", "logreg_1.0", "src"),
    ("2_LogReg_C0.1", "base", "logreg_0.1", "src"),
    ("3_LogReg_C0.01", "base", "logreg_0.01", "src"),
    ("4_LogReg_C0.1_smooth3", "smooth3", "logreg_0.1", "src"),
    ("5_LogReg_C0.1_plus_deriv", "deriv", "logreg_0.1", "src"),
    ("6_LogReg_C0.1_deriv_only", "deriv_only", "logreg_0.1", "src"),
    ("7_LDA_shrink", "base", "lda", "src"),
    ("8_UDA_LogReg_C0.1*", "base", "logreg_0.1", "uda"),  # *неразмеченный S2[tr]
    ("9_UDA_LDA_shrink*", "base", "lda", "uda"),  # *неразмеченный S2[tr]
]

rows = []
for pack in ["Pack_1", "Pack_2", "Pack_3", "Pack_4"]:
    lc, lh, e0, e1, i0, i1, y = load_train70(pack)
    analytes = sorted(c for c in np.unique(y) if c != "air")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    fcache = {f: build_x(lc, lh, f) for f in sorted({e[1] for e in EXPS})}

    for name, feat, mkind, smode in EXPS:
        X = fcache[feat]
        X0, X1 = X[i0], X[i1]
        for sn, Xs, tn, Xt in [(e0, X0, e1, X1), (e1, X1, e0, X0)]:
            ba1s, ba2s, yo, po = [], [], [], []
            for tr, va in skf.split(Xs, y):
                sc_s = StandardScaler().fit(Xs[tr])
                Xtr, Xv1 = sc_s.transform(Xs[tr]), sc_s.transform(Xs[va])
                if smode == "uda":
                    sc_t = StandardScaler().fit(Xt[tr])
                    Xv2 = sc_t.transform(Xt[va])
                else:
                    Xv2 = sc_s.transform(Xt[va])
                clf = make_model(mkind)
                clf.fit(Xtr, y[tr])
                p2 = clf.predict(Xv2)
                ba1s.append(balanced_accuracy_score(y[va], clf.predict(Xv1)))
                ba2s.append(balanced_accuracy_score(y[va], p2))
                yo.append(y[va])
                po.append(p2)
            ba1, ba2 = float(np.mean(ba1s)), float(np.mean(ba2s))
            ba2_a = float(
                recall_score(
                    np.concatenate(yo),
                    np.concatenate(po),
                    labels=analytes,
                    average="macro",
                    zero_division=0,
                )
            )
            rows.append(
                {
                    "exp": name,
                    "pack": pack,
                    "dir": f"{sn}->{tn}",
                    "BA1": ba1,
                    "BA2": ba2,
                    "BA2_A1_6": ba2_a,
                    "T": 100 * (ba1 + ba2),
                }
            )

res = pd.DataFrame(rows)
print("=== СРЕДНЕЕ ПО ВСЕМ 4 ПАКАМ И 8 НАПРАВЛЕНИЯМ (train 70% CV) ===")
print(
    res.groupby("exp", sort=False)[["BA1", "BA2", "BA2_A1_6", "T"]]
    .mean()
    .round(3)
    .to_string()
)
print("\n=== T ПО ПАКАМ (train 70% CV) ===")
print(
    res.pivot_table(index="exp", columns="pack", values="T", sort=False)
    .round(1)
    .to_string()
)
print("\n=== MIN / MEAN / MAX BA2 (train 70% CV) ===")
print(
    res.groupby("exp", sort=False)["BA2"]
    .agg(["min", "mean", "max"])
    .round(3)
    .to_string()
)
