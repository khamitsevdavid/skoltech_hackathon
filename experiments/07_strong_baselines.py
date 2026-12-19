from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SEED = 42
EPS_G = np.float32(1e-8)
CACHE_DIR = Path("cache")


def load_train70(pack: str):
    d = np.load(CACHE_DIR / f"{pack}_sm5.npz", allow_pickle=False)
    r_cols = list(d["r_cols"])
    c_names = list(d["common_cols"])
    ci = [r_cols.index(c) for c in c_names]
    g = d["g_segs"][:, :, ci, :]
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
    k = int(0.7 * len(y))  # СТРОГО первые 70% пар! hold-out 30% закрыт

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
    return lc, lh, grid, c_names, e0, e1, i0[:k], i1[:k], y[:k]


def make_x(lc, lh, grid, c_names, chans, win):
    ci = [c_names.index(c) for c in (c_names if chans is None else chans)]
    w = (grid >= win[0]) & (grid <= win[1])
    return (
        np.concatenate([lc[:, ci, :][:, :, w], lh[:, ci, :][:, :, w]], axis=1)
        .reshape(len(lc), -1)
        .astype(np.float64)
    )


def coral_align(Xs_tr, Xt_tr, Xt_va, reg=0.1):
    """Классический CORAL: выравнивает среднее и ковариацию неразмеченного S2[tr] к S1[tr]."""
    mu_s, mu_t = Xs_tr.mean(axis=0), Xt_tr.mean(axis=0)
    cs = np.cov(Xs_tr - mu_s, rowvar=False) + reg * np.eye(Xs_tr.shape[1])
    ct = np.cov(Xt_tr - mu_t, rowvar=False) + reg * np.eye(Xt_tr.shape[1])
    es, us = np.linalg.eigh(cs)
    et, ut = np.linalg.eigh(ct)
    s_half = (us * np.sqrt(np.maximum(es, 1e-6))) @ us.T
    t_inv_half = (ut * (1.0 / np.sqrt(np.maximum(et, 1e-6)))) @ ut.T
    W = t_inv_half @ s_half
    return (Xt_va - mu_t) @ W + mu_s


def make_model(kind: str):
    if kind.startswith("logreg_"):
        return LogisticRegression(
            max_iter=3000,
            C=float(kind.split("_")[1]),
            class_weight="balanced",
            random_state=SEED,
        )
    if kind.startswith("svc_"):
        return SVC(
            C=float(kind.split("_")[1]),
            kernel="rbf",
            gamma="scale",
            class_weight="balanced",
            random_state=SEED,
        )
    if kind == "lda":
        return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    if kind == "et":
        return ExtraTreesClassifier(
            n_estimators=300, class_weight="balanced", random_state=SEED, n_jobs=-1
        )
    raise ValueError(kind)


# (название, каналы, окно T, модель, режим адаптации)
EXPS = [
    ("01_LogReg_C1", ["R1", "R2"], (215, 355), "logreg_1.0", "src"),
    ("02_LogReg_C10", ["R1", "R2"], (215, 355), "logreg_10.0", "src"),
    ("03_LogReg_C100", ["R1", "R2"], (215, 355), "logreg_100.0", "src"),
    ("04_LDA_R1R2_215_355", ["R1", "R2"], (215, 355), "lda", "src"),
    ("05_LDA_R1R2_175_365", ["R1", "R2"], (175, 365), "lda", "src"),
    ("06_LDA_ALL_215_355", None, (215, 355), "lda", "src"),
    ("07_LDA_ALL_168_395", None, (168, 395), "lda", "src"),
    ("08_SVC_rbf_C10", ["R1", "R2"], (215, 355), "svc_10.0", "src"),
    ("09_SVC_rbf_C100", ["R1", "R2"], (215, 355), "svc_100.0", "src"),
    ("10_ExtraTrees_300", ["R1", "R2"], (215, 355), "et", "src"),
    # --- Справочные UDA (используют НЕРАЗМЕЧЕННЫЙ X_tgt[tr], метки S2 не трогаем) ---
    ("11_UDA_LogReg_C10*", ["R1", "R2"], (215, 355), "logreg_10.0", "uda_scale"),
    ("12_UDA_SVC_C10*", ["R1", "R2"], (215, 355), "svc_10.0", "uda_scale"),
    ("13_UDA_CORAL_LDA*", ["R1", "R2"], (215, 355), "lda", "coral"),
    ("14_UDA_CORAL_SVC_C10*", ["R1", "R2"], (215, 355), "svc_10.0", "coral"),
    ("15_UDA_CORAL_LR_C10*", ["R1", "R2"], (215, 355), "logreg_10.0", "coral"),
]

rows = []
for pack in ["Pack_1", "Pack_2", "Pack_3", "Pack_4"]:
    lc, lh, grid, c_names, e0, e1, i0, i1, y = load_train70(pack)
    analytes = sorted(c for c in np.unique(y) if c != "air")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    fcache = {}
    for _, chans, win, _, _ in EXPS:
        key = (tuple(chans) if chans is not None else None, win)
        if key not in fcache:
            fcache[key] = make_x(lc, lh, grid, c_names, chans, win)

    for name, chans, win, mkind, amode in EXPS:
        X = fcache[(tuple(chans) if chans is not None else None, win)]
        X0, X1 = X[i0], X[i1]
        for sn, Xs, tn, Xt in [(e0, X0, e1, X1), (e1, X1, e0, X0)]:
            ba1s, ba2s, yo, po = [], [], [], []
            for tr, va in skf.split(Xs, y):
                sc_s = StandardScaler().fit(Xs[tr])
                Xtr, Xv1 = sc_s.transform(Xs[tr]), sc_s.transform(Xs[va])
                if amode == "src":
                    Xv2 = sc_s.transform(Xt[va])
                elif amode == "uda_scale":
                    sc_t = StandardScaler().fit(Xt[tr])
                    Xv2 = sc_t.transform(Xt[va])
                elif amode == "coral":
                    sc_t = StandardScaler().fit(Xt[tr])
                    Xt_tr_s = sc_t.transform(Xt[tr])
                    Xt_va_s = sc_t.transform(Xt[va])
                    Xv2 = coral_align(Xtr, Xt_tr_s, Xt_va_s, reg=0.1)
                else:
                    raise ValueError(amode)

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
