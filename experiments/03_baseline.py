from pathlib import Path
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

SEED = 42
N_SPLITS = 5
INCLUDE_AIR = True  # True = 7 классов (с air), False = 6 классов (только Analyte_1..6)
EPS_G = np.float32(1e-8)  # ниже минимальной проводимости 1 / 10.4e6 ≈ 9.6e-8

CACHE_DIR = Path("cache")
REPORTS_DIR = Path("reports")
REPORTS_DIR.mkdir(exist_ok=True)


def load_paired(pack: str, smooth_window: int, include_air: bool = True):
    """Загружает кэш пака и возвращает только полные синхронные пары (S1 и S2)."""
    d = np.load(CACHE_DIR / f"{pack}_sm{smooth_window}.npz", allow_pickle=False)
    r_cols = list(d["r_cols"])
    c_idx = [r_cols.index(c) for c in d["common_cols"]]
    g = d["g_segs"][:, :, c_idx, :]  # (N, 6, C, 100): [p1c, p1h, p2c, p2h, p3c, p3h]
    msk = d["seg_masks"]  # (N, 6, 100)
    exp_all, lbl_all, pid_all = d["exp_id"], d["label"], d["pair_id"]

    if not include_air:
        keep = lbl_all != "air"
        g, msk = g[keep], msk[keep]
        exp_all, lbl_all, pid_all = exp_all[keep], lbl_all[keep], pid_all[keep]

    e0, e1 = sorted(np.unique(exp_all))
    meta = pd.DataFrame(
        {"idx": np.arange(len(pid_all)), "exp": exp_all, "pid": pid_all, "lbl": lbl_all}
    )
    meta = meta[meta["pid"] >= 0]
    a = meta[meta["exp"] == e0].set_index("pid")
    b = meta[meta["exp"] == e1].set_index("pid")
    pids = np.array(sorted(set(a.index) & set(b.index)))
    i0 = a.loc[pids, "idx"].to_numpy()
    i1 = b.loc[pids, "idx"].to_numpy()
    y = a.loc[pids, "lbl"].to_numpy()
    assert np.array_equal(y, b.loc[pids, "lbl"].to_numpy()), "Не совпали метки в паре!"
    return g, msk, e0, e1, i0, i1, y


def build_features(
    g: np.ndarray, msk: np.ndarray, mode: str, use_mask: bool = False
) -> np.ndarray:
    """Строит признаки: 'diff' = air - p2 (baseline) или 'log' = log(air) - log(p2)."""
    cool_m = msk[:, 0] & msk[:, 2] & msk[:, 4]
    heat_m = msk[:, 1] & msk[:, 3] & msk[:, 5]
    zero = np.float32(0.0)

    air_c = (g[:, 0] + g[:, 4]) / np.float32(2.0)
    air_h = (g[:, 1] + g[:, 5]) / np.float32(2.0)
    p2_c, p2_h = g[:, 2], g[:, 3]

    if mode == "diff":
        c_f = np.where(cool_m[:, None, :], air_c - p2_c, zero)
        h_f = np.where(heat_m[:, None, :], air_h - p2_h, zero)
    elif mode == "log":
        c_f = np.where(
            cool_m[:, None, :],
            np.log(np.maximum(air_c, EPS_G)) - np.log(np.maximum(p2_c, EPS_G)),
            zero,
        )
        h_f = np.where(
            heat_m[:, None, :],
            np.log(np.maximum(air_h, EPS_G)) - np.log(np.maximum(p2_h, EPS_G)),
            zero,
        )
    else:
        raise ValueError(f"Unknown mode: {mode}")

    if use_mask:
        parts = [
            c_f,
            cool_m[:, None, :].astype(np.float32),
            h_f,
            heat_m[:, None, :].astype(np.float32),
        ]
    else:
        parts = [c_f, h_f]

    return np.concatenate(parts, axis=1).reshape(len(g), -1)


def run_experiment(
    name: str, sw: int, mode: str, use_mask: bool, scale: bool, save_cm: bool = False
):
    rows = []
    cm_lines = []
    for pack in ["Pack_1", "Pack_2", "Pack_3", "Pack_4"]:
        g, msk, e0, e1, i0, i1, y = load_paired(pack, sw, INCLUDE_AIR)
        X_all = build_features(g, msk, mode=mode, use_mask=use_mask)
        assert np.isfinite(X_all).all(), f"NaN/inf в {pack}/{name}"
        X0, X1 = X_all[i0], X_all[i1]
        classes = sorted(np.unique(y))
        skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

        for s_name, X_src, t_name, X_tgt in [(e0, X0, e1, X1), (e1, X1, e0, X0)]:
            ba1s, ba2s = [], []
            y_oof, p1_oof, p2_oof = [], [], []
            for tr, va in skf.split(X_src, y):
                if scale:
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
                p1 = clf.predict(Xv1)
                p2 = clf.predict(Xv2)
                ba1s.append(balanced_accuracy_score(y[va], p1))
                ba2s.append(balanced_accuracy_score(y[va], p2))
                y_oof.append(y[va])
                p1_oof.append(p1)
                p2_oof.append(p2)

            ba1, ba2 = float(np.mean(ba1s)), float(np.mean(ba2s))
            y_c = np.concatenate(y_oof)
            p1_c = np.concatenate(p1_oof)
            p2_c = np.concatenate(p2_oof)
            rows.append(
                {
                    "exp": name,
                    "pack": pack,
                    "dir": f"{s_name}->{t_name}",
                    "n_pairs": len(y),
                    "BA1": round(ba1, 4),
                    "BA2": round(ba2, 4),
                    "T": round(100.0 * (ba1 + ba2), 2),
                    "prec1": round(
                        float(
                            precision_score(y_c, p1_c, average="macro", zero_division=0)
                        ),
                        4,
                    ),
                    "rec1": round(
                        float(
                            recall_score(y_c, p1_c, average="macro", zero_division=0)
                        ),
                        4,
                    ),
                    "prec2": round(
                        float(
                            precision_score(y_c, p2_c, average="macro", zero_division=0)
                        ),
                        4,
                    ),
                    "rec2": round(
                        float(
                            recall_score(y_c, p2_c, average="macro", zero_division=0)
                        ),
                        4,
                    ),
                }
            )

            if save_cm:
                cm2 = confusion_matrix(y_c, p2_c, labels=classes)
                short = [c.replace("Analyte_", "A") for c in classes]
                cm_df = pd.DataFrame(cm2, index=short, columns=short)
                cm_lines.append(
                    f"\n### {pack} {s_name}->{t_name} (BA1={ba1:.3f}, BA2={ba2:.3f}, T={100 * (ba1 + ba2):.1f})\n"
                )
                cm_lines.append("```text\n" + cm_df.to_string() + "\n```\n")

    return rows, cm_lines


if __name__ == "__main__":
    print(
        f"Versions: numpy={np.__version__}, pandas={pd.__version__}, "
        f"scipy={scipy.__version__}, sklearn={sklearn.__version__}, seed={SEED}"
    )

    configs = [
        ("baseline_sm1_diff_mask", 1, "diff", True, True, False),
        ("sm5_diff_nomask", 5, "diff", False, True, False),
        ("sm5_log_noscale", 5, "log", False, False, True),
    ]

    all_rows = []
    cm_md = ["# Confusion matrices на втором сенсоре (sm5_log_noscale)\n"]
    for cfg in configs:
        r, cm = run_experiment(*cfg)
        all_rows.extend(r)
        cm_md.extend(cm)

    res = pd.DataFrame(all_rows)
    res.to_csv(REPORTS_DIR / "baseline_metrics.csv", index=False)
    (REPORTS_DIR / "baseline_confusion_matrices.md").write_text(
        "".join(cm_md), encoding="utf-8"
    )

    print("\n=== СВОДКА ПО ВСЕМ 4 ПАКАМ И ОБОИМ НАПРАВЛЕНИЯМ ===")
    print(
        res.groupby("exp", sort=False)[["BA1", "BA2", "T", "prec2", "rec2"]]
        .mean()
        .round(3)
        .to_string()
    )

    print("\n=== ДЕТАЛИ ПО ПАКАМ (sm5_log_noscale) ===")
    print(res[res["exp"] == "sm5_log_noscale"].to_string(index=False))

    print(
        "\n=== CONFUSION MATRICES (sm5_log_noscale, строки=истина, столбцы=предсказание) ==="
    )
    print("".join(cm_md))
    print(
        "Сохранено в reports/baseline_metrics.csv и reports/baseline_confusion_matrices.md"
    )
