"""
Improved training pipeline for the postnatal symptom dataset.

What this fixes compared with the base paper (Godswill-Oguzie & Iqbal, Sci 2026):
  1. Duplicate leakage  - 1,503 rows contain only ~326 unique answer patterns.
                          A random split puts copies of training rows in the test
                          set, inflating AUC to ~0.99. We deduplicate first.
  2. Encoding           - LabelEncoder assigns alphabetical codes (No=0, Sometimes=1,
                          Yes=2, "Two or more days a week"=1, ...). The answer
                          categories are not reliably ordered in this data, so we
                          one-hot encode instead.
  3. Missing values     - imputed inside the CV pipeline instead of dropping rows.
  4. Evaluation         - repeated stratified 5-fold CV (5 x 5 = 25 folds) with
                          nested hyper-parameter search, 95% CIs, and a corrected
                          resampled t-test between the best model and each other
                          model (the paper lists significance testing as future work).
  5. Probabilities      - the deployed model is calibrated (sigmoid), so the
                          percentage shown on the website is a meaningful probability.

Target: "Feeling anxious" (Yes = 1). This is the only outcome column in the
dataset. It is NOT a PND diagnosis - the website uses the EPDS for the PND screen
and shows this model's probability as a supplementary symptom-pattern risk.

Run:  python ml/train.py
Outputs go to ml/artifacts/.
"""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix,
                             f1_score, roc_auc_score, roc_curve)
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold,
                                     StratifiedKFold, train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "data" / "post_natal_data.csv"
OUT = ROOT / "artifacts"
OUT.mkdir(exist_ok=True)
SEED = 42

TARGET = "Feeling anxious"
FEATURES = [
    "Age",
    "Feeling sad or Tearful",
    "Irritable towards baby & partner",
    "Trouble sleeping at night",
    "Problems concentrating or making decision",
    "Overeating or loss of appetite",
    "Feeling of guilt",
    "Problems of bonding with baby",
    "Suicide attempt",
]
# Allowed answers per question - the website form uses exactly these.
CATEGORIES = {
    "Age": ["25-30", "30-35", "35-40", "40-45", "45-50"],
    "Feeling sad or Tearful": ["No", "Sometimes", "Yes"],
    "Irritable towards baby & partner": ["No", "Sometimes", "Yes"],
    "Trouble sleeping at night": ["No", "Two or more days a week", "Yes"],
    "Problems concentrating or making decision": ["No", "Often", "Yes"],
    "Overeating or loss of appetite": ["No", "Not at all", "Yes"],
    "Feeling of guilt": ["No", "Maybe", "Yes"],
    "Problems of bonding with baby": ["No", "Sometimes", "Yes"],
    "Suicide attempt": ["No", "Not interested to say", "Yes"],
}

# Palette (validated categorical slots, light mode)
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def preprocessor() -> ColumnTransformer:
    return ColumnTransformer([(
        "cat",
        Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(categories=[CATEGORIES[f] for f in FEATURES],
                                     handle_unknown="ignore")),
        ]),
        FEATURES,
    )])


def models() -> dict[str, tuple[object, dict]]:
    """name -> (estimator, param grid for nested search)."""
    return {
        "Logistic Regression": (LogisticRegression(max_iter=2000),
                                {"clf__C": [0.1, 1, 10]}),
        "SVM (RBF)": (SVC(probability=True, random_state=SEED),
                      {"clf__C": [1, 10], "clf__gamma": ["scale", 0.1]}),
        "Decision Tree": (DecisionTreeClassifier(random_state=SEED),
                          {"clf__max_depth": [4, 8, None]}),
        "Random Forest": (RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1),
                          {"clf__max_depth": [None, 8], "clf__min_samples_leaf": [1, 3]}),
        "XGBoost": (XGBClassifier(n_estimators=300, learning_rate=0.05, eval_metric="logloss",
                                  random_state=SEED, n_jobs=-1),
                    {"clf__max_depth": [3, 5], "clf__subsample": [0.8, 1.0]}),
        "KNN": (KNeighborsClassifier(), {"clf__n_neighbors": [5, 11, 21]}),
        "MLP": (MLPClassifier(max_iter=2000, early_stopping=True, random_state=SEED),
                {"clf__hidden_layer_sizes": [(50,), (100, 50), (100, 100, 50)],
                 "clf__alpha": [1e-4, 1e-2]}),
    }


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = pd.read_csv(DATA).drop(columns=["Timestamp"])
    raw.columns = [c.strip() for c in raw.columns]
    for c in raw.columns:
        raw[c] = raw[c].astype("string").str.strip()
    unique = raw.drop_duplicates().reset_index(drop=True)
    return raw, unique


def xy(df: pd.DataFrame):
    X = df[FEATURES].astype(object).where(df[FEATURES].notna(), np.nan)
    y = (df[TARGET] == "Yes").astype(int).to_numpy()
    return X, y


def metrics_at(y, p, thr=0.5) -> dict:
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "auc": roc_auc_score(y, p),
        "accuracy": accuracy_score(y, pred),
        "f1": f1_score(y, pred, zero_division=0),
        "sensitivity": tp / (tp + fn) if tp + fn else 0.0,
        "specificity": tn / (tn + fp) if tn + fp else 0.0,
        "brier": brier_score_loss(y, p),
    }


def corrected_ttest(a: np.ndarray, b: np.ndarray, n_train: int, n_test: int) -> float:
    """Nadeau & Bengio corrected resampled t-test (two-sided p-value)."""
    d = a - b
    k = len(d)
    var = np.var(d, ddof=1)
    if var == 0:
        return 1.0
    t = d.mean() / np.sqrt((1 / k + n_test / n_train) * var)
    return float(2 * stats.t.sf(abs(t), df=k - 1))


def ci95(x: np.ndarray) -> list[float]:
    m, s = x.mean(), x.std(ddof=1)
    h = stats.t.ppf(0.975, len(x) - 1) * s / np.sqrt(len(x))
    return [float(m - h), float(m + h)]


def paper_protocol(raw: pd.DataFrame) -> dict:
    """Reproduce the base paper's setup (dropna, random 80/20, duplicates kept)."""
    df = raw.dropna()
    X, y = xy(df)
    out = {"rows": int(len(df)), "splits": []}
    for s in range(5):
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=s, stratify=y)
        seen = set(map(tuple, Xtr.astype(str).to_numpy()))
        leak = float(np.mean([tuple(r) in seen for r in Xte.astype(str).to_numpy()]))
        m = Pipeline([("prep", preprocessor()),
                      ("clf", MLPClassifier((100, 100, 50), max_iter=2000, random_state=SEED))])
        m.fit(Xtr, ytr)
        out["splits"].append({"auc": float(roc_auc_score(yte, m.predict_proba(Xte)[:, 1])),
                              "test_rows_seen_in_train": leak})
    out["mean_auc"] = float(np.mean([s["auc"] for s in out["splits"]]))
    out["mean_leak"] = float(np.mean([s["test_rows_seen_in_train"] for s in out["splits"]]))
    return out


def main():
    t0 = time.time()
    raw, df = load()
    X, y = xy(df)
    print(f"raw rows={len(raw)}  unique rows={len(df)}  positives={y.mean():.1%}")

    print("Reproducing paper protocol (duplicates kept)...")
    paper = paper_protocol(raw)
    print(f"  paper-style MLP AUC={paper['mean_auc']:.3f}, test rows already in train={paper['mean_leak']:.0%}")

    outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)
    folds = list(outer.split(X, y))
    results, oof = {}, {}
    for name, (est, grid) in models().items():
        fold_scores, prob_sum, prob_cnt = [], np.zeros(len(y)), np.zeros(len(y))
        chosen = []
        for tr, te in folds:
            pipe = Pipeline([("prep", preprocessor()), ("clf", clone(est))])
            gs = GridSearchCV(pipe, grid, scoring="roc_auc",
                              cv=StratifiedKFold(5, shuffle=True, random_state=SEED), n_jobs=-1)
            gs.fit(X.iloc[tr], y[tr])
            p = gs.predict_proba(X.iloc[te])[:, 1]
            fold_scores.append(metrics_at(y[te], p))
            prob_sum[te] += p
            prob_cnt[te] += 1
            chosen.append(json.dumps(gs.best_params_, sort_keys=True, default=str))
        fs = pd.DataFrame(fold_scores)
        oof[name] = prob_sum / prob_cnt
        results[name] = {
            "mean": fs.mean().to_dict(),
            "std": fs.std(ddof=1).to_dict(),
            "auc_ci95": ci95(fs["auc"].to_numpy()),
            "fold_auc": fs["auc"].tolist(),
            "most_chosen_params": json.loads(pd.Series(chosen).mode()[0]),
        }
        print(f"  {name:20s} AUC {fs['auc'].mean():.3f} ± {fs['auc'].std():.3f}  "
              f"acc {fs['accuracy'].mean():.3f}  sens {fs['sensitivity'].mean():.3f}  "
              f"spec {fs['specificity'].mean():.3f}")

    best = max(results, key=lambda n: results[n]["mean"]["auc"])
    n_te = len(y) // 5
    for name in results:
        results[name]["p_vs_best"] = (None if name == best else corrected_ttest(
            np.array(results[best]["fold_auc"]), np.array(results[name]["fold_auc"]),
            len(y) - n_te, n_te))
    print(f"Best model by mean CV AUC: {best}")

    # ---- Final model: best estimator + best params, calibrated, fit on all unique rows
    est, _ = models()[best]
    final_pipe = Pipeline([("prep", preprocessor()), ("clf", clone(est))])
    final_pipe.set_params(**results[best]["most_chosen_params"])
    final = CalibratedClassifierCV(final_pipe, method="sigmoid", cv=5)
    final.fit(X, y)

    # Permutation-free importance: drop-column-group AUC loss on OOF is costly; use
    # a simple, explainable proxy - per-answer positive rate vs overall rate.
    importance = []
    base = y.mean()
    for f in FEATURES:
        rates = df.groupby(f)[TARGET].apply(lambda s: float((s == "Yes").mean())).to_dict()
        spread = max(rates.values()) - min(rates.values())
        importance.append({"feature": f, "spread": spread, "rates": rates})
    importance.sort(key=lambda d: -d["spread"])

    joblib.dump({"model": final, "features": FEATURES, "categories": CATEGORIES,
                 "model_name": best, "target": TARGET}, OUT / "model.joblib")

    report = {
        "dataset": {"raw_rows": int(len(raw)), "unique_rows": int(len(df)),
                    "duplicate_rows": int(len(raw) - len(df)),
                    "missing_cells": {k: int(v) for k, v in raw.isna().sum().items() if v},
                    "positive_rate": float(base)},
        "paper_protocol": paper,
        "cv": {"scheme": "Repeated stratified 5-fold (5 repeats, 25 folds), nested 5-fold grid search",
               "results": results},
        "best_model": best,
        "final_model": {"name": best, "calibration": "sigmoid (5-fold)",
                        "params": results[best]["most_chosen_params"]},
        "answer_level_rates": importance,
        "seconds": round(time.time() - t0, 1),
    }
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2, default=float))
    make_figures(report, oof, y, best)
    print(f"Done in {report['seconds']}s -> {OUT}")


def style(ax, title):
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=10)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def make_figures(report, oof, y, best):
    # 1. Paper protocol vs honest evaluation
    fig, ax = plt.subplots(figsize=(7, 3.6))
    names = list(report["cv"]["results"])
    honest = [report["cv"]["results"][n]["mean"]["auc"] for n in names]
    ax.bar(["Paper protocol\n(MLP, duplicates kept)", f"Honest CV\n(MLP, unique rows)",
            f"Honest CV\n(best: {best})"],
           [report["paper_protocol"]["mean_auc"], report["cv"]["results"]["MLP"]["mean"]["auc"],
            report["cv"]["results"][best]["mean"]["auc"]],
           color=[C[1], C[0], C[0]], width=0.5, edgecolor="white", linewidth=2)
    for i, v in enumerate([report["paper_protocol"]["mean_auc"], report["cv"]["results"]["MLP"]["mean"]["auc"],
                           report["cv"]["results"][best]["mean"]["auc"]]):
        ax.text(i, v + 0.015, f"{v:.2f}", ha="center", color=INK, fontsize=10)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("ROC AUC", color=INK2)
    style(ax, "Duplicate leakage inflates the paper's AUC")
    fig.tight_layout()
    fig.savefig(OUT / "fig_leakage.png", dpi=160)
    plt.close(fig)

    # 2. Model comparison with CI
    fig, ax = plt.subplots(figsize=(8, 4))
    order = sorted(names, key=lambda n: report["cv"]["results"][n]["mean"]["auc"])
    m = [report["cv"]["results"][n]["mean"]["auc"] for n in order]
    lo = [m[i] - report["cv"]["results"][n]["auc_ci95"][0] for i, n in enumerate(order)]
    hi = [report["cv"]["results"][n]["auc_ci95"][1] - m[i] for i, n in enumerate(order)]
    ax.barh(order, m, xerr=[lo, hi], color=[C[1] if n == best else C[0] for n in order],
            height=0.55, edgecolor="white", linewidth=2, error_kw={"ecolor": INK2, "capsize": 3})
    for i, n in enumerate(order):
        ax.text(report["cv"]["results"][n]["auc_ci95"][1] + 0.008, i, f"{m[i]:.3f}",
                va="center", color=INK, fontsize=9)
    ax.set_xlim(0.5, 1.0)
    ax.set_xlabel("Mean ROC AUC (95% CI), 25 CV folds", color=INK2)
    style(ax, "Model comparison on deduplicated data")
    ax.grid(axis="x", color=GRID)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(OUT / "fig_models.png", dpi=160)
    plt.close(fig)

    # 3. ROC curves from out-of-fold predictions
    fig, ax = plt.subplots(figsize=(6, 5))
    for i, n in enumerate(names):
        fpr, tpr, _ = roc_curve(y, oof[n])
        ax.plot(fpr, tpr, color=C[i], lw=2 if n == best else 1.4,
                label=f"{n} ({roc_auc_score(y, oof[n]):.2f})")
    ax.plot([0, 1], [0, 1], ls="--", color=GRID)
    ax.set_xlabel("False positive rate", color=INK2)
    ax.set_ylabel("True positive rate", color=INK2)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    style(ax, "ROC curves (out-of-fold, averaged)")
    fig.tight_layout()
    fig.savefig(OUT / "fig_roc.png", dpi=160)
    plt.close(fig)

    # 4. Confusion matrix of best model (OOF, threshold 0.5)
    cm = confusion_matrix(y, (oof[best] >= 0.5).astype(int))
    fig, ax = plt.subplots(figsize=(4.4, 4))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha="center", va="center",
                color="white" if v > cm.max() / 2 else INK, fontsize=13)
    ax.set_xticks([0, 1], ["Not anxious", "Anxious"])
    ax.set_yticks([0, 1], ["Not anxious", "Anxious"])
    ax.set_xlabel("Predicted", color=INK2)
    ax.set_ylabel("Actual", color=INK2)
    ax.set_title(f"Confusion matrix - {best}", loc="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "fig_confusion.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
