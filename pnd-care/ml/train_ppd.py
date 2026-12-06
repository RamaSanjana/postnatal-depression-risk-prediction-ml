"""
Train the postnatal-depression risk model on the Bangladesh PPD dataset.

Outcome : EPDS >= 13 (probable postnatal depression)
Inputs  : sociodemographic, family, health, pregnancy, birth and newborn factors
          (the EPDS / PHQ-9 scores are excluded so the model cannot copy the label)

Steps
  1. Compare 7 models with repeated stratified 5-fold CV (5 x 5 = 25 folds) and
     nested grid search, all features.
  2. Feature-count experiment for the best model: top-K features are chosen
     INSIDE each training fold (Random-Forest importance), so the reported AUC
     includes the selection step and is not optimistic.
  3. Pick the smallest K whose AUC is within 0.01 of the best K -> shorter form.
  4. Final model on the chosen K features, sigmoid-calibrated, saved with the
     answer options for every question.

Run:  python ml/train_ppd.py      -> ml/artifacts/ppd_model.joblib, ppd_metrics.json, ppd_fig_*.png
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
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from ppd_data import column_types, load, to_object, xy

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parent / "artifacts"
OUT.mkdir(exist_ok=True)
SEED = 42
K_GRID = [8, 12, 16, 20, 25, None]  # None = all features
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def prep(cols_num, cols_cat):
    t = []
    if cols_num:
        t.append(("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), cols_num))
    if cols_cat:
        t.append(("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                                   ("oh", OneHotEncoder(handle_unknown="ignore"))]), cols_cat))
    return ColumnTransformer(t)


def models():
    return {
        "Logistic Regression": (LogisticRegression(max_iter=3000), {"clf__C": [0.03, 0.1, 1]}),
        "SVM (RBF)": (SVC(probability=True, random_state=SEED), {"clf__C": [0.5, 2], "clf__gamma": ["scale", 0.01]}),
        "Decision Tree": (DecisionTreeClassifier(random_state=SEED), {"clf__max_depth": [3, 5, 8]}),
        "Random Forest": (RandomForestClassifier(n_estimators=400, random_state=SEED, n_jobs=-1),
                          {"clf__max_depth": [None, 8], "clf__min_samples_leaf": [1, 4]}),
        "XGBoost": (XGBClassifier(n_estimators=300, learning_rate=0.05, eval_metric="logloss",
                                  random_state=SEED, n_jobs=-1),
                    {"clf__max_depth": [2, 4], "clf__subsample": [0.8, 1.0]}),
        "KNN": (KNeighborsClassifier(), {"clf__n_neighbors": [11, 21, 41]}),
        "MLP": (MLPClassifier(max_iter=2000, early_stopping=True, random_state=SEED),
                {"clf__hidden_layer_sizes": [(32,), (64, 32)], "clf__alpha": [1e-3, 1e-1]}),
    }


def metrics_at(y, p, thr=0.5):
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"auc": roc_auc_score(y, p), "accuracy": accuracy_score(y, pred), "f1": f1_score(y, pred),
            "sensitivity": tp / (tp + fn), "specificity": tn / (tn + fp), "brier": brier_score_loss(y, p)}


def ci95(x):
    m, s = np.mean(x), np.std(x, ddof=1)
    h = stats.t.ppf(0.975, len(x) - 1) * s / np.sqrt(len(x))
    return [float(m - h), float(m + h)]


def corrected_ttest(a, b, n_train, n_test):
    d = np.asarray(a) - np.asarray(b)
    var = np.var(d, ddof=1)
    if var == 0:
        return 1.0
    t = d.mean() / np.sqrt((1 / len(d) + n_test / n_train) * var)
    return float(2 * stats.t.sf(abs(t), df=len(d) - 1))


def rank_features(X, y):
    """Rank original columns by summed Random-Forest impurity importance of their one-hot parts."""
    num, cat = column_types(X)
    pipe = Pipeline([("prep", prep(num, cat)),
                     ("clf", RandomForestClassifier(n_estimators=400, random_state=SEED, n_jobs=-1))])
    pipe.fit(X, y)
    names = pipe.named_steps["prep"].get_feature_names_out()
    imp = pipe.named_steps["clf"].feature_importances_
    score = {c: 0.0 for c in X.columns}
    for n, v in zip(names, imp):
        raw = n.split("__", 1)[1]
        col = raw if raw in score else next(c for c in cat if raw.startswith(c + "_"))
        score[col] += v
    return sorted(score, key=score.get, reverse=True), score


def fit_eval(est, grid, X, y, tr, te):
    num, cat = column_types(X)
    pipe = Pipeline([("prep", prep(num, cat)), ("clf", clone(est))])
    gs = GridSearchCV(pipe, grid, scoring="roc_auc", cv=StratifiedKFold(5, shuffle=True, random_state=SEED), n_jobs=-1)
    gs.fit(X.iloc[tr], y[tr])
    return gs.predict_proba(X.iloc[te])[:, 1], gs.best_params_


def main():
    t0 = time.time()
    d = load()
    X, y = xy(d)
    X = to_object(X)
    print(f"rows={len(X)} features={X.shape[1]} positives(EPDS>=13)={y.mean():.1%}")
    folds = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED).split(X, y))

    # ---- 1. model comparison, all features
    results, oof = {}, {}
    for name, (est, grid) in models().items():
        rows, ps, cnt, params = [], np.zeros(len(y)), np.zeros(len(y)), []
        for tr, te in folds:
            p, bp = fit_eval(est, grid, X, y, tr, te)
            rows.append(metrics_at(y[te], p)); ps[te] += p; cnt[te] += 1
            params.append(json.dumps(bp, sort_keys=True, default=str))
        f = pd.DataFrame(rows)
        oof[name] = ps / cnt
        results[name] = {"mean": f.mean().to_dict(), "std": f.std(ddof=1).to_dict(),
                         "auc_ci95": ci95(f["auc"]), "fold_auc": f["auc"].tolist(),
                         "params": json.loads(pd.Series(params).mode()[0])}
        print(f"  {name:20s} AUC {f['auc'].mean():.3f} ± {f['auc'].std():.3f}  acc {f['accuracy'].mean():.3f}"
              f"  sens {f['sensitivity'].mean():.3f}  spec {f['specificity'].mean():.3f}")
    best = max(results, key=lambda n: results[n]["mean"]["auc"])
    n_te = len(y) // 5
    for n in results:
        results[n]["p_vs_best"] = None if n == best else corrected_ttest(
            results[best]["fold_auc"], results[n]["fold_auc"], len(y) - n_te, n_te)
    print(f"Best (all features): {best}")

    # ---- 2. how many questions do we need? (selection inside each fold)
    est, grid = models()[best]
    k_res = {}
    for K in K_GRID:
        aucs = []
        for tr, te in folds:
            cols = list(X.columns) if K is None else rank_features(X.iloc[tr], y[tr])[0][:K]
            p, _ = fit_eval(est, grid, X[cols], y, tr, te)
            aucs.append(roc_auc_score(y[te], p))
        k_res["all" if K is None else K] = {"auc": float(np.mean(aucs)), "std": float(np.std(aucs, ddof=1)),
                                           "ci95": ci95(aucs)}
        print(f"  K={'all' if K is None else K:>3}: AUC {np.mean(aucs):.3f} ± {np.std(aucs):.3f}")
    top = max(v["auc"] for v in k_res.values())
    chosen_k = min((k for k in k_res if k != "all" and k_res[k]["auc"] >= top - 0.01), default="all")
    ranking, importance = rank_features(X, y)
    features = list(X.columns) if chosen_k == "all" else ranking[:chosen_k]
    print(f"Chosen K={chosen_k}: {features}")

    # ---- 3. final calibrated model
    num, cat = column_types(X[features])
    pipe = Pipeline([("prep", prep(num, cat)), ("clf", clone(est))]).set_params(**results[best]["params"])
    final = CalibratedClassifierCV(pipe, method="sigmoid", cv=5).fit(X[features], y)

    options = {c: sorted(X[c].dropna().unique().tolist()) for c in cat}
    num_range = {c: [int(X[c].min()), int(X[c].max())] for c in num}
    reference = {c: (X[c].mode()[0] if c in cat else float(X[c].median())) for c in features}
    joblib.dump({"model": final, "features": features, "categorical": cat, "numeric": num,
                 "options": options, "numeric_range": num_range, "reference": reference,
                 "model_name": best, "params": results[best]["params"], "target": "EPDS >= 13"},
                OUT / "ppd_model.joblib")

    report = {
        "dataset": {"source": "Mendeley Data doi:10.17632/4nznnrk8cg.2", "rows": int(len(X)),
                    "candidate_features": int(X.shape[1]), "positive_rate": float(y.mean()),
                    "label": "EPDS >= 13", "duplicates": int(load().duplicated().sum())},
        "cv": {"scheme": "Repeated stratified 5-fold (5x5=25 folds), nested 5-fold grid search", "results": results},
        "best_model": best, "feature_count_experiment": k_res, "chosen_k": chosen_k,
        "features": features, "importance": {c: float(importance[c]) for c in ranking},
        "seconds": round(time.time() - t0, 1),
    }
    (OUT / "ppd_metrics.json").write_text(json.dumps(report, indent=2, default=float))
    figures(report, oof, y, best)
    print(f"Done in {report['seconds']}s")


def style(ax, title):
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=10)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.set_axisbelow(True)


def figures(r, oof, y, best):
    res = r["cv"]["results"]
    order = sorted(res, key=lambda n: res[n]["mean"]["auc"])
    fig, ax = plt.subplots(figsize=(8, 4))
    m = [res[n]["mean"]["auc"] for n in order]
    ax.barh(order, m, xerr=[[m[i] - res[n]["auc_ci95"][0] for i, n in enumerate(order)],
                            [res[n]["auc_ci95"][1] - m[i] for i, n in enumerate(order)]],
            color=[C[1] if n == best else C[0] for n in order], height=0.55, edgecolor="white", linewidth=2,
            error_kw={"ecolor": INK2, "capsize": 3})
    for i, n in enumerate(order):
        ax.text(res[n]["auc_ci95"][1] + 0.008, i, f"{m[i]:.3f}", va="center", color=INK, fontsize=9)
    ax.set_xlim(0.5, 1.0); ax.set_xlabel("Mean ROC AUC (95% CI), 25 CV folds", color=INK2)
    ax.grid(axis="x", color=GRID)
    style(ax, "Predicting EPDS ≥ 13 from risk factors (Bangladesh PPD data)")
    fig.tight_layout(); fig.savefig(OUT / "ppd_fig_models.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    for i, n in enumerate(res):
        fpr, tpr, _ = roc_curve(y, oof[n])
        ax.plot(fpr, tpr, color=C[i], lw=2.2 if n == best else 1.3, label=f"{n} ({roc_auc_score(y, oof[n]):.2f})")
    ax.plot([0, 1], [0, 1], ls="--", color=GRID)
    ax.set_xlabel("False positive rate", color=INK2); ax.set_ylabel("True positive rate", color=INK2)
    ax.legend(frameon=False, fontsize=8, loc="lower right"); ax.grid(color=GRID)
    style(ax, "ROC curves (out-of-fold)")
    fig.tight_layout(); fig.savefig(OUT / "ppd_fig_roc.png", dpi=160); plt.close(fig)

    ks = list(r["feature_count_experiment"])
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    vals = [r["feature_count_experiment"][k]["auc"] for k in ks]
    ax.plot([str(k) for k in ks], vals, color=C[0], lw=2, marker="o", ms=8, markeredgecolor="white", markeredgewidth=2)
    ci = np.array([r["feature_count_experiment"][k]["ci95"] for k in ks])
    ax.fill_between(range(len(ks)), ci[:, 0], ci[:, 1], color=C[0], alpha=0.12, linewidth=0)
    ax.axvline(ks.index(r["chosen_k"]), color=C[1], ls="--", lw=1.2)
    ax.text(ks.index(r["chosen_k"]) + 0.08, min(vals) - 0.004, f"chosen: {r['chosen_k']}", color=INK, fontsize=9)
    ax.set_xlabel("Number of questions (selected inside each training fold)", color=INK2)
    ax.set_ylabel("ROC AUC", color=INK2); ax.grid(axis="y", color=GRID)
    style(ax, f"How many questions are needed? ({best})")
    fig.tight_layout(); fig.savefig(OUT / "ppd_fig_k.png", dpi=160); plt.close(fig)

    imp = r["importance"]; top = list(imp)[:15][::-1]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.barh(top, [imp[t] for t in top], color=[C[0] if t in r["features"] else "#b9b8b2" for t in top],
            height=0.6, edgecolor="white", linewidth=2)
    ax.set_xlabel("Random-Forest importance (blue = used in the website form)", color=INK2)
    ax.grid(axis="x", color=GRID)
    style(ax, "Top 15 risk factors")
    fig.tight_layout(); fig.savefig(OUT / "ppd_fig_importance.png", dpi=160); plt.close(fig)

    cm = confusion_matrix(y, (oof[best] >= 0.5).astype(int))
    fig, ax = plt.subplots(figsize=(4.4, 4))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha="center", va="center", color="white" if v > cm.max() / 2 else INK, fontsize=13)
    ax.set_xticks([0, 1], ["EPDS < 13", "EPDS ≥ 13"]); ax.set_yticks([0, 1], ["EPDS < 13", "EPDS ≥ 13"])
    ax.set_xlabel("Predicted", color=INK2); ax.set_ylabel("Actual", color=INK2)
    ax.set_title(f"Confusion matrix – {best} (all features)", loc="left", fontsize=11, color=INK)
    fig.tight_layout(); fig.savefig(OUT / "ppd_fig_confusion.png", dpi=160); plt.close(fig)


if __name__ == "__main__":
    main()
