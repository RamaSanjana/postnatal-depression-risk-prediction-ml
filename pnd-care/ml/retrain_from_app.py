"""
Retrain the PND risk model with data collected by the website.

Every assessment stores the same risk-factor answers the model uses AND a
validated EPDS score, so each new check is a labelled example (EPDS >= 13).
This script combines the Bangladesh dataset with the website's assessments
(first check per user only, to avoid counting one mother many times) and
reports cross-validated AUC.

Run from the project root:
    python ml/retrain_from_app.py           # evaluate only
    python ml/retrain_from_app.py --save    # also overwrite ml/artifacts/ppd_model.joblib
"""
import json
import sqlite3
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ppd_data import EPDS_CUTOFF, load, to_object, xy  # noqa: E402
from train_ppd import models, prep  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "backend" / "pndcare.db"
BUNDLE = ROOT / "ml" / "artifacts" / "ppd_model.joblib"


def main():
    b = joblib.load(BUNDLE)
    feats = b["features"]
    X0, y0 = xy(load())
    X0 = to_object(X0)[feats]

    con = sqlite3.connect(DB)
    app = pd.read_sql("""SELECT user_id, risk_answers, epds_score FROM assessments
                         WHERE id IN (SELECT MIN(id) FROM assessments GROUP BY user_id)""", con)
    print(f"Bangladesh rows: {len(X0)}   website mothers: {len(app)}")
    if len(app):
        Xa = to_object(pd.DataFrame(app["risk_answers"].map(json.loads).tolist())[feats])
        X = pd.concat([X0, Xa], ignore_index=True)
        y = list(y0) + list((app["epds_score"] >= EPDS_CUTOFF).astype(int))
    else:
        X, y = X0, list(y0)

    est, _ = models()[b["model_name"]]
    num = [c for c in feats if c in b["numeric"]]
    pipe = Pipeline([("prep", prep(num, [c for c in feats if c not in num])), ("clf", clone(est))])
    pipe.set_params(**b.get("params", {}))
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)
    auc = cross_val_score(pipe, X, y, cv=cv, scoring="roc_auc")
    print(f"n={len(y)}  CV AUC={auc.mean():.3f} ± {auc.std():.3f}")
    if "--save" in sys.argv:
        b["model"] = CalibratedClassifierCV(pipe, method="sigmoid", cv=5).fit(X, y)
        joblib.dump(b, BUNDLE)
        print("Saved", BUNDLE)


if __name__ == "__main__":
    main()
