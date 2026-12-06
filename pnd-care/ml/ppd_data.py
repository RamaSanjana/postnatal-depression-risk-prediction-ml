"""Loading and cleaning for the Bangladesh postpartum depression dataset.

Source: "Data for Postpartum Depression Prediction in Bangladesh", Mendeley Data,
V2, 2025, doi:10.17632/4nznnrk8cg.2 (Jahangirnagar University / Bangladesh
University of Professionals). 800 mothers within 24 months of a live birth.

Label: EPDS Score >= 13 (probable postnatal depression), the standard cut-off.
The dataset's own "EPDS Result" bands overlap (High starts at 12, Medium ends at
12), so the raw score is used instead.
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data" / "PPD_dataset_v2.csv"
EPDS_CUTOFF = 13

# Never used as predictors: identifiers and the outcome scales themselves.
LEAKY = ["sr", "PHQ9 Score", "PHQ9 Result", "EPDS Score", "EPDS Result"]

# A blank in these columns means "none / not applicable", not "unknown".
BLANK_MEANS_NONE = {
    "Addiction": "None",
    "Disease before pregnancy": "None",
    "History of pregnancy loss": "None",
    "Diseases during pregnancy": "None",
    "Age of immediate older children": "No older children",
    "Monthly income before latest pregnancy": "No income",
    "Current monthly income": "No income",
    "Need for Support": "None",
    "Feeling for regular activities": "Normal",
}

# Spelling variants -> one category.
FIXES = {
    "Primary school": "Primary School", "High school": "High School",
    "House wife": "Housewife", "More than Two": "More than two",
    "Still-born delivery": "Still-born Delivery",
    "Chronic disease": "Chronic Disease", "Non-chronic disease": "Non-Chronic Disease",
}


def load() -> pd.DataFrame:
    d = pd.read_csv(DATA)
    d.columns = [c.strip().replace("’", "'") for c in d.columns]
    for c in d.columns:
        if d[c].dtype == object or str(d[c].dtype).startswith("str"):
            d[c] = d[c].astype("string").str.strip().replace(FIXES)
    d.loc[d["Disease before pregnancy"] == "1.2", "Disease before pregnancy"] = pd.NA  # one corrupt cell
    for c, v in BLANK_MEANS_NONE.items():
        c2 = c.replace("’", "'")
        if c2 in d:
            d[c2] = d[c2].fillna(v)
    return d


def xy(d: pd.DataFrame):
    y = (d["EPDS Score"] >= EPDS_CUTOFF).astype(int).to_numpy()
    X = d.drop(columns=[c for c in LEAKY if c in d])
    return X, y


def column_types(X: pd.DataFrame):
    num = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    cat = [c for c in X.columns if c not in num]
    return num, cat


def to_object(X: pd.DataFrame) -> pd.DataFrame:
    """sklearn-friendly: string columns as object with np.nan for missing."""
    X = X.copy()
    for c in X.columns:
        if not pd.api.types.is_numeric_dtype(X[c]):
            X[c] = X[c].astype(object).where(X[c].notna(), np.nan)
    return X
