"""
Screening logic: EPDS scoring, PND risk-factor model, combined risk level, safety flag.

The ML model (ml/train_ppd.py) predicts P(EPDS >= 13) from life, family,
pregnancy and newborn risk factors, trained on the Bangladesh PPD dataset
(Mendeley Data, doi:10.17632/4nznnrk8cg.2).

EPDS = Edinburgh Postnatal Depression Scale (Cox, Holden & Sagovsky, 1987,
Br J Psychiatry 150:782-786). 10 items, each scored 0-3, total 0-30.
Common cut-offs: >=13 probable depression, 10-12 possible depression;
any score > 0 on item 10 (self-harm thoughts) needs immediate follow-up.

Item wording and answer order follow the official EPDS form. Reproduced under
its stated permission: "Users may reproduce the scale without further permission
providing they respect copyright by quoting the names of the authors, the title
and the source of the paper in all reproduced copies."
Source: Cox, J.L., Holden, J.M., and Sagovsky, R. 1987. Detection of postnatal
depression: Development of the 10-item Edinburgh Postnatal Depression Scale.
British Journal of Psychiatry 150:782-786.

Scoring: items 1, 2, 4 -> top answer 0 ... bottom answer 3.
         items 3, 5-10 (marked * on the form) -> top answer 3 ... bottom answer 0.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

MODEL_PATH = Path(__file__).resolve().parents[2] / "ml" / "artifacts" / "ppd_model.joblib"


def _opts(*labels_scores):
    return [{"label": l, "score": s} for l, s in labels_scores]


EPDS_ITEMS = [
    {"id": 1, "text": "I have been able to laugh and see the funny side of things",
     "options": _opts(("As much as I always could", 0), ("Not quite so much now", 1),
                      ("Definitely not so much now", 2), ("Not at all", 3))},
    {"id": 2, "text": "I have looked forward with enjoyment to things",
     "options": _opts(("As much as I ever did", 0), ("Rather less than I used to", 1),
                      ("Definitely less than I used to", 2), ("Hardly at all", 3))},
    {"id": 3, "text": "I have blamed myself unnecessarily when things went wrong",
     "options": _opts(("Yes, most of the time", 3), ("Yes, some of the time", 2),
                      ("Not very often", 1), ("No, never", 0))},
    {"id": 4, "text": "I have been anxious or worried for no good reason",
     "options": _opts(("No, not at all", 0), ("Hardly ever", 1),
                      ("Yes, sometimes", 2), ("Yes, very often", 3))},
    {"id": 5, "text": "I have felt scared or panicky for no very good reason",
     "options": _opts(("Yes, quite a lot", 3), ("Yes, sometimes", 2),
                      ("No, not much", 1), ("No, not at all", 0))},
    {"id": 6, "text": "Things have been getting on top of me",
     "options": _opts(("Yes, most of the time I haven't been able to cope at all", 3),
                      ("Yes, sometimes I haven't been coping as well as usual", 2),
                      ("No, most of the time I have coped quite well", 1),
                      ("No, I have been coping as well as ever", 0))},
    {"id": 7, "text": "I have been so unhappy that I have had difficulty sleeping",
     "options": _opts(("Yes, most of the time", 3), ("Yes, sometimes", 2),
                      ("Not very often", 1), ("No, not at all", 0))},
    {"id": 8, "text": "I have felt sad or miserable",
     "options": _opts(("Yes, most of the time", 3), ("Yes, quite often", 2),
                      ("Not very often", 1), ("No, not at all", 0))},
    {"id": 9, "text": "I have been so unhappy that I have been crying",
     "options": _opts(("Yes, most of the time", 3), ("Yes, quite often", 2),
                      ("Only occasionally", 1), ("No, never", 0))},
    {"id": 10, "text": "The thought of harming myself has occurred to me",
     "options": _opts(("Yes, quite often", 3), ("Sometimes", 2),
                      ("Hardly ever", 1), ("Never", 0))},
]

TAKA = " (Bangladeshi Taka)"
INCOME = ["No income", "Less than 5000", "5000 to 10000", "10000 to 20000", "20000 to 30000", "More than 30000"]
JOBS = ["Housewife", "Student", "Teacher", "Doctor", "Service", "Business", "Other"]
REL = ["Friendly", "Good", "Neutral", "Bad", "Poor"]

# Risk-factor questions. `key` and every option value match the training data exactly;
# `labels` (optional) is what the mother sees for each option.
RISK_SECTIONS = [
    {"title": "About you and your family", "questions": [
        {"key": "Age", "text": "Your age (years)", "type": "number", "min": 15, "max": 50},
        {"key": "Education Level", "text": "Your highest education",
         "options": ["Primary School", "High School", "College", "University"]},
        {"key": "Occupation before latest pregnancy", "text": "Your occupation before this pregnancy", "options": JOBS},
        {"key": "Occupation After Your Latest Childbirth", "text": "Your occupation now, after the birth", "options": JOBS},
        {"key": "Monthly income before latest pregnancy", "text": "Your own monthly income before this pregnancy",
         "hint": "Bands are in Bangladeshi Taka because the model was trained on Bangladesh data.", "options": INCOME},
        {"key": "Current monthly income", "text": "Your own monthly income now", "options": INCOME},
        {"key": "Husband's monthly income", "text": "Your husband's monthly income", "options": INCOME[1:]},
        {"key": "Family type", "text": "Do you live in a nuclear or joint family?", "options": ["Nuclear", "Joint"]},
        {"key": "Number of household members", "text": "How many people live in your home?",
         "options": ["2 to 5", "6 to 8", "9 or more"]},
        {"key": "Relationship with husband", "text": "How is your relationship with your husband?", "options": REL},
        {"key": "Relationship with the in-laws", "text": "How is your relationship with your in-laws?", "options": REL},
        {"key": "Abuse", "text": "Have you experienced any abuse (physical, emotional or verbal)?",
         "options": ["No", "Yes"]},
    ]},
    {"title": "Your pregnancy and baby", "questions": [
        {"key": "Pregnancy length", "text": "How long was this pregnancy?",
         "options": ["Less than 5 months", "6 months", "7 months", "8 months", "9 months", "10 months"]},
        {"key": "Fear of pregnancy", "text": "Did you feel afraid of the pregnancy?", "options": ["No", "Yes"]},
        {"key": "Diseases during pregnancy", "text": "Did you have any illness during pregnancy?",
         "options": ["None", "Non-Chronic Disease", "Chronic Disease"],
         "labels": ["No", "Yes, a short-term illness", "Yes, a long-term (chronic) illness"]},
        {"key": "Major changes or losses during pregnancy",
         "text": "Did you go through a major change or loss during pregnancy (e.g. bereavement, moving, job loss)?",
         "options": ["No", "Yes"]},
        {"key": "Age of newborn", "text": "How old is your baby now?",
         "options": ["0 to 6 months", "6 months to 1 year", "1 year to 1.5 year", "Older than 1.5 year"]},
        {"key": "Age of immediate older children", "text": "Age of your next-oldest child",
         "options": ["No older children", "1yr to 3yr", "4yr to 6yr", "7yr to 12yr", "13yr or more"],
         "labels": ["This is my first child", "1-3 years", "4-6 years", "7-12 years", "13 years or more"]},
        {"key": "Worry about newborn", "text": "Do you often worry about your baby?", "options": ["No", "Yes"]},
    ]},
    {"title": "Since the birth", "questions": [
        {"key": "Feeling about motherhood", "text": "How do you feel about being a mother?",
         "options": ["Happy", "Neutral", "Sad"]},
        {"key": "Angry after latest child birth", "text": "Have you been feeling angry since the birth?",
         "options": ["No", "Yes"]},
        {"key": "Feeling for regular activities", "text": "How do you feel about your daily activities?",
         "options": ["Normal", "Tired", "Worried", "Afraid"]},
        {"key": "Relax/sleep when the newborn is asleep", "text": "Can you relax or sleep when your baby is asleep?",
         "options": ["Yes", "No"]},
        {"key": "Recieved Support", "text": "How much support do you get from family and friends?",
         "options": ["High", "Medium", "Low"]},
        {"key": "Need for Support", "text": "How much more support do you feel you need?",
         "options": ["None", "Low", "Medium", "High"]},
    ]},
]
RISK_QUESTIONS = [q for sec in RISK_SECTIONS for q in sec["questions"]]

# Short phrases for explaining which answers raised the risk.
FACTOR_LABEL = {
    "Abuse": "experience of abuse", "Relationship with husband": "relationship with your husband",
    "Relationship with the in-laws": "relationship with your in-laws", "Recieved Support": "level of support",
    "Need for Support": "need for more support", "Feeling about motherhood": "feelings about motherhood",
    "Angry after latest child birth": "feeling angry since the birth",
    "Feeling for regular activities": "how you feel about daily activities",
    "Relax/sleep when the newborn is asleep": "difficulty resting when baby sleeps",
    "Worry about newborn": "worry about your baby", "Fear of pregnancy": "fear during pregnancy",
    "Major changes or losses during pregnancy": "a major change or loss in pregnancy",
    "Diseases during pregnancy": "illness during pregnancy", "Pregnancy length": "length of pregnancy",
    "Age": "your age", "Education Level": "education", "Family type": "family type",
    "Number of household members": "household size", "Age of newborn": "your baby's age",
    "Age of immediate older children": "age of your older child",
    "Occupation before latest pregnancy": "occupation before pregnancy",
    "Occupation After Your Latest Childbirth": "current occupation",
    "Monthly income before latest pregnancy": "income before pregnancy",
    "Current monthly income": "current income", "Husband's monthly income": "husband's income",
}

EPDS_PROBABLE = 13
EPDS_POSSIBLE = 10
ML_ELEVATED = 0.50  # calibrated P(EPDS>=13) at or above this alone raises the level to "moderate"


class Screener:
    def __init__(self):
        b = joblib.load(MODEL_PATH)
        self.model = b["model"]
        self.features = b["features"]
        self.numeric = set(b["numeric"])
        self.model_name = b["model_name"]
        keys = {q["key"] for q in RISK_QUESTIONS}
        missing = set(self.features) - keys
        if missing:
            raise RuntimeError(f"No website question for model features: {missing}")
        for q in RISK_QUESTIONS:  # every option shown must be one the model knows
            if "options" in q and q["key"] in b["options"]:
                unknown = set(q["options"]) - set(b["options"][q["key"]])
                if unknown:
                    raise RuntimeError(f"{q['key']}: options not in training data {unknown}")

    def validate(self, answers: dict, epds: list) -> str | None:
        for q in RISK_QUESTIONS:
            v = answers.get(q["key"])
            if q.get("type") == "number":
                try:
                    v = int(v)
                except (TypeError, ValueError):
                    return f"Please answer: {q['text']}"
                if not q["min"] <= v <= q["max"]:
                    return f"{q['text']} must be between {q['min']} and {q['max']}"
            elif v not in q["options"]:
                return f"Please answer: {q['text']}"
        if len(epds) != len(EPDS_ITEMS):
            return "Please answer all 10 EPDS questions"
        for item, idx in zip(EPDS_ITEMS, epds):
            if not isinstance(idx, int) or not 0 <= idx < len(item["options"]):
                return f"Please answer EPDS question {item['id']}"
        return None

    def _frame(self, rows: list[dict]) -> pd.DataFrame:
        df = pd.DataFrame(rows)[self.features]
        for c in df.columns:
            df[c] = df[c].astype(float) if c in self.numeric else df[c].astype(object)
        return df

    def risk(self, answers: dict) -> tuple[float, list[dict]]:
        """Probability of EPDS >= 13, plus the answers that raise it most.

        For each question we ask: how much lower would the risk be with the
        lowest-risk answer to this question, everything else unchanged?
        """
        base = {f: (int(answers[f]) if f in self.numeric else answers[f]) for f in self.features}
        rows, owners = [base], []
        for q in RISK_QUESTIONS:
            if q["key"] not in self.features or q.get("type") == "number":
                continue
            for opt in q["options"]:
                if opt != base[q["key"]]:
                    rows.append({**base, q["key"]: opt}); owners.append(q["key"])
        p = self.model.predict_proba(self._frame(rows))[:, 1]
        prob = float(p[0])
        best_alt = {}
        for k, v in zip(owners, p[1:]):
            best_alt[k] = min(best_alt.get(k, prob), v)
        factors = sorted(((k, prob - v) for k, v in best_alt.items() if prob - v >= 0.02),
                         key=lambda t: -t[1])[:4]
        return prob, [{"key": k, "label": FACTOR_LABEL.get(k, k), "answer": base[k],
                       "points": round(d * 100, 1)} for k, d in factors]

    def assess(self, answers: dict, epds: list[int]) -> dict:
        item_scores = [EPDS_ITEMS[i]["options"][idx]["score"] for i, idx in enumerate(epds)]
        epds_score = sum(item_scores)
        prob, factors = self.risk(answers)
        safety = item_scores[9] > 0

        if epds_score >= EPDS_PROBABLE or safety:
            level = "high"
        elif epds_score >= EPDS_POSSIBLE or prob >= ML_ELEVATED:
            level = "moderate"
        else:
            level = "low"

        return {
            "epds_score": epds_score,
            "epds_max": 30,
            "epds_anxiety_subscale": sum(item_scores[2:5]),  # EPDS-3A
            "pnd_screen_positive": epds_score >= EPDS_PROBABLE,
            "epds_band": ("probable depression" if epds_score >= EPDS_PROBABLE
                          else "possible depression" if epds_score >= EPDS_POSSIBLE
                          else "below screening threshold"),
            "ml_probability": round(prob, 4),
            "ml_percent": round(prob * 100, 1),
            "top_factors": factors,
            "abuse_reported": answers.get("Abuse") == "Yes",
            "risk_level": level,
            "safety_flag": safety,
            "model_name": self.model_name,
        }
