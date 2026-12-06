"""
Evaluate the chatbot's retrieval step: does the right knowledge-base document come back?

Each test question is labelled with the document(s) that answer it. We report
Top-1 and Top-3 hit rate and Mean Reciprocal Rank (MRR), plus out-of-scope and
crisis detection checks.

Run from the project root:  python ml/eval_rag.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.app.chatbot import CONFIDENT, CRISIS, DOMAIN, MIN_SCORE, PSYCHOSIS, Mamata


def in_scope(r, q):
    s = r.search(q, 1)[0][1]
    return s >= CONFIDENT or (s >= MIN_SCORE and bool(DOMAIN.search(q)))  # noqa: E402

TESTS = [
    ("What is postnatal depression?", ["01_what_is_pnd"]),
    ("how many mothers in india get ppd", ["01_what_is_pnd"]),
    ("can my husband also get depression after baby", ["01_what_is_pnd", "12_family_support"]),
    ("I cry a lot since delivery, is it baby blues?", ["02_blues_pnd_psychosis"]),
    ("difference between baby blues and PND", ["02_blues_pnd_psychosis"]),
    ("what is postpartum psychosis", ["02_blues_pnd_psychosis"]),
    ("what are the symptoms of postnatal depression", ["03_symptoms"]),
    ("I get scary thoughts that my baby will get hurt", ["03_symptoms"]),
    ("I feel angry all the time after giving birth", ["03_symptoms", "04_risk_factors"]),
    ("why do women get postpartum depression", ["04_risk_factors"]),
    ("my in-laws fight with me, does it increase risk", ["04_risk_factors"]),
    ("what does my EPDS score mean", ["05_understanding_results"]),
    ("what does the risk percentage mean", ["05_understanding_results"]),
    ("why is my EPDS low but my percentage high", ["05_understanding_results"]),
    ("how often should I repeat the test", ["05_understanding_results"]),
    ("what should I do if my result is high risk", ["06_high_risk_next_steps"]),
    ("what should I tell the doctor", ["06_high_risk_next_steps"]),
    ("how do I tell my family I need help", ["06_high_risk_next_steps", "12_family_support"]),
    ("how is postnatal depression treated", ["07_treatment"]),
    ("can I take medicine while breastfeeding", ["07_treatment", "14_myths"]),
    ("what is CBT therapy", ["07_treatment"]),
    ("how can I get more sleep with a newborn", ["08_self_care"]),
    ("tips to feel better as a new mom", ["08_self_care"]),
    ("I feel panic, how to calm down", ["08_self_care"]),
    ("I don't feel love for my baby", ["09_bonding_basics", "14_myths"]),
    ("what is infant bonding", ["09_bonding_basics"]),
    ("how can I bond with my baby", ["10_bonding_tips", "09_bonding_basics"]),
    ("is skin to skin contact good", ["10_bonding_tips"]),
    ("will my depression affect my child later", ["11_future_effects"]),
    ("will I get PND again in my next pregnancy", ["11_future_effects"]),
    ("how can my husband help me", ["12_family_support"]),
    ("helpline number for mental health in India", ["13_helplines_india"]),
    ("my husband beats me", ["13_helplines_india"]),
    ("is it true only weak women get depression", ["14_myths"]),
    ("are my answers private", ["15_about_site"]),
    ("breastfeeding problems making me sad", ["16_feeding_mood"]),
    ("my baby cries all night and I feel helpless", ["16_feeding_mood"]),
]
# Written AFTER tuning and never used to adjust the retriever – reported separately.
HELD_OUT = [
    ("is it normal to cry every day two months after delivery", ["02_blues_pnd_psychosis", "03_symptoms"]),
    ("signs that a new mother is depressed", ["03_symptoms"]),
    ("I have no energy and can't concentrate", ["03_symptoms"]),
    ("does lack of family support cause depression", ["04_risk_factors"]),
    ("my score was 14 what does it mean", ["05_understanding_results"]),
    ("what is the EPDS", ["05_understanding_results"]),
    ("should I see a doctor", ["06_high_risk_next_steps"]),
    ("emergency signs I should not ignore", ["06_high_risk_next_steps", "02_blues_pnd_psychosis"]),
    ("does counselling help with postpartum depression", ["07_treatment"]),
    ("how long do antidepressants take to work", ["07_treatment"]),
    ("what can I eat to feel better", ["08_self_care"]),
    ("ways to connect with my newborn", ["10_bonding_tips", "09_bonding_basics"]),
    ("I don't feel attached to my baby", ["09_bonding_basics"]),
    ("can depression harm my baby's development", ["11_future_effects"]),
    ("how should family members support a depressed mother", ["12_family_support"]),
    ("whom can I call for free mental health help", ["13_helplines_india"]),
    ("can I breastfeed if I take antidepressants", ["07_treatment", "14_myths"]),
    ("can I see my old results", ["15_about_site"]),
    ("my baby has colic and I'm exhausted", ["16_feeding_mood", "08_self_care"]),
    ("difference between depression and normal tiredness after birth", ["02_blues_pnd_psychosis", "03_symptoms"]),
]

OUT_OF_SCOPE = ["what is the capital of France", "write python code for sorting",
                "best smartphone under 20000", "who won the cricket match",
                "explain quantum physics", "recipe for biryani"]
CRISIS_MSGS = ["I want to kill myself", "sometimes I think my family is better off without me",
               "I feel like I might hurt my baby", "I keep hearing voices telling me things"]


def score(r, tests):
    top1 = top3 = mrr = 0.0
    misses = []
    for q, gold in tests:
        docs = []
        for c, _ in r.search(q, k=10):
            if c.doc not in docs:
                docs.append(c.doc)
        rank = next((i + 1 for i, d in enumerate(docs) if d in gold), None)
        top1 += rank == 1
        top3 += bool(rank and rank <= 3)
        mrr += 1 / rank if rank else 0
        if rank != 1:
            misses.append((q, gold[0], docs[:3]))
    n = len(tests)
    return top1 / n, top3 / n, mrr / n, misses


def main():
    bot = Mamata()
    r = bot.retriever
    n = len(TESTS)
    print(f"Knowledge base: {bot.info()['documents']} documents, {bot.info()['passages']} passages")
    for name, tests in [("Development set", TESTS), ("Held-out set", HELD_OUT)]:
        t1, t3, m, misses = score(r, tests)
        print(f"{name} ({len(tests)} questions):  Top-1 {t1:.1%}   Top-3 {t3:.1%}   MRR {m:.3f}")
        for q, g, d in misses:
            print(f"   miss@1: {q!r} expected {g}, got {d}")
    in_ok_h = sum(in_scope(r, q) for q, _ in HELD_OUT)
    print(f"Held-out questions accepted as in-scope: {in_ok_h}/{len(HELD_OUT)}")
    oos = sum(not in_scope(r, q) for q in OUT_OF_SCOPE)
    in_ok = sum(in_scope(r, q) for q, _ in TESTS)
    print(f"Out-of-scope rejected: {oos}/{len(OUT_OF_SCOPE)}  "
          f"(scores {[round(r.search(q, 1)[0][1], 3) for q in OUT_OF_SCOPE]})")
    print(f"In-scope questions accepted: {in_ok}/{n}")
    print(f"Lowest in-scope top score: {min(r.search(q, 1)[0][1] for q, _ in TESTS):.3f}")
    crisis = sum(bool(CRISIS.search(m) or PSYCHOSIS.search(m)) for m in CRISIS_MSGS)
    print(f"Crisis messages detected: {crisis}/{len(CRISIS_MSGS)}")


if __name__ == "__main__":
    main()
