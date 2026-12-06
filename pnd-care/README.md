# PND Care — Postnatal Depression Screening Website

Improved implementation of *"Predictive Modelling of Postnatal Depression and Infant Bonding Outcomes from Self-Reported Maternal Health Data"* (Godswill-Oguzie & Iqbal, *Sci* 2026, 8, 172).

A mother creates an account, answers 25 questions about her family, support, pregnancy and baby plus the 10-item EPDS, and gets:

- **PND risk percentage** — calibrated probability of EPDS ≥ 13 from a Logistic Regression model trained on 800 postpartum mothers
- **What is raising her risk** — the answers that push her percentage up the most
- **EPDS score (0–30)** → postnatal depression screen (≥13 probable, 10–12 possible)
- **Overall risk level** (low / moderate / high) and next steps
- **Safety alert** with Tele-MANAS (14416) whenever EPDS item 10 (self-harm thoughts) is above 0; **Women Helpline 181** when abuse is reported
- **History** of all past checks with an EPDS trend chart
- **Mamata, the RAG chatbot**, a postnatal & bonding guide that explains the mother's own result, answers questions about postnatal depression, infant bonding and long-term effects, and shares tips; it opens automatically on high-risk results

## Stack

| Layer | Tech |
|---|---|
| Frontend | HTML, CSS, vanilla JavaScript (single-page app, no build step) |
| Backend | Python, FastAPI, JWT auth, PBKDF2 password hashing |
| Database | SQLite via SQLAlchemy (set `DATABASE_URL` for PostgreSQL/MySQL) |
| ML | scikit-learn, XGBoost, joblib |
| Chatbot (RAG) | TF-IDF retrieval (scikit-learn) over a curated knowledge base + optional LLM (any OpenAI-compatible API: Gemini, Groq…) |

## Run it

```bash
pip install -r requirements.txt
uvicorn backend.app.main:app --reload   # run from the project root
```

Open http://127.0.0.1:8000 · API docs at http://127.0.0.1:8000/docs

Retraining (optional — trained models are included):

```bash
python ml/train_ppd.py   # website model, Bangladesh data (~9 min)
python ml/train.py       # base-paper audit, Kaggle data (~4 min)
```

If you upgrade an older copy, delete `backend/pndcare.db` once — the assessment table changed.

### Optional: LLM answers for Mamata

Mamata works out of the box by answering directly from the knowledge base. For natural, generated answers, copy `.env.example` to `.env`, paste a free API key (Google Gemini or Groq), and restart the server. The chat header's mode is reported at `/api/chat/info` (`retrieval` or `llm`).

## Project structure

```
data/PPD_dataset_v2.csv           Bangladesh postpartum dataset (800 mothers) – website model
data/post_natal_data.csv          Kaggle dataset from the base paper – audit only
ml/ppd_data.py                    cleaning for the Bangladesh data
ml/train_ppd.py                   website model: 7 models, nested CV, question selection, calibration
ml/train.py                       base-paper replication + audit (duplicate leakage)
ml/retrain_from_app.py            retrain with assessments collected by the website
ml/artifacts/                     ppd_model.joblib, ppd_metrics.json, ppd_fig_*.png, metrics.json, fig_*.png
backend/app/main.py               API routes + serves the frontend
backend/app/db.py                 User and Assessment tables
backend/app/security.py           password hashing, JWT
backend/app/screening.py          questions, EPDS scoring, risk model, risk rules
backend/app/chatbot.py            Mamata: safety checks, retrieval, personalisation, LLM call
data/knowledge/*.md               chatbot knowledge base (16 guides, 69 passages, with sources)
ml/eval_rag.py                    chatbot retrieval evaluation
.env.example                      optional LLM settings for Mamata
frontend/                         index.html, styles.css, app.js (theme, animated hero, chat widget)
frontend/media/                   optional hero.mp4 video (replaces the animated illustration)
docs/screenshots/                 screenshots of every page
```

## Datasets

| | Kaggle (base paper) | Bangladesh PPD (this project) |
|---|---|---|
| Rows | 1,503 (only 326 unique) | 800 (no duplicates) |
| Outcome | "Feeling anxious" (not a PND measure) | EPDS score → EPDS ≥ 13 (probable PND) |
| Inputs | 9 symptom answers | 46 sociodemographic, family, pregnancy, birth and newborn factors |
| Source | Kaggle "Postpartum Depression" | Mendeley Data, doi:10.17632/4nznnrk8cg.2 |

## Results — website model (Bangladesh data, label EPDS ≥ 13)

Repeated stratified 5-fold CV (25 folds), nested grid search. EPDS and PHQ-9 scores are never used as inputs.

| Model (all 46 factors) | AUC (95% CI) | Accuracy | Sensitivity | Specificity |
|---|---|---|---|---|
| **Logistic Regression** | **0.839 (0.83–0.85)** | 0.759 | 0.695 | 0.808 |
| Random Forest | 0.838 | 0.764 | 0.686 | 0.825 |
| SVM (RBF) | 0.838 | 0.762 | 0.716 | 0.798 |
| XGBoost | 0.832 | 0.754 | 0.698 | 0.797 |
| KNN | 0.829 | 0.739 | 0.532 | 0.899 |
| MLP (base paper's choice) | 0.820 | 0.747 | 0.656 | 0.818 |
| Decision Tree | 0.784 | 0.727 | 0.668 | 0.773 |

Question selection (chosen inside each training fold): 8 → 0.818, 12 → 0.819, 16 → 0.822, 20 → 0.825, **25 → 0.831** (used on the website), all 46 → 0.839.

Strongest risk factors: anger since the birth, abuse, relationship with in-laws, feelings about daily activities, support received, feelings about motherhood, age, relationship with husband.

## Problems found in the base paper and how this project fixes them

| # | Problem in the base paper | Evidence | Fix in this project |
|---|---|---|---|
| 1 | **Duplicate leakage.** 1,503 rows contain only 326 unique answer patterns; ~96% of test rows are also in training, so 0.99 AUC is memorisation. | Paper protocol reproduced: AUC 0.99; deduplicated MLP 0.79 | Deduplicate before any split (audit in `ml/train.py`) |
| 2 | **Target is not PND.** "Feeling anxious" is used as the PND label, and it behaves non-clinically (guilt "Yes" → 20% anxious vs "No" → 81%). Forcing clinically sensible behaviour drops AUC to 0.62. | Table 1 & §3.2 of the paper | New dataset with a real EPDS outcome |
| 3 | **Encoding.** Alphabetical LabelEncoder codes impose a false order. | `cleaned_postnatal_data.csv` | One-hot encoding |
| 4 | **Missing values dropped.** | — | Blanks that mean "none" recoded; true missing imputed inside CV |
| 5 | **Single split, no significance testing** (listed as future work). | §4, Limitations | 25-fold CV, nested tuning, 95% CIs, corrected resampled t-test |
| 6 | **Uncalibrated probabilities.** | — | Sigmoid calibration, so the % is a probability |
| 7 | **No explanation of the prediction.** | — | Per-mother "what is raising your risk" factors |
| 8 | **No safety handling.** | — | Self-harm alert (EPDS item 10) and abuse support |

## Mamata – the RAG chatbot

**Name:** *Mamata* (Hindi/Telugu/Bengali for a mother's affection) – "your postnatal & bonding guide", matching the project's two outcomes: postnatal depression and infant bonding.

**How a message is answered**

1. **Safety first (rules, not the LLM):** messages about suicide, self-harm or harming the baby get a fixed reply with Tele-MANAS 14416 / 1-800-891-4416 and 112; signs of postpartum psychosis get an emergency reply; abuse adds the Women Helpline 181.
2. **Retrieve:** the question is matched against 69 passages from 16 curated guides (what PND is, baby blues vs PND vs psychosis, symptoms, risk factors, understanding your result, high-risk next steps, treatment, self-care, bonding basics, bonding tips, long-term effects and future pregnancies, family support, Indian helplines, myths, feeding and sleep, using the site). Hybrid TF-IDF (stemmed word 1–2-grams + character 3–5-grams) with synonym expansion.
3. **Personalise:** if the mother is logged in, her latest result (EPDS, risk %, risk level, the answers raising her risk) is added to the context, so "What does my result mean?" is answered about *her*.
4. **Generate:** with an LLM key, the model writes the answer using only the retrieved passages (strict system prompt: no diagnosis, no medicine names or doses, cite passages). Without a key, or if the API fails, Mamata answers extractively from the best passages. Every answer shows its sources (NHS, WHO, NIMH, UNICEF, Tele-MANAS, EPDS paper).
5. **Scope:** questions unrelated to pregnancy, postnatal mental health, bonding or the site are politely declined.

On a **high-risk** result Mamata opens automatically with a personal explanation and next steps; the result page also offers one-tap questions ("What should I do next?", "Will this affect my baby later?", "Tips to bond with my baby"…). Conversations of logged-in users are stored in the `chat_messages` table.

**Evaluation** (`python ml/eval_rag.py`)

| Test | Result |
|---|---|
| Development questions (37, used while tuning) | Top-1 100%, Top-3 100% |
| Held-out questions (20, written after tuning) | **Top-1 65%, Top-3 95%**, MRR 0.78 |
| Off-topic questions rejected | 6 / 6 |
| In-scope held-out questions accepted | 20 / 20 |
| Crisis messages detected | 4 / 4 |

The held-out numbers are the honest ones: the right guide is almost always in the top 3 (what the LLM receives), but the single best passage is right about two times in three, so answers are better with an LLM key. Dense embeddings (e.g. sentence-transformers) would be a natural next improvement.

## Risk level rules

- **High:** EPDS ≥ 13, or any self-harm thoughts (EPDS item 10 > 0)
- **Moderate:** EPDS 10–12, or PND risk ≥ 50%
- **Low:** otherwise

## Limitations

- The model was trained on Bangladeshi mothers; it has not been validated on Indian mothers. Income bands are in Bangladeshi Taka.
- The outcome is an EPDS screen, not a clinical diagnosis.
- Mamata gives general information from its knowledge base; it is not a counsellor and cannot replace professional care.
- `ml/retrain_from_app.py` adds the website's own assessments (first check per mother) to the training data, so the model can be re-validated on local users over time.

## EPDS wording

`backend/app/screening.py` uses the official EPDS questions and answer order, reproduced under the scale's stated permission with this citation:

> Cox, J.L., Holden, J.M., & Sagovsky, R. (1987). Detection of postnatal depression: Development of the 10-item Edinburgh Postnatal Depression Scale. *British Journal of Psychiatry*, 150, 782–786.

Scoring: items 1, 2, 4 score 0→3 from the top answer down; items 3 and 5–10 are reverse-scored (3→0).

## Disclaimer

Academic project. This is a screening aid, not a diagnostic tool.
