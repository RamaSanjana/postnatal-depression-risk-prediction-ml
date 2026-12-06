# PND Care – project context for Claude Code

Major project (B.Tech CSE Networks, KITS Warangal): "Predictive Modelling of Postnatal Depression and
Infant Bonding Outcomes from Self-Reported Maternal Health Data". Improves the base paper
(Godswill-Oguzie & Iqbal, Sci 2026) and implements it as a website. Full details: README.md.

## Run (Windows, from this folder)
- Activate: `venv\Scripts\activate`  (venv already has all packages from requirements.txt)
- Server:   `venv\Scripts\python -m uvicorn backend.app.main:app --reload`  → http://127.0.0.1:8000
- Or double-click `start.bat`. Only one server on port 8000 at a time.
- Retrain website model: `python ml/train_ppd.py` (~9 min). Base-paper audit: `python ml/train.py`.
- Chatbot retrieval eval: `python ml/eval_rag.py`.
- Delete `backend/pndcare.db` only if the Assessment table schema changes (it holds user accounts/history).

## Architecture
- backend/app/main.py – FastAPI routes (auth JWT, /api/questions, /api/assessments, /api/chat, /api/model-info); serves frontend/.
- backend/app/db.py – SQLite via SQLAlchemy: User, Assessment, ChatMessage.
- backend/app/screening.py – 25 risk-factor questions (RISK_SECTIONS), official EPDS items + scoring
  (items 1,2,4 score 0→3; 3,5–10 reverse), risk model inference, "what raises your risk" factors, risk rules.
- backend/app/chatbot.py – "Mamata" RAG chatbot: crisis/psychosis/abuse rules first, TF-IDF hybrid retrieval
  over data/knowledge/*.md (16 guides, 69 passages), personalisation with the user's latest result,
  optional LLM via .env (OpenAI-compatible: LLM_API_KEY, LLM_BASE_URL, LLM_MODEL), extractive fallback.
- frontend/ – vanilla JS SPA (app.js), bright "marigold sunrise" theme (styles.css), animated SVG hero,
  chat widget; optional frontend/media/hero.mp4 replaces the illustration.
- ml/ – train_ppd.py (website model), ppd_data.py, train.py (Kaggle audit), retrain_from_app.py, eval_rag.py, artifacts/.

## Key decisions (keep these)
- Kaggle dataset (base paper) has duplicate leakage: 1,503 rows, only 326 unique; paper's 0.99 AUC is memorisation
  (honest ≈0.85), and its target "Feeling anxious" is not PND. Kept only as an audit.
- Website model = Logistic Regression on Bangladesh PPD dataset (800 mothers, Mendeley doi:10.17632/4nznnrk8cg.2),
  label EPDS ≥ 13, EPDS/PHQ-9 never used as inputs, 25 questions selected inside CV folds, sigmoid-calibrated.
  CV AUC 0.84 all features / 0.83 with 25 questions.
- Risk level: High = EPDS ≥ 13 or EPDS item 10 > 0; Moderate = EPDS 10–12 or risk ≥ 50%; else Low.
- Safety: self-harm → Tele-MANAS 14416 / 1-800-891-4416 and 112; abuse → Women Helpline 181. Never let an LLM decide these.
- Chatbot eval: held-out Top-1 65%, Top-3 95%; off-topic 6/6 rejected; crisis 4/4 detected. Report held-out numbers honestly.
- Limitations to state: model trained on Bangladeshi mothers (not validated on Indian mothers; income bands in Taka);
  EPDS is a screen, not a diagnosis.

## Possible next steps
- Deployment (e.g. Render): needs a start command and persistent disk or Postgres via DATABASE_URL.
- Dense-embedding retrieval for Mamata; Telugu/Hindi UI; doctor/admin dashboard.
