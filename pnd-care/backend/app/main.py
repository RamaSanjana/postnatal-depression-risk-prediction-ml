"""PND Care - FastAPI backend.

Run from the project root:   uvicorn backend.app.main:app --reload
Then open http://127.0.0.1:8000
"""
import json
import re
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.responses import FileResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from .chatbot import Mamata
from .db import Assessment, ChatMessage, User, get_db, init_db
from .screening import EPDS_ITEMS, RISK_SECTIONS, Screener
from .security import create_token, decode_token, hash_password, verify_password

ROOT = Path(__file__).resolve().parents[2]
FRONTEND = ROOT / "frontend"
METRICS = ROOT / "ml" / "artifacts" / "ppd_metrics.json"
BASELINE = ROOT / "ml" / "artifacts" / "metrics.json"  # base-paper (Kaggle) audit

app = FastAPI(title="PND Care API", version="1.0")
screener = Screener()
bot = Mamata()
init_db()
bearer = HTTPBearer(auto_error=False)
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


# ---------- schemas ----------
class RegisterIn(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    email: str = Field(max_length=255)
    password: str = Field(min_length=8, max_length=128)


class LoginIn(BaseModel):
    email: str
    password: str


class AssessIn(BaseModel):
    answers: dict[str, str | int]
    epds: list[int]
    weeks_postpartum: int | None = Field(default=None, ge=0, le=104)


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=1000)
    history: list[dict] = Field(default_factory=list, max_length=20)
    assessment_id: int | None = None


# ---------- helpers ----------
def optional_user(cred: HTTPAuthorizationCredentials | None = Depends(bearer),
                  db: Session = Depends(get_db)) -> User | None:
    uid = decode_token(cred.credentials) if cred else None
    return db.get(User, uid) if uid else None


def chat_context(user: User | None, db: Session, aid: int | None) -> dict | None:
    if not user:
        return None
    a = db.get(Assessment, aid) if aid else None
    if not a or a.user_id != user.id:
        a = user.assessments[0] if user.assessments else None
    if not a:
        return None
    return {"date": a.created_at.strftime("%d %b %Y"), "epds_score": a.epds_score,
            "ml_percent": round(a.ml_probability * 100, 1), "risk_level": a.risk_level,
            "safety_flag": a.safety_flag, "abuse_reported": a.abuse_reported,
            "top_factors": a.top_factors or []}


def current_user(cred: HTTPAuthorizationCredentials | None = Depends(bearer),
                 db: Session = Depends(get_db)) -> User:
    uid = decode_token(cred.credentials) if cred else None
    user = db.get(User, uid) if uid else None
    if not user:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Please log in again")
    return user


def user_out(u: User):
    return {"id": u.id, "name": u.name, "email": u.email}


def assessment_out(a: Assessment):
    return {
        "id": a.id, "created_at": a.created_at.isoformat(), "weeks_postpartum": a.weeks_postpartum,
        "epds_score": a.epds_score, "ml_percent": round(a.ml_probability * 100, 1),
        "risk_level": a.risk_level, "pnd_screen_positive": a.pnd_screen_positive,
        "safety_flag": a.safety_flag, "model_name": a.model_name,
        "answers": a.risk_answers, "epds": a.epds_answers, "top_factors": a.top_factors or [],
        "abuse_reported": a.abuse_reported,
    }


# ---------- auth ----------
@app.post("/api/auth/register")
def register(body: RegisterIn, db: Session = Depends(get_db)):
    email = body.email.strip().lower()
    if not EMAIL_RE.match(email):
        raise HTTPException(400, "Enter a valid email address")
    if db.scalar(select(User).where(User.email == email)):
        raise HTTPException(409, "An account with this email already exists")
    u = User(name=body.name.strip(), email=email, password_hash=hash_password(body.password))
    db.add(u)
    db.commit()
    return {"token": create_token(u.id), "user": user_out(u)}


@app.post("/api/auth/login")
def login(body: LoginIn, db: Session = Depends(get_db)):
    u = db.scalar(select(User).where(User.email == body.email.strip().lower()))
    if not u or not verify_password(body.password, u.password_hash):
        raise HTTPException(401, "Incorrect email or password")
    return {"token": create_token(u.id), "user": user_out(u)}


@app.get("/api/me")
def me(user: User = Depends(current_user)):
    return user_out(user)


# ---------- questionnaire + screening ----------
@app.get("/api/questions")
def questions():
    return {"sections": RISK_SECTIONS,
            "epds": [{"id": i["id"], "text": i["text"], "options": [o["label"] for o in i["options"]]}
                     for i in EPDS_ITEMS]}


@app.post("/api/assessments")
def create_assessment(body: AssessIn, user: User = Depends(current_user), db: Session = Depends(get_db)):
    err = screener.validate(body.answers, body.epds)
    if err:
        raise HTTPException(422, err)
    answers = {k: (int(v) if k == "Age" else v) for k, v in body.answers.items()}
    r = screener.assess(answers, body.epds)
    a = Assessment(
        user_id=user.id, weeks_postpartum=body.weeks_postpartum, risk_answers=answers,
        top_factors=r["top_factors"], abuse_reported=r["abuse_reported"],
        epds_answers=body.epds, epds_score=r["epds_score"], ml_probability=r["ml_probability"],
        risk_level=r["risk_level"], pnd_screen_positive=r["pnd_screen_positive"],
        safety_flag=r["safety_flag"], model_name=r["model_name"])
    db.add(a)
    db.commit()
    return {"id": a.id, "created_at": a.created_at.isoformat(), **r}


@app.get("/api/assessments")
def list_assessments(user: User = Depends(current_user)):
    return [assessment_out(a) for a in user.assessments]


@app.get("/api/assessments/{aid}")
def get_assessment(aid: int, user: User = Depends(current_user), db: Session = Depends(get_db)):
    a = db.get(Assessment, aid)
    if not a or a.user_id != user.id:
        raise HTTPException(404, "Not found")
    return assessment_out(a)


@app.delete("/api/assessments/{aid}")
def delete_assessment(aid: int, user: User = Depends(current_user), db: Session = Depends(get_db)):
    a = db.get(Assessment, aid)
    if not a or a.user_id != user.id:
        raise HTTPException(404, "Not found")
    db.delete(a)
    db.commit()
    return {"ok": True}


@app.get("/api/chat/info")
def chat_info():
    return bot.info()


@app.post("/api/chat")
def chat(body: ChatIn, user: User | None = Depends(optional_user), db: Session = Depends(get_db)):
    ctx = chat_context(user, db, body.assessment_id)
    r = bot.reply(body.message, body.history, ctx)
    if user:
        db.add_all([ChatMessage(user_id=user.id, role="user", content=body.message[:4000], crisis=r["crisis"]),
                    ChatMessage(user_id=user.id, role="assistant", content=r["answer"][:4000],
                                mode=r["mode"], crisis=r["crisis"])])
        db.commit()
    return {**r, "personalised": ctx is not None}


@app.get("/api/model-info")
def model_info():
    m = json.loads(METRICS.read_text())
    base = json.loads(BASELINE.read_text())
    best = m["best_model"]
    return {
        "best_model": best,
        "dataset": m["dataset"],
        "chosen_k": m["chosen_k"],
        "feature_count_experiment": m["feature_count_experiment"],
        "importance": dict(list(m["importance"].items())[:12]),
        "features": m["features"],
        "models": {k: {"auc": v["mean"]["auc"], "auc_ci95": v["auc_ci95"], "accuracy": v["mean"]["accuracy"],
                       "sensitivity": v["mean"]["sensitivity"], "specificity": v["mean"]["specificity"],
                       "f1": v["mean"]["f1"], "p_vs_best": v["p_vs_best"]}
                   for k, v in m["cv"]["results"].items()},
        "baseline": {
            "raw_rows": base["dataset"]["raw_rows"], "unique_rows": base["dataset"]["unique_rows"],
            "paper_protocol_auc": base["paper_protocol"]["mean_auc"],
            "paper_protocol_leak": base["paper_protocol"]["mean_leak"],
            "honest_auc": base["cv"]["results"][base["best_model"]]["mean"]["auc"],
            "honest_model": base["best_model"],
        },
    }


# ---------- frontend ----------
app.mount("/static", StaticFiles(directory=FRONTEND), name="static")


@app.get("/")
def index():
    return FileResponse(FRONTEND / "index.html")
