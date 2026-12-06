"""Database layer - SQLite via SQLAlchemy 2.0 (set DATABASE_URL to use PostgreSQL/MySQL)."""
import os
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import (JSON, Boolean, DateTime, Float, ForeignKey, Integer, String,
                        create_engine)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship, sessionmaker

DB_PATH = Path(__file__).resolve().parents[1] / "pndcare.db"
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{DB_PATH}")

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {},
)
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


def now():
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(120))
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(String(255))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    assessments: Mapped[list["Assessment"]] = relationship(
        back_populates="user", cascade="all, delete-orphan", order_by="Assessment.created_at.desc()")


class Assessment(Base):
    __tablename__ = "assessments"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    weeks_postpartum: Mapped[int | None] = mapped_column(Integer, nullable=True)
    risk_answers: Mapped[dict] = mapped_column(JSON)      # the 25 risk-factor questions
    top_factors: Mapped[list] = mapped_column(JSON, default=list)
    abuse_reported: Mapped[bool] = mapped_column(Boolean, default=False)
    epds_answers: Mapped[list] = mapped_column(JSON)      # 10 option indices
    epds_score: Mapped[int] = mapped_column(Integer)
    ml_probability: Mapped[float] = mapped_column(Float)
    risk_level: Mapped[str] = mapped_column(String(20))   # low / moderate / high
    pnd_screen_positive: Mapped[bool] = mapped_column(Boolean)
    safety_flag: Mapped[bool] = mapped_column(Boolean)
    model_name: Mapped[str] = mapped_column(String(60))
    user: Mapped[User] = relationship(back_populates="assessments")


class ChatMessage(Base):
    """Conversation log with Mamata (only for logged-in users)."""
    __tablename__ = "chat_messages"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    role: Mapped[str] = mapped_column(String(12))          # user / assistant
    content: Mapped[str] = mapped_column(String(4000))
    mode: Mapped[str | None] = mapped_column(String(12), nullable=True)   # llm / retrieval / rule
    crisis: Mapped[bool] = mapped_column(Boolean, default=False)


def init_db():
    Base.metadata.create_all(engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
