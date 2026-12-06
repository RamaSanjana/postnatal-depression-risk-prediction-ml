"""
Mamata – the PND Care guide (Retrieval-Augmented Generation chatbot).

Pipeline for every message
  1. Safety check   – crisis phrases (self-harm, harming the baby, psychosis signs)
                      get a fixed response with helplines. The LLM never decides this.
  2. Retrieve       – TF-IDF (word 1-2 grams + character 3-5 grams) over the curated
                      knowledge base in data/knowledge/*.md, split into sections.
  3. Personalise    – if the mother is logged in, her latest result (EPDS, risk %,
                      risk level, answers raising her risk) is added to the context.
  4. Generate       – if an LLM is configured (.env: LLM_API_KEY, LLM_BASE_URL,
                      LLM_MODEL – any OpenAI-compatible API such as Gemini or Groq),
                      it writes the answer using ONLY the retrieved passages.
                      Without a key, or if the call fails, the bot answers
                      extractively from the best passages. Either way, sources are shown.
"""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

BOT_NAME = "Mamata"
BOT_TAGLINE = "your postnatal & bonding guide"

ROOT = Path(__file__).resolve().parents[2]
KB_DIR = ROOT / "data" / "knowledge"
ENV_FILE = ROOT / ".env"

MIN_SCORE = 0.10          # below this the question is treated as out of scope
TOP_K = 4                 # passages given to the LLM


# ---------------------------------------------------------------- config
def _load_env():
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_env()
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "").rstrip("/")
LLM_MODEL = os.getenv("LLM_MODEL", "")
LLM_ENABLED = bool(LLM_API_KEY and LLM_BASE_URL and LLM_MODEL)


# ---------------------------------------------------------------- knowledge base
@dataclass
class Chunk:
    id: int
    doc: str
    title: str
    heading: str
    text: str
    sources: list = field(default_factory=list)


def load_kb(kb_dir: Path = KB_DIR) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(kb_dir.glob("*.md")):
        raw = path.read_text(encoding="utf-8")
        meta, body = {}, raw
        m = re.match(r"^---\n(.*?)\n---\n(.*)$", raw, re.S)
        if m:
            body = m.group(2)
            for line in m.group(1).splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    meta[k.strip()] = v.strip()
        sources = []
        for k in sorted(meta):
            if k.startswith("source"):
                name, _, url = meta[k].partition("|")
                sources.append({"name": name.strip(), "url": url.strip() or None})
        for sec in re.split(r"^## ", body, flags=re.M)[1:]:
            heading, _, text = sec.partition("\n")
            chunks.append(Chunk(len(chunks), path.stem, meta.get("title", path.stem),
                                heading.strip(), " ".join(text.split()), sources))
    return chunks


# Plain-language and Indian-English variants mapped to knowledge-base vocabulary.
SYNONYMS = {
    r"\bppd\b": "postpartum postnatal depression",
    r"\bpnd\b": "postnatal depression",
    r"\bpostpartum\b": "postnatal postpartum",
    r"\bdelivery\b": "birth delivery",
    r"\bkid|child|infant|newborn\b": "baby",
    r"\bhubby|husband\b": "husband partner",
    r"\bmother[- ]in[- ]law|in-laws|inlaws|saas\b": "in-laws family",
    r"\bsad|low|down|crying|cry\b": "low mood sad crying depression",
    r"\btension|stress|stressed|worried|worry\b": "anxiety worry stress",
    r"\bcan'?t sleep|insomnia|no sleep\b": "trouble sleeping sleep",
    r"\bmedicine|medication|tablet|pills?\b": "medicine antidepressant treatment",
    r"\bbond|bonding|connect|attachment|love my baby\b": "bonding baby connection",
    r"\bscore|result|percentage|percent|%\b": "result score percentage",
    r"\bhelpline|number|call\b": "helpline Tele-MANAS call",
    r"\bnext baby|next pregnancy|second baby|again\b": "future pregnancy again",
    r"\bangry|anger|irritat\w*\b": "angry irritable anger",
    r"\bbeat|hit|abuse|violence|torture\b": "abuse violence",
    r"\bwhy\b|\bcause[sd]?\b|\breason\b": "causes risk factors",
    r"\bmom|mum|mommy|mummy|amma\b": "mother",
    r"\bpanic\w*|calm\w*|relax\w*|breath\w*\b": "calming exercise breathing panicky",
    r"\btips?\b|feel better|cope|coping|self[- ]care": "self-care tips",
    r"\btreat\w*|\bcur(e|ed|able)\b|get better|recover\w*": "treatment therapy recovery treatable",
    r"\bpregnan\w*|\bantenatal|\bprenatal": "pregnancy antenatal during pregnancy",
    r"high[- ]risk|next step": "high risk result next steps first steps doctor",
}

GREETING = re.compile(r"^\s*(hi|hello|hey|namaste|namaskar|good (morning|afternoon|evening))\W*$", re.I)
THANKS = re.compile(r"^\s*(thanks?|thank you|ok(ay)?|great|nice|cool)\W*$", re.I)
PERSONAL = re.compile(r"\b(my|mine|me)\b.*\b(result|score|risk|percent\w*|level|epds|factor|check)\b|"
                      r"\b(result|score|risk)\b.*\b(mean|means|meaning)\b|\bexplain\b.*\bresult\b", re.I)

CRISIS = re.compile(
    r"suicid|kill (my ?self|myself)|end (my|this) life|want to die|wanna die|better off (dead|without me)|"
    r"no reason to live|harm(ing)? my ?self|hurt(ing)? my ?self|self[- ]harm|cut(ting)? my ?self|overdose|"
    r"(harm|hurt|kill|smother|drown|shake) (my|the) (baby|child|son|daughter)|"
    r"jump (off|from)|hang my ?self|marna chahti|mar jaun", re.I)
PSYCHOSIS = re.compile(
    r"hear(ing)? voices|voices (tell|telling)|seeing things|baby is (evil|possessed|not mine|the devil)|"
    r"someone is (trying|going) to (kill|take|poison)|haven'?t slept (in|for) (days|\d+ days)", re.I)
HOW = re.compile(r"\b(how (can|do|to|should)|tips?|ways?|ideas?|what can i do|help me|advice|suggest\w*)\b", re.I)

# A question must mention at least one of these to be considered in scope.
DOMAIN = re.compile(
    r"bab(y|ies)|mother|mom|mum|amma|pregnan|birth|deliver|postnatal|postpartum|depress|\bppd\b|\bpnd\b|epds|"
    r"score|result|risk|percent|bond|breastfe|feed|sleep|cry|crie|sad|anxi|worr|stress|tension|mood|husband|"
    r"partner|family|in-?laws?|doctor|therap|counsel|medic|tablet|helpline|help|feel|abuse|beat|angry|anger|"
    r"panic|calm|tips?\b|symptom|blues|psychosis|newborn|infant|child|kid|check|private|privacy|answers|"
    r"mamata|treat|cure|harm|love|tired|lonely|alone|cope|guilt|bad mother|weak|hormone|nicu|caesarean|"
    r"c-section|massage|skin|daughter|son\b|father|dad|support|week|month|test|question|history|"
    r"what should i do|what now|next step|energy|concentrat|appetite|emergenc|sign", re.I)
CONFIDENT = 0.20          # above this a question is in scope even without a domain word

ABUSE = re.compile(r"\b(beat(s|ing)?|hit(s|ting)? me|abus\w*|violence|slap\w*|torture\w*|dowry)\b", re.I)

CRISIS_REPLY = (
    "I'm really glad you told me. What you are feeling is serious, and you deserve help **right now**.\n\n"
    "- **Call Tele-MANAS: 14416** or **1-800-891-4416** – free, 24×7, in many Indian languages.\n"
    "- **If you might act on these thoughts, or your baby could be in danger, call 112** or go to the "
    "nearest hospital emergency department now.\n"
    "- If you can, tell someone near you – your husband, mother, a friend – and ask them to stay with you. "
    "If you need to, put your baby down safely in the cot and step away.\n\n"
    "These thoughts are a symptom of an illness that can be treated. You are not alone and things can get better."
)
PSYCHOSIS_REPLY = (
    "What you describe can be a sign of **postpartum psychosis**, which is a medical emergency but treatable.\n\n"
    "- **Call 112 or go to the nearest hospital emergency department now.**\n"
    "- Ask a family member to stay with you and help care for the baby.\n"
    "- For advice you can also call **Tele-MANAS 14416** (24×7, free).\n\n"
    "Getting help quickly is the best thing you can do for yourself and your baby."
)
ABUSE_NOTE = ("\n\nIf someone is hurting you, it is not your fault. You can call the **Women Helpline 181** "
              "(free, 24×7) for advice and protection, or **112** in an emergency.")

OUT_OF_SCOPE = (
    f"I'm {BOT_NAME}, and I can only help with postnatal depression, infant bonding, your PND Care "
    "results and using this website. Try asking something like *\"What does my result mean?\"*, "
    "*\"How can I bond with my baby?\"* or *\"What is the difference between baby blues and PND?\"*\n\n"
    "For any other health question please ask your doctor."
)

DEFAULT_SUGGESTIONS = ["What does my result mean?", "Tips to bond with my baby",
                       "Baby blues or postnatal depression?", "How can my family help?"]
DOC_SUGGESTIONS = {
    "01_what_is_pnd": ["What are the symptoms?", "What causes postnatal depression?"],
    "02_blues_pnd_psychosis": ["What are the symptoms?", "What should I do if I'm high risk?"],
    "03_symptoms": ["Baby blues or postnatal depression?", "How is PND treated?"],
    "04_risk_factors": ["What does my result mean?", "Self-care tips for new mothers"],
    "05_understanding_results": ["What should I do if I'm high risk?", "How often should I repeat the check?"],
    "06_high_risk_next_steps": ["How is PND treated?", "How can my family help?"],
    "07_treatment": ["Can I take medicine while breastfeeding?", "Self-care tips for new mothers"],
    "08_self_care": ["Tips to bond with my baby", "How can I get more sleep?"],
    "09_bonding_basics": ["Tips to bond with my baby", "Will PND affect my baby?"],
    "10_bonding_tips": ["Bonding when I feel depressed", "How can my family help?"],
    "11_future_effects": ["Will it happen again in my next pregnancy?", "How is PND treated?"],
    "12_family_support": ["What should I do if I'm high risk?", "Helpline numbers"],
    "13_helplines_india": ["What should I do if I'm high risk?", "How is PND treated?"],
    "14_myths": ["How is PND treated?", "Tips to bond with my baby"],
    "15_about_site": ["What does my result mean?", "How often should I repeat the check?"],
    "16_feeding_mood": ["How can I get more sleep?", "Tips to bond with my baby"],
}


from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS  # noqa: E402

_SUFFIXES = ("ments", "ment", "ables", "able", "ings", "ing", "ions", "ion", "ies", "ed", "es", "ly", "s")


def stem(tok: str) -> str:
    """Very small suffix stripper so treated/treatment/treatable all match."""
    if len(tok) <= 4:
        return tok
    for suf in _SUFFIXES:
        if tok.endswith(suf) and len(tok) - len(suf) >= 4:
            return tok[: -len(suf)]
    return tok


def word_analyzer(text: str) -> list[str]:
    toks = [stem(t) for t in re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower()) if t not in ENGLISH_STOP_WORDS]
    return toks + [f"{a} {b}" for a, b in zip(toks, toks[1:])]


DEFINE = re.compile(r"^\s*(what is|what's|whats|what are|define|meaning of|explain|tell me about)\b", re.I)


class Retriever:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        docs = [self._doc_text(c) for c in chunks]
        self.word = TfidfVectorizer(analyzer=word_analyzer, sublinear_tf=True)
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        self.Xw = self.word.fit_transform(docs)
        self.Xc = self.char.fit_transform(docs)

    @staticmethod
    def _doc_text(c: Chunk) -> str:
        return f"{c.heading} {c.heading} {c.title} {c.text}"

    @staticmethod
    def expand(q: str) -> str:
        extra = [rep for pat, rep in SYNONYMS.items() if re.search(pat, q, re.I)]
        return q + " " + " ".join(extra)

    def search(self, query: str, k: int = TOP_K) -> list[tuple[Chunk, float]]:
        q = self.expand(query)
        s = 0.65 * (self.Xw @ self.word.transform([q]).T).toarray().ravel() \
            + 0.35 * (self.Xc @ self.char.transform([q]).T).toarray().ravel()
        if DEFINE.search(query):  # definition questions: prefer "What is …" sections
            s = s * np.array([1.25 if c.heading.lower().startswith(("what is", "what ")) else 1.0
                              for c in self.chunks])
        order = np.argsort(-s)[:k]
        return [(self.chunks[i], float(s[i])) for i in order]


def _sources(hits):
    seen, out = set(), []
    for c, _ in hits:
        for s in c.sources[:1]:
            key = (s["name"], s["url"])
            if key not in seen:
                seen.add(key)
                out.append({**s, "section": f"{c.title} – {c.heading}"})
    return out


def _sentences(text: str, n: int) -> str:
    parts = re.split(r"(?<=[.!?])\s+", text)
    return " ".join(parts[:n])


def personal_summary(ctx: dict | None) -> str | None:
    if not ctx:
        return None
    lvl = {"low": "Low risk", "moderate": "Moderate risk", "high": "High risk"}[ctx["risk_level"]]
    band = ("probable postnatal depression" if ctx["epds_score"] >= 13 else
            "possible depression" if ctx["epds_score"] >= 10 else "below the screening threshold")
    lines = [f"Your latest check ({ctx['date']}): **{lvl}**.",
             f"- **EPDS {ctx['epds_score']}/30** – {band}. This measures how you have felt in the past 7 days.",
             f"- **PND risk {ctx['ml_percent']}%** – the chance that a mother with circumstances like yours "
             f"scores 13 or more on the EPDS."]
    if ctx.get("top_factors"):
        f = ", ".join(f"{x['label']} (+{x['points']} points)" for x in ctx["top_factors"][:3])
        lines.append(f"- The answers raising your risk most: {f}.")
    if ctx.get("safety_flag"):
        lines.append("- You mentioned thoughts of harming yourself. Please call **Tele-MANAS 14416** "
                     "(free, 24×7) today, or **112** if you feel unsafe.")
    nxt = {"high": "Please book a doctor's appointment in the next few days and show them this result. "
                   "Tell one person you trust how you have been feeling.",
           "moderate": "Mention how you feel at your next postnatal or vaccination visit, get as much rest and "
                       "support as you can, and repeat the check in 2 weeks.",
           "low": "Keep looking after yourself and repeat the check every few weeks."}[ctx["risk_level"]]
    lines.append(f"\n**Next step:** {nxt}")
    return "\n".join(lines)


def _context_line(ctx: dict | None) -> str:
    if not ctx:
        return "The user is not logged in or has no saved result."
    f = "; ".join(f"{x['label']} (answered {x['answer']}, +{x['points']} pts)" for x in ctx.get("top_factors", []))
    return (f"Date {ctx['date']}; EPDS {ctx['epds_score']}/30; PND risk {ctx['ml_percent']}%; "
            f"overall {ctx['risk_level']} risk; self-harm thoughts reported: {ctx.get('safety_flag')}; "
            f"abuse reported: {ctx.get('abuse_reported')}; answers raising risk: {f or 'none'}")


SYSTEM_PROMPT = f"""You are {BOT_NAME}, a warm and supportive guide inside PND Care, a postnatal depression \
screening website for mothers in India. You help mothers understand their results, postnatal depression, \
infant bonding, self-care and where to get help.

Rules:
- Use ONLY the numbered context passages and the user's result summary. If they do not contain the answer, \
say you are not sure and suggest asking a doctor. Never invent facts or numbers.
- You do not diagnose, and you never name specific medicines or doses. For medicine questions, say a doctor \
must decide.
- If the user mentions self-harm, suicide, harming the baby, or hearing/seeing things, tell them to call \
Tele-MANAS 14416 (24x7, free) or 112 immediately.
- If they mention abuse, mention the Women Helpline 181.
- Write in simple, kind English (the user may not be a native speaker). Keep answers under 170 words. \
Use a short bullet list for tips or steps. Use **bold** for key actions.
- Add citation markers like [1] or [2] after facts taken from the passages.
- Politely decline topics unrelated to pregnancy, postnatal mental health, bonding, or this website."""


def call_llm(question: str, hits, ctx: dict | None, history: list[dict]) -> str | None:
    if not LLM_ENABLED:
        return None
    passages = "\n\n".join(f"[{i + 1}] {c.title} – {c.heading}\n{c.text}" for i, (c, _) in enumerate(hits))
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for h in history[-6:]:
        if h.get("role") in ("user", "assistant") and h.get("content"):
            msgs.append({"role": h["role"], "content": str(h["content"])[:1200]})
    msgs.append({"role": "user", "content":
                 f"Context passages:\n{passages}\n\nUser's latest result: {_context_line(ctx)}\n\nQuestion: {question}"})
    body = json.dumps({"model": LLM_MODEL, "messages": msgs, "temperature": 0.3, "max_tokens": 500}).encode()
    req = urllib.request.Request(f"{LLM_BASE_URL}/chat/completions", data=body, method="POST",
                                 headers={"Content-Type": "application/json",
                                          "Authorization": f"Bearer {LLM_API_KEY}"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            data = json.loads(r.read().decode())
        text = data["choices"][0]["message"]["content"].strip()
        return text or None
    except (urllib.error.URLError, KeyError, IndexError, ValueError, TimeoutError) as e:
        print(f"[{BOT_NAME}] LLM call failed, using retrieval answer: {e}")
        return None


class Mamata:
    def __init__(self):
        self.chunks = load_kb()
        self.retriever = Retriever(self.chunks)

    def info(self):
        return {"name": BOT_NAME, "tagline": BOT_TAGLINE, "mode": "llm" if LLM_ENABLED else "retrieval",
                "documents": len({c.doc for c in self.chunks}), "passages": len(self.chunks)}

    def _extractive(self, msg, personal, ctx, hits) -> str:
        parts = []
        if personal:
            ps = personal_summary(ctx)
            if ps:
                return ps
            parts.append("You don't have a saved result yet – log in and take a wellbeing check, and I can "
                         "explain your own scores. Here is how results work:")
            res = [c for c in self.chunks if c.doc == "05_understanding_results"][:3]
            parts += [f"- **{c.heading}:** {_sentences(c.text, 2)}" for c in res]
            return "\n".join(parts)
        best = hits[0][1]
        c0 = hits[0][0]
        if HOW.search(msg):  # "how can I / tips" → a short list from the best-matching guide
            secs = [c for c in self.chunks if c.doc == c0.doc]
            pick = secs[:4] if c0 in secs[:4] else [c0] + secs[:3]
            pick = sorted(pick, key=lambda c: c.id)
            return "Here are some things that can help:\n" + "\n".join(
                f"- **{c.heading}:** {_sentences(c.text, 2)}" for c in pick)
        parts.append(f"**{c0.heading}**\n{c0.text}")
        second = next((c for c, sc in hits[1:] if c.doc != c0.doc and sc >= best * 0.7), None)
        if second:
            parts.append(f"**{second.heading}**\n{_sentences(second.text, 2)}")
        return "\n\n".join(parts)

    def reply(self, message: str, history: list[dict] | None = None, ctx: dict | None = None) -> dict:
        msg = (message or "").strip()[:1000]
        history = history or []
        base = {"crisis": False, "sources": [], "mode": "rule", "suggestions": DEFAULT_SUGGESTIONS}

        if CRISIS.search(msg):
            return {**base, "answer": CRISIS_REPLY, "crisis": True,
                    "suggestions": ["What should I do if I'm high risk?", "How is PND treated?"]}
        if PSYCHOSIS.search(msg):
            return {**base, "answer": PSYCHOSIS_REPLY, "crisis": True,
                    "suggestions": ["Baby blues or postnatal depression?", "Helpline numbers"]}
        if not msg or GREETING.match(msg):
            hello = f"Hello! I'm **{BOT_NAME}**, {BOT_TAGLINE}. "
            hello += ("I can explain your latest result, " if ctx else "I can explain PND Care results, ")
            hello += "answer questions about postnatal depression and bonding, and share tips. What would you like to know?"
            return {**base, "answer": hello}
        if THANKS.match(msg):
            return {**base, "answer": "You're welcome. Take care of yourself – I'm here whenever you want to talk."}

        # "my result" questions are answered from the mother's own result; without one, answer from the guides
        personal = bool(PERSONAL.search(msg)) and ctx is not None
        hits = self.retriever.search(msg)
        if hits[0][1] < CONFIDENT and history:  # weak match: a follow-up may need the previous question for context
            prev = next((h["content"] for h in reversed(history) if h.get("role") == "user"), "")
            if prev:
                hits = self.retriever.search(f"{prev} {msg}")
        if personal and not any(c.doc == "05_understanding_results" for c, _ in hits[:2]):
            extra = [h for h in self.retriever.search("what does my EPDS score and PND risk percentage result mean")
                     if h[0].doc == "05_understanding_results"][:1]
            hits = (extra + hits)[:TOP_K]
        best = hits[0][1]
        abuse = bool(ABUSE.search(msg))

        in_scope = best >= CONFIDENT or (best >= MIN_SCORE and DOMAIN.search(msg))
        if not in_scope and not personal:
            return {**base, "answer": OUT_OF_SCOPE + (ABUSE_NOTE if abuse else ""), "mode": "retrieval"}

        top = [h for h in hits if h[1] >= max(MIN_SCORE, best * 0.55)][:TOP_K]
        sugg = DOC_SUGGESTIONS.get(top[0][0].doc, DEFAULT_SUGGESTIONS)

        llm = call_llm(msg, top, ctx, history)
        if llm:
            answer, mode = llm, "llm"
        else:
            mode = "retrieval"
            answer = self._extractive(msg, personal, ctx, hits)
        if abuse and "181" not in answer:
            answer += ABUSE_NOTE
        return {**base, "answer": answer, "mode": mode, "sources": _sources(top[:3]), "suggestions": sugg[:3]}
