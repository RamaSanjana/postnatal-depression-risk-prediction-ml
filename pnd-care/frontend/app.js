/* PND Care – single-page frontend (no build step). Routes use the URL hash. */
const $app = document.getElementById("app");
const $nav = document.getElementById("nav");
const store = {
  get token() { try { return localStorage.getItem("pnd_token"); } catch { return null; } },
  set token(v) { try { v ? localStorage.setItem("pnd_token", v) : localStorage.removeItem("pnd_token"); } catch {} },
  get user() { try { return JSON.parse(localStorage.getItem("pnd_user") || "null"); } catch { return null; } },
  set user(v) { try { v ? localStorage.setItem("pnd_user", JSON.stringify(v)) : localStorage.removeItem("pnd_user"); } catch {} },
};
let QUESTIONS = null;
let draft = null; // in-progress questionnaire answers

const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmtDate = (iso) => new Date(iso).toLocaleDateString(undefined, { day: "numeric", month: "short", year: "numeric" });
const fmtTime = (iso) => new Date(iso).toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit" });
const LEVEL_TEXT = { low: "Low risk", moderate: "Moderate risk", high: "High risk" };

async function api(path, { method = "GET", body } = {}) {
  const headers = { "Content-Type": "application/json" };
  if (store.token) headers.Authorization = `Bearer ${store.token}`;
  const res = await fetch(`/api${path}`, { method, headers, body: body ? JSON.stringify(body) : undefined });
  const data = await res.json().catch(() => ({}));
  if (res.status === 401 && store.token) { logout(false); throw new Error("Your session expired. Please log in again."); }
  if (!res.ok) {
    const d = data.detail;
    throw new Error(Array.isArray(d) ? d.map((x) => x.msg).join(", ") : d || "Something went wrong");
  }
  return data;
}

function logout(redirect = true) {
  store.token = null; store.user = null; draft = null; Chat.reset();
  if (redirect) location.hash = "#/";
  renderNav();
}

function renderNav() {
  const r = location.hash || "#/";
  const link = (h, t) => `<a href="${h}" class="${r.startsWith(h) && h !== "#/" ? "active" : ""}">${t}</a>`;
  $nav.innerHTML = store.token
    ? link("#/assess", "New check") + link("#/history", "My history") + link("#/model", "About the model") +
      `<button id="logout">Log out</button>`
    : link("#/model", "About the model") + link("#/login", "Log in") + `<a href="#/register" class="btn" style="padding:.45rem 1rem">Sign up</a>`;
  document.getElementById("logout")?.addEventListener("click", () => logout());
}

const loading = () => { $app.innerHTML = `<div class="spinner" role="status" aria-label="Loading"></div>`; };
const requireAuth = () => { if (!store.token) { location.hash = "#/login"; return false; } return true; };

/* ---------------- pages ---------------- */
/* ---------------- illustrations ---------------- */
function flower(id = "f") {
  // Mamata's avatar: a smiling marigold.
  const petals = (n, r, rx, ry, fill) => Array.from({ length: n }, (_, i) =>
    `<ellipse cx="50" cy="${50 - r}" rx="${rx}" ry="${ry}" fill="${fill}" transform="rotate(${(360 / n) * i + (n === 10 ? 18 : 0)} 50 50)"/>`).join("");
  return `<svg viewBox="0 0 100 100" class="avatar" aria-hidden="true">
    <circle cx="50" cy="50" r="49" fill="#fff"/>
    ${petals(12, 28, 11, 17, "#ffb320")}${petals(10, 18, 9, 13, "#ff8a1f")}
    <circle cx="50" cy="50" r="17" fill="#ff4f7b"/>
    <circle cx="44" cy="47" r="2.6" fill="#2a1740"/><circle cx="56" cy="47" r="2.6" fill="#2a1740"/>
    <path d="M43 54 q7 6 14 0" stroke="#2a1740" stroke-width="2.6" fill="none" stroke-linecap="round"/></svg>`;
}

function heroScene() {
  const petals = [[60, 0, 9], [120, 2.5, 11], [300, 1.2, 10], [345, 4, 12], [210, 6, 9.5], [30, 7.5, 11], [260, 3.2, 13]]
    .map(([x, d, t], i) => `<ellipse class="petal" cx="${x}" cy="40" rx="7" ry="4" fill="${i % 2 ? "#ff8a1f" : "#ffb320"}" style="animation-delay:${d}s;animation-duration:${t}s"/>`).join("");
  const rays = Array.from({ length: 18 }, (_, i) =>
    `<rect x="196" y="22" width="8" height="30" rx="4" fill="#ffc94d" opacity=".55" transform="rotate(${i * 20} 200 200)"/>`).join("");
  return `<svg viewBox="0 0 400 400" role="img" aria-label="A mother gently rocking her baby in front of a rising sun">
    <defs>
      <radialGradient id="sunG" cx="50%" cy="45%" r="60%"><stop offset="0" stop-color="#ffe08a"/><stop offset=".55" stop-color="#ffb320"/><stop offset="1" stop-color="#ff7a59"/></radialGradient>
      <linearGradient id="dress" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#7a5cf6"/><stop offset="1" stop-color="#5634dc"/></linearGradient>
      <linearGradient id="wrap" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#7fd8ff"/><stop offset="1" stop-color="#3db8ff"/></linearGradient>
      <clipPath id="disc"><circle cx="200" cy="200" r="196"/></clipPath>
    </defs>
    <g class="rays">${rays}</g>
    <circle class="sun" cx="200" cy="200" r="150" fill="url(#sunG)"/>
    <g clip-path="url(#disc)">
      <g class="sway">
        <path d="M96 400 C100 318 132 268 200 262 C268 268 300 318 304 400 Z" fill="url(#dress)"/>
        <rect x="185" y="236" width="30" height="34" rx="12" fill="#2a1740"/>
        <g transform="translate(0 14)">
          <circle cx="200" cy="200" r="40" fill="#2a1740"/>
          <circle cx="234" cy="166" r="17" fill="#43275f"/>
          <path d="M159 204 C152 160 200 146 230 166 C244 176 244 196 241 206 C232 182 190 174 159 204 Z" fill="#43275f"/>
        </g>
        <g>
          <ellipse cx="206" cy="312" rx="66" ry="30" fill="url(#wrap)" transform="rotate(-12 206 312)"/>
          <circle cx="258" cy="298" r="22" fill="#4a2d6b"/>
          <path d="M248 300 q6 5 12 0" stroke="#ffd7e2" stroke-width="2.5" fill="none" stroke-linecap="round"/>
          <path d="M120 330 C150 362 250 360 292 316" stroke="#ff4f7b" stroke-width="20" fill="none" stroke-linecap="round"/>
        </g>
        <path class="beat" d="M286 246 c-8-12-26-4-18 10 l18 16 18-16 c8-14-10-22-18-10z" fill="#ff4f7b" stroke="#fff" stroke-width="3"/>
      </g>
    </g>
    ${petals}
    <circle cx="80" cy="110" r="4" fill="#fff" opacity=".9"/><circle cx="330" cy="90" r="3" fill="#fff" opacity=".9"/><circle cx="350" cy="250" r="5" fill="#fff" opacity=".7"/>
  </svg>`;
}

function pageHome() {
  const cta = store.token
    ? `<a class="btn" href="#/assess">Start a wellbeing check</a><a class="btn ghost" href="#/history">View my history</a>`
    : `<a class="btn" href="#/register">Create a free account</a><a class="btn ghost" href="#/login">I have an account</a>`;
  $app.innerHTML = `
  <section class="hero">
    <div>
      <span class="pill">Postnatal wellbeing check · about 8 minutes</span>
      <h1>How have you really been feeling since your baby arrived?</h1>
      <p class="lead">About 1 in 5 new mothers in India experience postnatal depression, and many never get help.
      Answer a few private questions and get a clear, kind read-out of your risk, what it means and what to do next.</p>
      <div class="btn-row">${cta}</div>
    </div>
    <div class="hero-art" id="hero-art">${heroScene()}</div>
  </section>
  <section class="steps" aria-label="How it works">
    <div class="step"><div class="num">1</div><h3>Answer four short sections</h3><p>Your family, pregnancy and baby, then the 10 EPDS questions doctors and midwives use.</p></div>
    <div class="step"><div class="num">2</div><h3>See your result</h3><p>Your EPDS score, your PND risk percentage, the answers raising it and clear next steps.</p></div>
    <div class="step"><div class="num">3</div><h3>Track and talk</h3><p>Every check is saved to your history, and Mamata can explain your result any time.</p></div>
  </section>
  <section class="meet">
    <div>${flower().replace('class="avatar"', 'class="avatar-lg"')}</div>
    <div>
      <h2>Meet Mamata, your postnatal &amp; bonding guide</h2>
      <p>Ask anything about postnatal depression, bonding with your baby or your own result. Mamata answers from trusted sources like the NHS, WHO and UNICEF, and always points you to real help when you need it.</p>
      <div class="chips">${["Baby blues or postnatal depression?", "Tips to bond with my baby", "How can my family help?"]
        .map((q) => `<button type="button" data-ask="${esc(q)}">${esc(q)}</button>`).join("")}</div>
    </div>
  </section>`;
  $app.querySelectorAll("[data-ask]").forEach((b) => b.addEventListener("click", () => Chat.ask(b.dataset.ask)));
  // Optional real video: drop a file at frontend/media/hero.mp4 and it replaces the illustration.
  fetch("/static/media/hero.mp4", { method: "HEAD" }).then((r) => {
    if (r.ok && !matchMedia("(prefers-reduced-motion: reduce)").matches)
      document.getElementById("hero-art").innerHTML = `<video src="/static/media/hero.mp4" autoplay muted loop playsinline aria-label="Mother and baby"></video>`;
  }).catch(() => {});
}

function pageAuth(mode) {
  const reg = mode === "register";
  $app.innerHTML = `
  <div class="auth card">
    <h2>${reg ? "Create your account" : "Welcome back"}</h2>
    <p class="muted small">${reg ? "Your answers are stored privately and only you can see them." : "Log in to continue your wellbeing checks."}</p>
    <form id="f" novalidate>
      ${reg ? `<div class="field"><label class="lbl" for="name">Your name</label><input id="name" type="text" autocomplete="name" required></div>` : ""}
      <div class="field"><label class="lbl" for="email">Email</label><input id="email" type="email" autocomplete="email" required></div>
      <div class="field"><label class="lbl" for="pw">Password</label><input id="pw" type="password" autocomplete="${reg ? "new-password" : "current-password"}" minlength="8" required>
      ${reg ? `<div class="small muted" style="margin-top:.3rem">At least 8 characters</div>` : ""}</div>
      <div id="err"></div>
      <button class="btn" style="width:100%" type="submit">${reg ? "Create account" : "Log in"}</button>
    </form>
    <p class="small muted" style="margin-top:1rem;text-align:center">${reg ? `Already registered? <a href="#/login">Log in</a>` : `New here? <a href="#/register">Create an account</a>`}</p>
  </div>`;
  document.getElementById("f").addEventListener("submit", async (e) => {
    e.preventDefault();
    const btn = e.target.querySelector("button"); btn.disabled = true;
    const body = { email: document.getElementById("email").value, password: document.getElementById("pw").value };
    if (reg) body.name = document.getElementById("name").value;
    try {
      const r = await api(`/auth/${mode}`, { method: "POST", body });
      store.token = r.token; store.user = r.user;
      location.hash = reg ? "#/assess" : "#/history";
    } catch (ex) {
      document.getElementById("err").innerHTML = `<p class="error">${esc(ex.message)}</p>`;
      btn.disabled = false;
    }
  });
}

async function pageAssess() {
  if (!requireAuth()) return;
  if (!QUESTIONS) { loading(); QUESTIONS = await api("/questions"); }
  if (!draft) draft = { step: 0, answers: {}, epds: Array(10).fill(null), weeks: "" };
  renderStep();
}

function renderStep() {
  const s = draft.step, nSec = QUESTIONS.sections.length, total = nSec + 1;
  const bar = `<div class="progress">${Array.from({ length: total }, (_, i) => `<span class="${i <= s ? "on" : ""}"></span>`).join("")}</div>`;
  const radio = (name, value, label, checked) =>
    `<label class="opt"><input type="radio" name="${esc(name)}" value="${esc(value)}" ${checked ? "checked" : ""}><span>${esc(label)}</span></label>`;
  let body = "";
  if (s < nSec) {
    const sec = QUESTIONS.sections[s];
    const offset = QUESTIONS.sections.slice(0, s).reduce((n, x) => n + x.questions.length, 0);
    body = `<span class="step-label">Step ${s + 1} of ${total}</span><h2>${esc(sec.title)}</h2>
      <p class="muted small">Your answers are private. Choose what fits best — there are no right or wrong answers.</p>` +
      sec.questions.map((q, i) => {
        const head = `<div class="q-text"><span class="q-num">${offset + i + 1}.</span>${esc(q.text)}</div>${q.hint ? `<div class="small muted" style="margin:-.3rem 0 .5rem">${esc(q.hint)}</div>` : ""}`;
        if (q.type === "number")
          return `<div class="q" data-key="${esc(q.key)}" data-num="1">${head}<input type="number" class="num-in" min="${q.min}" max="${q.max}" style="max-width:140px" value="${esc(draft.answers[q.key] ?? "")}"></div>`;
        return `<div class="q" data-key="${esc(q.key)}">${head}<div class="opts">${q.options.map((o, j) =>
          radio(`r${offset + i}`, o, q.labels ? q.labels[j] : o, draft.answers[q.key] === o)).join("")}</div></div>`;
      }).join("") +
      (s === 0 ? `<div class="q"><label class="q-text" for="weeks">How many weeks ago did you give birth? <span class="muted small">(optional)</span></label>
      <input id="weeks" type="number" min="0" max="104" style="max-width:140px" value="${esc(draft.weeks)}"></div>` : "");
  } else {
    body = `<span class="step-label">Step ${total} of ${total} · EPDS</span><h2>In the past 7 days…</h2>
      <p class="muted small">Edinburgh Postnatal Depression Scale (Cox, Holden &amp; Sagovsky, 1987). Please check the answer that comes closest to how you have felt <b>in the past 7 days</b>, not just how you feel today.</p>` +
      QUESTIONS.epds.map((q, i) => `<div class="q" data-idx="${i}"><div class="q-text"><span class="q-num">${q.id}.</span>${esc(q.text)}</div>
      <div class="opts">${q.options.map((o, j) => radio(`e${i}`, j, o, draft.epds[i] === j)).join("")}</div></div>`).join("");
  }
  const last = s === total - 1;
  $app.innerHTML = `<div class="card">${bar}<form id="qf" novalidate>${body}<div id="err"></div>
    <div class="btn-row" style="margin-top:1.25rem">
      ${s > 0 ? `<button type="button" class="btn ghost" id="back">Back</button>` : ""}
      <button type="submit" class="btn">${last ? "See my result" : "Continue"}</button>
    </div></form></div>`;
  window.scrollTo({ top: 0 });

  const form = document.getElementById("qf");
  const saveInputs = () => {
    const w = document.getElementById("weeks"); if (w) draft.weeks = w.value;
    form.querySelectorAll(".q[data-num]").forEach((q) => { draft.answers[q.dataset.key] = q.querySelector("input").value; });
  };
  form.addEventListener("change", (e) => {
    const t = e.target, q = t.closest(".q"); if (!q) return;
    q.classList.remove("missing");
    if (t.type !== "radio") return;
    if (q.dataset.key) draft.answers[q.dataset.key] = t.value;
    else draft.epds[+q.dataset.idx] = +t.value;
  });
  document.getElementById("back")?.addEventListener("click", () => { saveInputs(); draft.step--; renderStep(); });
  form.addEventListener("submit", async (e) => {
    e.preventDefault(); saveInputs();
    const missing = [...form.querySelectorAll(".q[data-key], .q[data-idx]")].filter((q) => {
      if (q.dataset.idx !== undefined) return draft.epds[+q.dataset.idx] === null;
      const v = draft.answers[q.dataset.key];
      if (q.dataset.num) { const inp = q.querySelector("input"); return v === "" || v == null || +v < +inp.min || +v > +inp.max; }
      return !v;
    });
    missing.forEach((q) => q.classList.add("missing"));
    if (missing.length) {
      document.getElementById("err").innerHTML = `<p class="error">Please answer the ${missing.length} highlighted question${missing.length > 1 ? "s" : ""}.</p>`;
      missing[0].scrollIntoView({ behavior: "smooth", block: "center" });
      return;
    }
    if (!last) { draft.step++; renderStep(); return; }
    const btn = form.querySelector("button[type=submit]"); btn.disabled = true; btn.textContent = "Analysing…";
    try {
      const r = await api("/assessments", { method: "POST", body: {
        answers: { ...draft.answers, Age: +draft.answers.Age }, epds: draft.epds,
        weeks_postpartum: draft.weeks === "" ? null : +draft.weeks } });
      draft = null;
      location.hash = `#/result/${r.id}`;
    } catch (ex) {
      document.getElementById("err").innerHTML = `<p class="error">${esc(ex.message)}</p>`;
      btn.disabled = false; btn.textContent = "See my result";
    }
  });
}

function ring(pct, color) {
  const r = 52, c = 2 * Math.PI * r, off = c * (1 - pct / 100);
  return `<div class="ring"><svg viewBox="0 0 120 120" aria-hidden="true">
    <circle cx="60" cy="60" r="${r}" stroke="var(--line)" stroke-width="12" fill="none"/>
    <circle class="arc" cx="60" cy="60" r="${r}" stroke="${color}" stroke-width="12" fill="none" stroke-linecap="round"
      stroke-dasharray="${c}" stroke-dashoffset="${c}" data-off="${off}"/></svg>
    <div class="val"><div><b>${pct.toFixed(0)}%</b><small>PND risk</small></div></div></div>`;
}

async function pageResult(id) {
  if (!requireAuth()) return;
  loading();
  let a;
  try { a = await api(`/assessments/${id}`); } catch (e) { $app.innerHTML = `<p class="error">${esc(e.message)}</p>`; return; }
  const color = { low: "var(--low)", moderate: "var(--mod)", high: "var(--high)" }[a.risk_level];
  const band = a.epds_score >= 13 ? "probable depression" : a.epds_score >= 10 ? "possible depression" : "below the screening threshold";
  const headline = a.pnd_screen_positive
    ? "Your answers suggest you may be experiencing postnatal depression."
    : a.epds_score >= 10
      ? "Some of your answers suggest you could be at risk of postnatal depression."
      : a.risk_level === "moderate"
        ? "You don't show strong symptoms now, but your circumstances raise your risk."
        : "Your answers do not suggest postnatal depression right now.";
  const factors = (a.top_factors || []).length ? `
    <section class="card">
      <h3>What is raising your risk score</h3>
      <p class="small muted">These answers push your PND risk up the most. Each number is how many percentage points lower your risk would be with the lowest-risk answer to that question, everything else unchanged.</p>
      <ul class="next">${a.top_factors.map((f) => `<li><b>${esc(f.label)}</b> <span class="muted">(you answered “${esc(f.answer)}”)</span> — ${f.points} points</li>`).join("")}</ul>
    </section>` : "";
  const abuse = a.abuse_reported ? `
    <section class="card" style="border-color:var(--mod)">
      <h3>Support if you are experiencing abuse</h3>
      <p class="small" style="margin:0">You don't have to deal with this alone. In India you can call the <a href="tel:181"><b>Women Helpline 181</b></a> (24×7, free) for advice, counselling and protection, or <a href="tel:112"><b>112</b></a> in an emergency.</p>
    </section>` : "";
  const safety = a.safety_flag ? `
    <section class="safety" role="alert">
      <h2>Please reach out for support today</h2>
      <p>You told us you have had thoughts of harming yourself. You don't have to face this alone, and help is available right now.</p>
      <p><a class="call" href="tel:14416">Call Tele-MANAS 14416</a><a class="call" href="tel:18008914416">1-800-891-4416</a></p>
      <p class="small">Free, confidential and available 24×7 across India. If you are in immediate danger, call <a href="tel:112"><b>112</b></a> or go to the nearest hospital. Telling your partner, a family member or your doctor today can also help.</p>
    </section>` : "";
  const next = {
    high: ["Book an appointment with your doctor, gynaecologist or midwife this week and show them this result.",
      "Tell someone you trust how you have been feeling.", "Postnatal depression is common and very treatable — talking therapy and, where needed, medication work well."],
    moderate: ["Mention how you've been feeling at your next postnatal or vaccination visit.",
      "Rest when you can, accept help with night feeds and chores, and stay connected with people you trust.", "Repeat this check in 2 weeks — if scores rise, see your doctor sooner."],
    low: ["Keep looking after yourself — sleep, food, light activity and support all matter.",
      "Feelings can change in the first year; repeat this check every few weeks.", "If you start feeling low or anxious most days, talk to your doctor."],
  }[a.risk_level];
  const pos = (a.epds_score / 30) * 100;
  $app.innerHTML = `<div class="stack">
    ${safety}
    <section class="card result-head">
      ${ring(a.ml_percent, color)}
      <div>
        <span class="badge ${a.risk_level}">${LEVEL_TEXT[a.risk_level]}</span>
        <h1 style="font-size:1.75rem;margin-top:.6rem">${headline}</h1>
        <p class="muted small">Check from ${fmtDate(a.created_at)} at ${fmtTime(a.created_at)}${a.weeks_postpartum != null ? ` · ${a.weeks_postpartum} weeks after birth` : ""}</p>
      </div>
    </section>
    <section class="grid-2">
      <div class="card">
        <h3>EPDS score</h3>
        <div class="stat">${a.epds_score}<span class="muted" style="font-size:1rem"> / 30</span></div>
        <div class="scale" aria-hidden="true"><i style="width:33.3%;background:var(--low)"></i><i style="width:10%;background:var(--mod)"></i><i style="width:56.7%;background:var(--high)"></i></div>
        <div class="scale-marker" aria-hidden="true"><b style="left:${pos}%"></b></div>
        <div class="scale-legend"><span>0</span><span>10</span><span>13</span><span>30</span></div>
        <p class="small muted" style="margin-top:.75rem">Your score is <b>${band}</b>. A score of 13 or more is the usual threshold for probable postnatal depression; 10–12 suggests possible depression.</p>
      </div>
      <div class="card">
        <h3>PND risk from your circumstances</h3>
        <div class="stat">${a.ml_percent}%</div>
        <p class="small muted" style="margin-top:.75rem">Estimated by our ${esc(a.model_name)} model from your answers about your family, support, pregnancy and baby. It is the probability that a mother with these circumstances scores 13 or more on the EPDS, learned from 800 mothers in a published postpartum study. <a href="#/model">How the model works</a></p>
      </div>
    </section>
    ${factors}
    ${abuse}
    <section class="card ask-card">
      <h3>Questions about this result? Ask Mamata</h3>
      <p class="small muted">Mamata can explain your scores, suggest what to do next and share tips for you and your baby.</p>
      <div class="chips">${["What does my result mean?", "What should I do next?", "Tips to bond with my baby", "Will this affect my baby later?", "Self-care tips for me"]
        .map((q) => `<button type="button" data-ask="${esc(q)}">${esc(q)}</button>`).join("")}</div>
    </section>
    <section class="card">
      <h3>What to do next</h3>
      <ul class="next">${next.map((n) => `<li>${n}</li>`).join("")}</ul>
      <p class="small muted" style="margin:1rem 0 0">This is a screening result, not a diagnosis. Only a qualified health professional can diagnose postnatal depression.</p>
    </section>
    <div class="btn-row"><a class="btn" href="#/history">See my history</a><a class="btn ghost" href="#/assess">Take another check</a></div>
  </div>`;
  requestAnimationFrame(() => requestAnimationFrame(() =>
    $app.querySelectorAll(".ring .arc").forEach((c) => c.setAttribute("stroke-dashoffset", c.dataset.off))));
  Chat.assessmentId = a.id;
  $app.querySelectorAll("[data-ask]").forEach((b) => b.addEventListener("click", () => Chat.ask(b.dataset.ask)));
  // High-risk results: Mamata opens once with a personal explanation and next steps.
  const seenKey = `pnd_mamata_seen_${a.id}`;
  let seen = false;
  try { seen = !!sessionStorage.getItem(seenKey); sessionStorage.setItem(seenKey, "1"); } catch {}
  if ((a.risk_level === "high" || a.safety_flag) && !seen) setTimeout(() => Chat.ask("What does my result mean?", { hidden: true }), 900);
}

async function pageHistory() {
  if (!requireAuth()) return;
  loading();
  let list;
  try { list = await api("/assessments"); } catch (e) { $app.innerHTML = `<p class="error">${esc(e.message)}</p>`; return; }
  const user = store.user;
  if (!list.length) {
    $app.innerHTML = `<div class="card empty"><h2>No checks yet</h2><p class="muted">Hi ${esc(user?.name)}, your first wellbeing check takes about 8 minutes.</p><a class="btn" href="#/assess">Start now</a></div>`;
    return;
  }
  $app.innerHTML = `<div class="stack">
    <div><h1 style="font-size:2rem">Hi ${esc(user?.name)}</h1><p class="muted">Your wellbeing checks, newest first.</p></div>
    ${list.length > 1 ? `<section class="card"><h3>EPDS score over time</h3><p class="small muted">Dashed lines mark 10 (possible) and 13 (probable depression).</p>${trendChart([...list].reverse())}</section>` : ""}
    <section class="card">${list.map((a) => `
      <div class="hist-row">
        <div><b>${fmtDate(a.created_at)}</b> <span class="muted small">${fmtTime(a.created_at)}</span>${a.safety_flag ? ` <span class="badge high" style="font-size:.75rem">safety alert</span>` : ""}</div>
        <div class="hide-sm small">EPDS <b>${a.epds_score}</b> · ML <b>${a.ml_percent}%</b></div>
        <span class="badge ${a.risk_level}">${LEVEL_TEXT[a.risk_level]}</span>
        <a href="#/result/${a.id}" class="small">View</a>
      </div>`).join("")}</section>
  </div>`;
  bindTrendHover();
}

function trendChart(items) {
  const W = 640, H = 220, L = 34, R = 16, T = 14, B = 30;
  const x = (i) => L + (items.length === 1 ? (W - L - R) / 2 : (i * (W - L - R)) / (items.length - 1));
  const y = (v) => T + (1 - v / 30) * (H - T - B);
  const pts = items.map((a, i) => [x(i), y(a.epds_score)]);
  const grid = [0, 10, 13, 20, 30].map((v) => `<line x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}" stroke="var(--line)" ${v === 10 || v === 13 ? 'stroke-dasharray="4 4"' : ""}/>
    <text x="${L - 8}" y="${y(v) + 4}" font-size="11" fill="var(--ink-3)" text-anchor="end">${v}</text>`).join("");
  const labels = items.map((a, i) => (items.length <= 8 || i % Math.ceil(items.length / 8) === 0)
    ? `<text x="${x(i)}" y="${H - 8}" font-size="11" fill="var(--ink-3)" text-anchor="middle">${new Date(a.created_at).toLocaleDateString(undefined, { day: "numeric", month: "short" })}</text>` : "").join("");
  const dots = items.map((a, i) => `<circle cx="${pts[i][0]}" cy="${pts[i][1]}" r="5" fill="var(--accent)" stroke="var(--surface)" stroke-width="2"/>
    <circle class="hit" cx="${pts[i][0]}" cy="${pts[i][1]}" r="16" fill="transparent" data-tip="${fmtDate(a.created_at)} · EPDS ${a.epds_score} · ML ${a.ml_percent}%"/>`).join("");
  return `<div class="chart-wrap"><svg viewBox="0 0 ${W} ${H}" role="img" aria-label="EPDS scores over time">
    ${grid}${labels}<polyline points="${pts.map((p) => p.join(",")).join(" ")}" fill="none" stroke="var(--accent)" stroke-width="2"/>${dots}</svg><div class="tip"></div></div>`;
}
function bindTrendHover() {
  const wrap = document.querySelector(".chart-wrap"); if (!wrap) return;
  const tip = wrap.querySelector(".tip"), svg = wrap.querySelector("svg");
  wrap.querySelectorAll(".hit").forEach((c) => {
    c.addEventListener("mouseenter", () => {
      const sr = svg.getBoundingClientRect(), k = sr.width / svg.viewBox.baseVal.width;
      tip.textContent = c.dataset.tip; tip.style.left = `${c.cx.baseVal.value * k}px`; tip.style.top = `${c.cy.baseVal.value * k}px`; tip.style.opacity = 1;
    });
    c.addEventListener("mouseleave", () => (tip.style.opacity = 0));
  });
}

async function pageModel() {
  loading();
  const m = await api("/model-info");
  const rows = Object.entries(m.models).sort((a, b) => b[1].auc - a[1].auc);
  const f = (v) => (v == null ? "—" : v.toFixed(3));
  const best = m.models[m.best_model], bl = m.baseline;
  const kRows = Object.entries(m.feature_count_experiment);
  const imp = Object.entries(m.importance), maxImp = Math.max(...imp.map((x) => x[1]));
  $app.innerHTML = `<div class="stack">
    <div><span class="pill">Transparency</span><h1 style="font-size:2rem">How the prediction works</h1>
    <p class="muted">Two parts work together. The <b>EPDS</b> — a validated clinical questionnaire — measures how you have felt in the past week.
    A <b>${esc(m.best_model)}</b> model estimates your <b>risk</b> of postnatal depression from your circumstances, trained on ${m.dataset.rows} mothers from a published Bangladesh postpartum study, using EPDS ≥ 13 as the outcome.</p></div>
    <section class="grid-3">
      <div class="card"><div class="small muted">Mothers in training data</div><div class="stat">${m.dataset.rows}</div><p class="small muted" style="margin:.4rem 0 0">${(m.dataset.positive_rate * 100).toFixed(0)}% scored EPDS ≥ 13</p></div>
      <div class="card"><div class="small muted">Website model accuracy (ROC AUC)</div><div class="stat">${m.feature_count_experiment[m.chosen_k].auc.toFixed(2)}</div><p class="small muted" style="margin:.4rem 0 0">95% CI ${m.feature_count_experiment[m.chosen_k].ci95[0].toFixed(2)}–${m.feature_count_experiment[m.chosen_k].ci95[1].toFixed(2)}, ${m.features.length} questions, 25-fold cross-validation</p></div>
      <div class="card"><div class="small muted">Questions used</div><div class="stat">${m.features.length}</div><p class="small muted" style="margin:.4rem 0 0">chosen from ${m.dataset.candidate_features} candidate factors</p></div>
    </section>
    <section class="card"><h3>Model comparison — all ${m.dataset.candidate_features} factors</h3>
      <div class="table-scroll"><table class="metrics"><thead><tr><th>Model</th><th>AUC</th><th>95% CI</th><th>Accuracy</th><th>Sensitivity</th><th>Specificity</th><th>F1</th><th>p vs best</th></tr></thead>
      <tbody>${rows.map(([n, v]) => `<tr class="${n === m.best_model ? "best" : ""}"><td>${esc(n)}</td><td>${f(v.auc)}</td><td>${v.auc_ci95[0].toFixed(2)}–${v.auc_ci95[1].toFixed(2)}</td><td>${f(v.accuracy)}</td><td>${f(v.sensitivity)}</td><td>${f(v.specificity)}</td><td>${f(v.f1)}</td><td>${v.p_vs_best == null ? "—" : v.p_vs_best < 0.001 ? "&lt;0.001" : v.p_vs_best.toFixed(3)}</td></tr>`).join("")}</tbody></table></div>
      <p class="small muted" style="margin:1rem 0 0">Nested 5-fold grid search inside repeated stratified 5-fold CV. p-values: Nadeau–Bengio corrected resampled t-test. The EPDS and PHQ-9 scores are never used as inputs.</p>
    </section>
    <section class="grid-2">
      <div class="card"><h3>How many questions are needed?</h3>
        <p class="small muted">Questions were selected inside each training fold, so these scores include the selection step.</p>
        <table class="metrics"><thead><tr><th>Questions</th><th>AUC</th></tr></thead><tbody>${kRows.map(([k, v]) =>
          `<tr class="${String(k) === String(m.chosen_k) ? "best" : ""}"><td>${k === "all" ? "All " + m.dataset.candidate_features : k}</td><td>${v.auc.toFixed(3)}</td></tr>`).join("")}</tbody></table>
      </div>
      <div class="card"><h3>Strongest risk factors</h3>
        ${imp.map(([k, v]) => `<div style="margin:.45rem 0"><div class="small">${esc(k)}</div>
          <div style="height:8px;border-radius:4px;background:var(--line)"><div style="height:8px;border-radius:4px;width:${(v / maxImp) * 100}%;background:var(--accent)"></div></div></div>`).join("")}
      </div>
    </section>
    <section class="card"><h3>Base paper audit (Kaggle dataset)</h3>
      <p class="small" style="margin:0">The base paper reports AUC 0.99 on a ${bl.raw_rows.toLocaleString()}-row Kaggle survey. Only <b>${bl.unique_rows}</b> rows are unique; with a random split ${(bl.paper_protocol_leak * 100).toFixed(0)}% of test rows were also in training (reproduced AUC ${bl.paper_protocol_auc.toFixed(2)}). After removing duplicates the best model reaches ${bl.honest_auc.toFixed(2)} (${esc(bl.honest_model)}) — and its outcome is “feeling anxious”, not depression. That is why this site uses the EPDS-labelled Bangladesh data instead.</p>
    </section></div>`;
}


/* ---------------- Mamata chat widget ---------------- */
function md(text) {
  // Minimal, safe markdown: escape first, then **bold**, *italic*, "- " lists, paragraphs.
  const inline = (t) => esc(t).replace(/\*\*(.+?)\*\*/g, "<b>$1</b>").replace(/(^|[^*])\*(?!\s)(.+?)\*/g, "$1<i>$2</i>")
    .replace(/(tel:)?\b(14416|112|181|1-800-891-4416)\b/g, (m, p, n) => `<a href="tel:${n.replace(/-/g, "")}">${n}</a>`);
  return text.split(/\n{2,}/).map((block) => {
    const lines = block.split("\n");
    let html = "", list = [];
    const flush = () => { if (list.length) { html += `<ul>${list.map((l) => `<li>${inline(l)}</li>`).join("")}</ul>`; list = []; } };
    lines.forEach((l) => { const m = l.match(/^\s*[-•*]\s+(.*)/); if (m) list.push(m[1]); else { flush(); if (l.trim()) html += `<p>${inline(l)}</p>`; } });
    flush();
    return html;
  }).join("");
}

const Chat = {
  log: [], open: false, busy: false, assessmentId: null, built: false,
  load() { try { this.log = JSON.parse(sessionStorage.getItem("pnd_chat") || "[]"); } catch { this.log = []; } },
  save() { try { sessionStorage.setItem("pnd_chat", JSON.stringify(this.log.slice(-30))); } catch {} },
  reset() { this.log = []; this.save(); if (this.built) this.render(); },
  build() {
    if (this.built) return;
    this.built = true;
    this.load();
    document.getElementById("chat-root").innerHTML = `
      <button class="chat-fab" id="chat-fab" aria-label="Ask Mamata, your postnatal guide">${flower()}<span class="lbl">Ask Mamata</span><span class="dot"></span></button>
      <section class="chat-panel" id="chat-panel" role="dialog" aria-label="Chat with Mamata" hidden>
        <div class="chat-head">${flower()}<div><b>Mamata</b><small>your postnatal &amp; bonding guide</small></div>
          <button class="x" id="chat-close" aria-label="Close chat">✕</button></div>
        <div class="chat-log" id="chat-log" aria-live="polite"></div>
        <div class="chat-sugg chips" id="chat-sugg"></div>
        <form class="chat-form" id="chat-form">
          <input id="chat-in" type="text" autocomplete="off" maxlength="1000" placeholder="Type your question…" aria-label="Your question">
          <button type="submit" aria-label="Send"><svg width="20" height="20" viewBox="0 0 24 24" fill="none"><path d="M4 12l16-8-6 16-2.5-6.5L4 12z" fill="#fff"/></svg></button>
        </form>
        <p class="chat-note">General information, not medical advice. In an emergency call 112.</p>
      </section>`;
    document.getElementById("chat-fab").addEventListener("click", () => this.show());
    document.getElementById("chat-close").addEventListener("click", () => this.hide());
    document.getElementById("chat-form").addEventListener("submit", (e) => {
      e.preventDefault();
      const i = document.getElementById("chat-in");
      if (i.value.trim()) { this.ask(i.value.trim()); i.value = ""; }
    });
    document.addEventListener("keydown", (e) => { if (e.key === "Escape" && this.open) this.hide(); });
    this.render();
  },
  show() {
    this.open = true;
    document.getElementById("chat-panel").hidden = false;
    document.getElementById("chat-fab").classList.add("hidden");
    if (!this.log.length) {
      const name = store.user?.name ? `, ${store.user.name.split(" ")[0]}` : "";
      this.log.push({ role: "assistant", content: `Hello${name}! I'm **Mamata**, your postnatal & bonding guide. ` +
        `I can explain ${store.token ? "your result" : "PND Care results"}, answer questions about postnatal depression and bonding with your baby, and share tips. What would you like to know?`,
        suggestions: ["What does my result mean?", "Tips to bond with my baby", "Baby blues or postnatal depression?"] });
      this.save();
    }
    this.render();
    setTimeout(() => document.getElementById("chat-in")?.focus(), 50);
  },
  hide() {
    this.open = false;
    document.getElementById("chat-panel").hidden = true;
    document.getElementById("chat-fab").classList.remove("hidden");
  },
  render(typing = false) {
    const log = document.getElementById("chat-log");
    if (!log) return;
    log.innerHTML = this.log.map((m) => {
      if (m.role === "user") return `<div class="msg user">${esc(m.content)}</div>`;
      const src = (m.sources || []).length ? `<div class="src">Sources: ${m.sources.map((s) =>
        s.url ? `<a href="${esc(s.url)}" target="_blank" rel="noopener">${esc(s.name)}</a>` : esc(s.name)).join(" · ")}</div>` : "";
      return `<div class="msg bot${m.crisis ? " crisis" : ""}">${md(m.content)}${src}</div>`;
    }).join("") + (typing ? `<div class="msg bot typing" aria-label="Mamata is typing"><i></i><i></i><i></i></div>` : "");
    const lastMsg = log.lastElementChild;
    // Show the start of a new answer (not its end), so long replies are read from the top.
    log.scrollTop = lastMsg && lastMsg.classList.contains("bot") && !typing && lastMsg.offsetHeight > log.clientHeight * 0.6
      ? lastMsg.offsetTop - 12 : log.scrollHeight;
    const last = [...this.log].reverse().find((m) => m.role === "assistant");
    document.getElementById("chat-sugg").innerHTML = (!typing && last?.suggestions || []).map((q) =>
      `<button type="button" data-q="${esc(q)}">${esc(q)}</button>`).join("");
    document.querySelectorAll("#chat-sugg [data-q]").forEach((b) => b.addEventListener("click", () => this.ask(b.dataset.q)));
  },
  async ask(text, { hidden = false } = {}) {
    this.build();
    if (!this.open) this.show();
    if (this.busy) return;
    this.busy = true;
    const history = this.log.slice(-8).map(({ role, content }) => ({ role, content }));
    if (!hidden) this.log.push({ role: "user", content: text });
    this.render(true);
    try {
      const r = await api("/chat", { method: "POST", body: { message: text, history, assessment_id: this.assessmentId } });
      this.log.push({ role: "assistant", content: r.answer, sources: r.sources, suggestions: r.suggestions, crisis: r.crisis });
    } catch (e) {
      this.log.push({ role: "assistant", content: "Sorry, I couldn't reach the server. Please check that PND Care is running and try again. If you need help now, call **Tele-MANAS 14416** or **112**." });
    }
    this.busy = false;
    this.save();
    this.render();
  },
};

/* ---------------- router ---------------- */
async function route() {
  const h = location.hash || "#/";
  renderNav();
  try {
    if (h === "#/" || h === "") pageHome();
    else if (h === "#/login") pageAuth("login");
    else if (h === "#/register") pageAuth("register");
    else if (h === "#/assess") await pageAssess();
    else if (h === "#/history") await pageHistory();
    else if (h === "#/model") await pageModel();
    else if (h.startsWith("#/result/")) await pageResult(h.split("/")[2]);
    else pageHome();
  } catch (e) {
    $app.innerHTML = `<p class="error">${esc(e.message)}</p>`;
  }
  $app.focus({ preventScroll: true });
}
window.addEventListener("hashchange", () => { if (!location.hash.startsWith("#/result/")) Chat.assessmentId = null; route(); });
document.getElementById("brand-mark").innerHTML = flower();
Chat.build();
route();
