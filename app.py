"""
AI Assistant Pro (4-in-1 Suite — Neo-Bento Free AI Edition)
1. Document Chat (Hybrid TF-IDF RAG + Wikipedia + One-Click Summarizer + Free AI Providers)
2. Live News Fact-Checker (Google News RSS + Trusted Badges + Match % + Hoax Override)
3. Student Essay & PDF Checker (Offline rules + Passive voice + Readability + AI review + PDF/MD Export)
4. Auto Quiz & Mock Test Arena (MCQ / T-F / Flashcards + Negative Marking + Persistent History + PDF/MD Export)
"""
import difflib
import io
import json
import os
import random
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
HISTORY_FILE = DATA_DIR / "quiz_history.json"

DEFAULT_MODELS = {
    "Offline + Wikipedia": "TF-IDF + Wiki",
    "Google Gemini (Free)": os.getenv("GEMINI_MODEL", "gemini-2.0-flash").strip(),
    "Groq (Free)": os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip(),
    "OpenAI": os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip(),
}

st.set_page_config(
    page_title="AI Assistant Pro",
    page_icon="🤖",
    layout="wide",
)

STOP_WORDS_HINGLISH = {
    "kya", "hai", "hain", "ka", "ki", "ke", "ko", "mein", "me", "se", "aur",
    "batao", "btao", "kitna", "kitne", "kaise", "kab", "kahan", "kisko", "kiska",
    "mera", "meri", "tumhara", "aap", "aapka", "ye", "wo", "par", "pe", "liye",
    "what", "is", "are", "the", "of", "in", "a", "an", "for", "to", "and", "or",
    "how", "where", "when", "who", "tell", "me", "about", "please", "pls",
    "that", "this", "with", "from", "have", "has", "been", "were", "their", "they",
}

TRUSTED_SOURCES = {
    "reuters", "pti", "ani news", "ani", "dd news", "pib", "the hindu",
    "the indian express", "ndtv", "bbc", "hindustan times", "times of india",
    "the statesman", "alt news", "boomlive", "factly",
}

EVENT_DEATH_TERMS = {
    "no more", "passed away", "passes away", "dead", "died",
    "death", "demise", "condolences", "rip", "obituary", "funeral",
}

GENERIC_MATCH_WORDS = {
    "more", "less", "new", "old", "big", "now", "today", "says", "said",
    "will", "has", "have", "been", "this", "that", "from", "with", "over",
}


# ---------- Theme CSS (Neo-Bento Dark Ink & Warm Paper) ----------
def inject_neo_bento_css(theme_mode: str = "Dark Ink"):
    if theme_mode == "Warm Paper":
        bg = "#F5F2EB"
        dot = "rgba(18, 18, 16, 0.08)"
        card_bg = "#FFFFFF"
        card_border = "rgba(18, 18, 16, 0.12)"
        text_main = "#181816"
        text_muted = "#63625C"
        accent = "#181816"
        accent_text = "#C6F432"
        pill_bg = "rgba(255, 255, 255, 0.85)"
        tab_active_bg = "#181816"
        tab_active_text = "#C6F432"
    else:
        bg = "#121210"
        dot = "rgba(198, 244, 50, 0.07)"
        card_bg = "#1B1B18"
        card_border = "rgba(255, 255, 255, 0.08)"
        text_main = "#F3F2EC"
        text_muted = "#9B9A90"
        accent = "#C6F432"
        accent_text = "#121210"
        pill_bg = "rgba(27, 27, 24, 0.90)"
        tab_active_bg = "#C6F432"
        tab_active_text = "#121210"

    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {bg};
            background-image: radial-gradient({dot} 1px, transparent 1px);
            background-size: 22px 22px;
            color: {text_main};
        }}
        .bento-hero {{
            background: {card_bg};
            border: 1px solid {card_border};
            border-radius: 20px;
            padding: 22px 26px;
            margin-bottom: 14px;
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 12px;
        }}
        .bento-brand {{
            font-size: 2.0rem;
            font-weight: 800;
            letter-spacing: -0.03em;
            color: {text_main};
            margin: 0;
            line-height: 1.1;
        }}
        .bento-brand span {{
            color: #FF6B4A;
        }}
        .bento-sub {{
            color: {text_muted};
            font-size: 0.92rem;
            margin-top: 6px;
        }}
        .bento-badge {{
            background: {accent};
            color: {accent_text};
            padding: 7px 14px;
            border-radius: 999px;
            font-size: 0.80rem;
            font-weight: 700;
            letter-spacing: 0.02em;
            white-space: nowrap;
        }}
        div[data-testid="stMetric"] {{
            background: {card_bg};
            border: 1px solid {card_border};
            padding: 16px 18px;
            border-radius: 16px;
            transition: transform 0.18s ease, border-color 0.18s ease;
        }}
        div[data-testid="stMetric"]:hover {{
            transform: translateY(-2px);
            border-color: #C6F432;
        }}
        div[data-testid="stMetricLabel"] {{
            color: {text_muted} !important;
            font-size: 0.82rem !important;
            font-weight: 600 !important;
        }}
        div[data-testid="stMetricValue"] {{
            color: {text_main} !important;
            font-weight: 800 !important;
        }}
        div[data-testid="stVerticalBlockBorderWrapper"] {{
            background: {card_bg};
            border: 1px solid {card_border} !important;
            border-radius: 18px !important;
            padding: 14px !important;
        }}
        .stButton > button {{
            border-radius: 10px;
            font-weight: 700;
            border: 1px solid {card_border};
            transition: all 0.18s ease;
        }}
        .stButton > button[kind="primary"] {{
            background: {accent} !important;
            color: {accent_text} !important;
            border: none !important;
        }}
        .stButton > button[kind="primary"]:hover {{
            opacity: 0.90;
            transform: translateY(-1px);
        }}
        .stTabs [data-baseweb="tab-list"] {{
            gap: 8px;
            background: {pill_bg};
            padding: 8px;
            border-radius: 999px;
            border: 1px solid {card_border};
            width: fit-content;
            max-width: 100%;
            margin-bottom: 12px;
        }}
        .stTabs [data-baseweb="tab"] {{
            height: 40px;
            padding: 0 20px;
            background: transparent;
            border-radius: 999px;
            color: {text_muted};
            font-weight: 700;
            font-size: 0.90rem;
            border: none;
            transition: all 0.2s ease;
        }}
        .stTabs [data-baseweb="tab"]:hover {{
            color: {text_main};
            background: rgba(255, 255, 255, 0.06);
        }}
        .stTabs [aria-selected="true"] {{
            background: {tab_active_bg} !important;
            color: {tab_active_text} !important;
            box-shadow: 0 6px 16px rgba(0, 0, 0, 0.22);
        }}
        .stTabs [data-baseweb="tab-highlight"],
        .stTabs [data-baseweb="tab-border"] {{
            display: none;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------- Persistence & PDF Export Helpers ----------
def load_quiz_history() -> list[dict]:
    if HISTORY_FILE.exists():
        try:
            data = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return data
        except Exception:
            pass
    return []


def save_quiz_history(history: list[dict]) -> None:
    try:
        HISTORY_FILE.write_text(json.dumps(history, indent=2), encoding="utf-8")
    except Exception:
        pass


def text_to_pdf_bytes(title: str, body_text: str) -> bytes | None:
    try:
        from fpdf import FPDF

        pdf = FPDF()
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 15)
        safe_title = title.encode("latin-1", "replace").decode("latin-1")
        pdf.multi_cell(0, 9, safe_title)
        pdf.ln(3)
        pdf.set_font("Helvetica", "", 11)
        clean_body = re.sub(r"[#*`]+", "", body_text)
        safe_body = clean_body.encode("latin-1", "replace").decode("latin-1")
        for line in safe_body.splitlines():
            pdf.multi_cell(0, 7, line)
        return bytes(pdf.output())
    except Exception:
        return None


# ---------- Multi-Provider LLM Helper (No Extra SDK Needed) ----------
def format_api_error(err: Exception, provider: str) -> str:
    msg = str(err)
    if "429" in msg or "quota" in msg.lower() or "credits" in msg.lower():
        return f"{provider} quota/credits limit hit (429). Billing check karein ya **Offline + Wikipedia** mode use karein."
    if "401" in msg or "403" in msg or "invalid" in msg.lower():
        return f"{provider} API key invalid hai. Sahi key daalein ya **Offline + Wikipedia** mode choose karein."
    return f"{provider} error: `{msg}`"


def call_llm(
    messages: list[dict],
    provider: str,
    api_key: str,
    model: str,
    max_tokens: int = 500,
) -> str:
    if not api_key or provider == "Offline + Wikipedia":
        raise ValueError("API key required for AI mode.")

    if provider == "Google Gemini (Free)":
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{urllib.parse.quote(model)}:generateContent?key={urllib.parse.quote(api_key)}"
        )
        parts_text = "\n\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages)
        payload = json.dumps({
            "contents": [{"parts": [{"text": parts_text}]}],
            "generationConfig": {"maxOutputTokens": max_tokens},
        }).encode("utf-8")
        req = urllib.request.Request(
            url, data=payload, headers={"Content-Type": "application/json"}, method="POST"
        )
        with urllib.request.urlopen(req, timeout=25) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["candidates"][0]["content"]["parts"][0]["text"].strip()

    # OpenAI & Groq (OpenAI-compatible Chat Completions endpoint)
    if provider == "Groq (Free)":
        url = "https://api.groq.com/openai/v1/chat/completions"
    else:
        url = "https://api.openai.com/v1/chat/completions"

    payload = json.dumps({
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
    }).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "AI-Assistant-Pro/3.0",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=25) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return (data["choices"][0]["message"]["content"] or "").strip()
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"HTTP {e.code}: {detail[:200]}") from e


# ---------- Document Loading & Chunking ----------
def get_data_signature() -> tuple:
    sig = []
    for path in sorted(DATA_DIR.rglob("*")):
        if path.is_file() and path.suffix.lower() in {".txt", ".md", ".pdf"}:
            stat = path.stat()
            sig.append((str(path.relative_to(DATA_DIR)), stat.st_size, stat.st_mtime_ns))
    return tuple(sig)


def load_documents() -> list[tuple[str, str]]:
    docs = []
    for path in sorted(DATA_DIR.rglob("*")):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        rel_name = str(path.relative_to(DATA_DIR))
        try:
            if suffix in {".txt", ".md"}:
                text = path.read_text(encoding="utf-8", errors="ignore").strip()
                if text:
                    docs.append((rel_name, text))
            elif suffix == ".pdf":
                from pypdf import PdfReader

                reader = PdfReader(str(path))
                pages_text = [(page.extract_text() or "").strip() for page in reader.pages]
                text = "\n\n".join(t for t in pages_text if t)
                if text:
                    docs.append((rel_name, text))
        except Exception as e:
            st.warning(f"{rel_name} load nahi hua: {e}")
    return docs


def split_long_text(text: str, max_chars: int = 700, overlap: int = 100) -> list[str]:
    text = text.strip()
    if len(text) <= max_chars:
        return [text]
    chunks = []
    step = max(1, max_chars - overlap)
    start = 0
    while start < len(text):
        part = text[start : start + max_chars].strip()
        if part:
            chunks.append(part)
        start += step
    return chunks


def chunk_text(text: str, max_chars: int = 700, overlap: int = 100) -> list[str]:
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks, current = [], ""

    for para in paragraphs:
        if len(para) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(split_long_text(para, max_chars=max_chars, overlap=overlap))
            continue

        candidate = f"{current}\n\n{para}" if current else para
        if len(candidate) <= max_chars:
            current = candidate
        else:
            chunks.append(current)
            current = para

    if current:
        chunks.append(current)
    return chunks


@st.cache_resource(show_spinner="Documents index ho rahe hain...")
def build_index(signature: tuple):
    _ = signature
    chunks, sources = [], []
    for name, text in load_documents():
        for c in chunk_text(text):
            chunks.append(c)
            sources.append(name)

    if not chunks:
        return None

    word_vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, lowercase=True)
    char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, lowercase=True)
    word_mat = word_vec.fit_transform(chunks)
    char_mat = char_vec.fit_transform(chunks)
    return word_vec, word_mat, char_vec, char_mat, chunks, sources


def retrieve(query: str, index, k: int = 4, min_score: float = 0.08):
    if not index or not query.strip():
        return []
    word_vec, word_mat, char_vec, char_mat, chunks, sources = index
    q_word = word_vec.transform([query])
    q_char = char_vec.transform([query])
    word_scores = cosine_similarity(q_word, word_mat).ravel()
    char_scores = cosine_similarity(q_char, char_mat).ravel()
    scores = 0.65 * word_scores + 0.35 * char_scores
    top = scores.argsort()[::-1][:k]
    return [(chunks[i], sources[i], float(scores[i])) for i in top if scores[i] >= min_score]


# ---------- Answer, Summarizer & Flashcards ----------
def extract_keywords(text: str) -> set[str]:
    return {
        w
        for w in re.findall(r"[a-zA-Z0-9₹]+", text.lower())
        if len(w) > 1 and w not in STOP_WORDS_HINGLISH
    }


def summarize_text_offline(text: str, max_points: int = 6) -> list[str]:
    sentences = [
        s.strip()
        for s in re.split(r"(?<=[.!?])\s+|\n+", text)
        if len(s.split()) >= 6
    ]
    if not sentences:
        return []
    kw = extract_keywords(text)
    freq: dict[str, int] = {}
    for w in re.findall(r"[A-Za-z0-9₹]+", text.lower()):
        if w in kw:
            freq[w] = freq.get(w, 0) + 1
    scored = []
    for idx, s in enumerate(sentences):
        score = sum(freq.get(w, 0) for w in extract_keywords(s)) / max(1, len(s.split()) ** 0.5)
        scored.append((score, idx, s))
    top = sorted(scored, key=lambda x: x[0], reverse=True)[:max_points]
    top.sort(key=lambda x: x[1])
    return [item[2] for item in top]


def generate_flashcards_offline(text: str, count: int = 5) -> list[dict]:
    sentences = [
        s.strip()
        for s in re.split(r"(?<=[.!?])\s+", text)
        if 7 <= len(s.split()) <= 28
    ]
    random.shuffle(sentences)
    cards = []
    for s in sentences:
        if len(cards) >= count:
            break
        candidates = [
            w for w in re.findall(r"\b[A-Za-z]{4,}\b", s)
            if w.lower() not in STOP_WORDS_HINGLISH
        ]
        if not candidates:
            continue
        term = max(candidates, key=len)
        cards.append({
            "front": f"What does the text say about **{term}**?",
            "back": s,
        })
    return cards


def offline_answer(query: str, passages: list, max_lines: int = 2) -> str:
    if not passages:
        return "Maaf kijiye, is sawal ka jawab documents mein nahi mila."

    q_words = extract_keywords(query)
    scored_lines = []

    for txt, src, chunk_score in passages:
        for raw_line in txt.splitlines():
            clean = raw_line.strip()
            if not clean or clean.startswith("#"):
                continue

            l_words = extract_keywords(clean)
            exact_hits = len(q_words & l_words)

            fuzzy_bonus = 0.0
            for qw in q_words:
                if qw in l_words:
                    continue
                for lw in l_words:
                    if difflib.SequenceMatcher(None, qw, lw).ratio() >= 0.80:
                        fuzzy_bonus += 0.6
                        break

            total_line_score = exact_hits + fuzzy_bonus + (0.25 * chunk_score)
            if exact_hits > 0 or fuzzy_bonus > 0:
                scored_lines.append((total_line_score, clean, src))

    if not scored_lines:
        top_txt = passages[0][0]
        fallback = [
            l.strip()
            for l in top_txt.splitlines()
            if l.strip() and not l.strip().startswith("#")
        ]
        return "\n".join(fallback[:max_lines]) if fallback else top_txt

    scored_lines.sort(key=lambda x: x[0], reverse=True)
    seen, hits = set(), []
    for _, line, _ in scored_lines:
        if line not in seen:
            seen.add(line)
            hits.append(line)
        if len(hits) >= max_lines:
            break
    return "\n".join(hits)


@st.cache_data(ttl=600, show_spinner=False)
def fetch_wikipedia_summary(query: str) -> str:
    ignore = {
        "who", "is", "are", "was", "what", "tell", "me", "about",
        "kaun", "kon", "kya", "hai", "hain", "ke", "baare", "mein", "batao",
    }
    words = [w for w in re.findall(r"[A-Za-z0-9]+", query) if w.lower() not in ignore]
    topic = " ".join(words).strip()
    if not topic:
        return ""
    try:
        search_url = (
            "https://en.wikipedia.org/w/api.php?action=opensearch&search="
            f"{urllib.parse.quote(topic)}&limit=1&namespace=0&format=json"
        )
        req = urllib.request.Request(search_url, headers={"User-Agent": "AI-Assistant-Pro/3.0"})
        with urllib.request.urlopen(req, timeout=6) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if not data or len(data) < 2 or not data[1]:
            return ""
        page_title = data[1][0]
        sum_url = (
            "https://en.wikipedia.org/api/rest_v1/page/summary/"
            f"{urllib.parse.quote(page_title.replace(' ', '_'))}"
        )
        req2 = urllib.request.Request(sum_url, headers={"User-Agent": "AI-Assistant-Pro/3.0"})
        with urllib.request.urlopen(req2, timeout=6) as resp2:
            info = json.loads(resp2.read().decode("utf-8"))
        return (info.get("extract") or "").strip()
    except Exception:
        return ""


def sanitize_history(history: list[dict], limit: int = 6) -> list[dict]:
    cleaned = []
    for m in history[-limit:]:
        role = m.get("role")
        content = (m.get("content") or "").strip()
        if role not in {"user", "assistant"} or not content:
            continue
        cleaned.append({"role": role, "content": content})
    return cleaned


def generate_with_ai(
    question: str,
    passages: list,
    history: list[dict],
    provider: str,
    api_key: str,
    model: str,
    lang: str,
) -> str:
    system_prompt = (
        f"Tum ek smart, concise assistant ho. Sirf diye gaye CONTEXT ke basis par jawab do. "
        f"Response language preference: {lang}. "
        "Jitna sawal poocha jaye, sirf utna hi exact 1-3 line mein seedha jawab do — extra filler mat likho. "
        "Agar context mein answer na ho to saaf bolo ki ye information documents mein available nahi hai."
    )
    context = "\n\n---\n\n".join(f"\n{txt[:1500]}" for txt, _, _ in passages)
    messages = [{"role": "system", "content": system_prompt}]
    messages.extend(sanitize_history(history, limit=6))
    messages.append({"role": "user", "content": f"CONTEXT:\n{context}\n\nQUESTION: {question}"})
    return call_llm(messages, provider=provider, api_key=api_key, model=model, max_tokens=400)


# ---------- Fake News Fact-Checker ----------
@st.cache_data(ttl=600, show_spinner=False)
def fetch_live_news(query: str, max_results: int = 6) -> list[dict]:
    q_words = [
        w for w in re.findall(r"[A-Za-z0-9₹]+", query)
        if w.lower() not in STOP_WORDS_HINGLISH and len(w) > 2
    ][:8]
    clean_q = " ".join(q_words)
    if not clean_q:
        return []
    encoded = urllib.parse.quote(clean_q)
    url = f"https://news.google.com/rss/search?q={encoded}&hl=en-IN&gl=IN&ceid=IN:en"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=8) as resp:
            xml_data = resp.read()
        root = ET.fromstring(xml_data)
        articles = []
        for item in root.findall(".//item")[:max_results]:
            title = item.findtext("title", "").strip()
            link = item.findtext("link", "").strip()
            pub_date = item.findtext("pubDate", "").strip()
            if not pub_date or "1970" in pub_date:
                pub_date = "Date unavailable"
            else:
                pub_date = " ".join(pub_date.split()[:4])
            source_el = item.find("source")
            source = source_el.text.strip() if source_el is not None and source_el.text else "Unknown"
            is_trusted = any(ts in source.lower() for ts in TRUSTED_SOURCES)
            articles.append({
                "title": title, "source": source, "date": pub_date, "link": link, "trusted": is_trusted
            })
        return articles
    except Exception:
        return []


def score_claim_against_live_news(claim: str, articles: list[dict]) -> dict:
    claim_lower = claim.lower()
    is_death_claim = any(t in claim_lower for t in EVENT_DEATH_TERMS)
    if not articles:
        return {
            "match_pct": 0,
            "trusted_hits": 0,
            "is_death_claim": is_death_claim,
            "status": (
                "Likely Fake / Unverified Hoax (no live coverage confirms this death claim)"
                if is_death_claim else "Unverified (no live coverage found)"
            ),
        }
    claim_kw = {w for w in extract_keywords(claim) if w not in GENERIC_MATCH_WORDS}
    if not claim_kw:
        return {"match_pct": 0, "trusted_hits": 0, "is_death_claim": is_death_claim, "status": "Unverified"}

    best_overlap = 0.0
    trusted_hits = 0
    for art in articles:
        title_lower = art["title"].lower()
        if is_death_claim and not any(t in title_lower for t in EVENT_DEATH_TERMS):
            continue
        title_kw = {w for w in extract_keywords(art["title"]) if w not in GENERIC_MATCH_WORDS}
        overlap = len(claim_kw & title_kw) / max(1, len(claim_kw))
        best_overlap = max(best_overlap, overlap)
        if art["trusted"] and overlap >= 0.50:
            trusted_hits += 1

    match_pct = int(round(best_overlap * 100))
    if is_death_claim and trusted_hits == 0:
        status = "Likely Fake / Unverified Hoax (no trusted source confirms this death claim)"
    elif trusted_hits >= 2 and match_pct >= 50:
        status = "Likely Corroborated (covered by trusted sources)"
    elif match_pct >= 40:
        status = "Partially Covered (read linked sources carefully)"
    else:
        status = "Weak Match / Unverified (claim may be misleading or a rumor)"
    return {"match_pct": match_pct, "trusted_hits": trusted_hits, "is_death_claim": is_death_claim, "status": status}


def analyze_news_offline(news_text: str, index, live_check: dict | None = None) -> dict:
    text_lower = news_text.lower()
    score = 0
    flags = []
    clickbait_terms = [
        "shocking", "breaking!!!", "miracle", "100% true", "secret",
        "government banned", "forward this", "share with everyone",
        "share to 10", "urgent alert", "must watch", "you won't believe",
        "guaranteed", "free money", "click here", "viral video",
    ]
    matched_cb = [t for t in clickbait_terms if t in text_lower]
    if matched_cb:
        score += min(40, len(matched_cb) * 15)
        flags.append(f"Clickbait / forward phrases found: {', '.join(matched_cb)}")
    if news_text.count("!") >= 3:
        score += 15
        flags.append("Too many exclamation marks (`!!!`) — typical of sensational forwards.")
    words = [w for w in re.findall(r"[A-Za-z]+", news_text) if len(w) > 2]
    caps_words = [w for w in words if w.isupper()]
    if words and (len(caps_words) / len(words)) > 0.25:
        score += 15
        flags.append("Heavy use of ALL CAPS words.")
    source_cues = ["according to", "source:", "http://", "https://", "reuters", "pti", "ani", "pib", "ministry", "official"]
    if not any(c in text_lower for c in source_cues):
        score += 15
        flags.append("No clear official source, link, or attribution mentioned.")
    related_passages = retrieve(news_text, index, k=2, min_score=0.12) if index else []
    if related_passages:
        flags.append("Found matching info in your `data/` documents — verify against the snippet below.")
    if live_check:
        if live_check.get("is_death_claim") and live_check.get("trusted_hits", 0) == 0:
            score = max(score, 85)
            flags.insert(0, "Death/demise claim has ZERO confirmation from trusted live news sources (likely fake/hoax).")
        elif live_check.get("trusted_hits", 0) == 0 and live_check.get("match_pct", 0) < 25:
            score = max(score, 50)
            flags.append("No trusted live news source currently corroborates this claim.")
    score = min(100, score)
    verdict = (
        "High Risk (Likely Fake / Hoax)" if score >= 60
        else "Medium Risk (Needs Verification)" if score >= 30
        else "Low Risk (Few red flags, still verify source)"
    )
    return {"score": score, "verdict": verdict, "flags": flags, "sources": related_passages}


def analyze_news_with_ai(
    news_text: str, live_articles: list[dict], provider: str, api_key: str, model: str, lang: str
) -> str:
    headlines_block = (
        "\n".join(f"- {a['title']} ({a['source']}, {a['date']})" for a in live_articles)
        if live_articles else "No live headlines retrieved."
    )
    prompt = (
        f"Respond in {lang}. Analyze the following news/message for signs of misinformation. "
        "Compare it against the retrieved live Google News headlines below (if any). "
        "Give: 1) Risk Level (Low / Medium / High), 2) Comparison with live headlines, "
        "3) Key Red Flags (if any), and 4) 2-3 specific things the user should verify.\n\n"
        f"NEWS TEXT:\n{news_text}\n\nLIVE NEWS HEADLINES:\n{headlines_block}"
    )
    return call_llm([{"role": "user", "content": prompt}], provider=provider, api_key=api_key, model=model, max_tokens=450)


# ---------- Student PDF / Essay / Writing Checker ----------
def extract_text_from_upload(uploaded_file) -> str:
    name = uploaded_file.name.lower()
    if name.endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(uploaded_file.getvalue()))
        pages = [(p.extract_text() or "").strip() for p in reader.pages]
        return "\n\n".join(p for p in pages if p)
    return uploaded_file.getvalue().decode("utf-8", errors="ignore").strip()


def estimate_syllables(word: str) -> int:
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 0
    if len(w) <= 3:
        return 1
    w = re.sub(r"(?:[^laeiouy]es|ed|[^laeiouy]e)$", "", w)
    w = re.sub(r"^y", "", w)
    groups = re.findall(r"[aeiouy]{1,2}", w)
    return max(1, len(groups))


def analyze_writing_offline(text: str) -> dict:
    issues = []
    score = 100
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    sentences = [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]
    words = re.findall(r"[A-Za-z0-9']+", text)
    word_count = len(words)
    sent_count = max(1, len(sentences))
    avg_sent_len = round(word_count / sent_count, 1)
    unique_words = len(set(w.lower() for w in words))
    vocab_diversity = round((unique_words / max(1, word_count)) * 100, 1)
    read_time_min = max(1, round(word_count / 200))

    total_syllables = sum(estimate_syllables(w) for w in words)
    flesch = 206.835 - 1.015 * (word_count / sent_count) - 84.6 * (total_syllables / max(1, word_count))
    flesch = round(max(0.0, min(100.0, flesch)), 1)
    readability_label = "Easy" if flesch >= 70 else "Standard" if flesch >= 50 else "Complex"

    double_words = re.findall(r"\b([A-Za-z]+)\s+\1\b", text, flags=re.IGNORECASE)
    if double_words:
        uniq = sorted(set(w.lower() for w in double_words))
        score -= min(15, len(uniq) * 5)
        issues.append(f"**Repeated words found:** {', '.join(uniq)}")
    if re.search(r"  +", text):
        score -= 5
        issues.append("**Formatting:** Multiple consecutive spaces found.")
    if re.search(r"[.,!?][A-Za-z]", text):
        score -= 10
        issues.append("**Punctuation spacing:** Missing space after `.` `,` `!` or `?` (e.g., `word.Next`).")
    if re.search(r"\s+[.,!?]", text):
        score -= 5
        issues.append("**Punctuation spacing:** Extra space before punctuation mark (e.g., `word .`).")

    bad_caps = sum(1 for s in sentences if s.lstrip() and s.lstrip()[0].isalpha() and s.lstrip()[0].islower())
    if bad_caps:
        score -= min(15, bad_caps * 3)
        issues.append(f"**Capitalization:** {bad_caps} sentence(s) do not start with a capital letter.")
    long_sents = [s for s in sentences if len(s.split()) > 30]
    if long_sents:
        score -= min(15, len(long_sents) * 5)
        issues.append(f"**Syntax / Run-on sentences:** {len(long_sents)} sentence(s) have more than 30 words.")
    passive_hits = re.findall(r"\b(?:is|are|was|were|been|being)\s+[a-z]+ed\b", text, flags=re.IGNORECASE)
    if len(passive_hits) >= 3:
        score -= 5
        issues.append(f"**Style / Passive Voice:** {len(passive_hits)} possible passive-voice phrases detected.")
    if word_count >= 120 and len(paragraphs) <= 1:
        score -= 10
        issues.append("**Structure / Formatting:** Entire text is in a single block. Split into paragraphs.")

    common_mistakes = {
        r"\bi\b": "Lowercase `i` used instead of `I`.",
        r"\bdont\b": "`dont` → `don't` (missing apostrophe).",
        r"\bcant\b": "`cant` → `can't` (missing apostrophe).",
        r"\bwont\b": "`wont` → `won't` (missing apostrophe).",
        r"\bdidnt\b": "`didnt` → `didn't` (missing apostrophe).",
        r"\bteh\b": "`teh` → `the` (typo).",
        r"\brecieve\b": "`recieve` → `receive` (spelling).",
        r"\bseperate\b": "`seperate` → `separate` (spelling).",
        r"\boccured\b": "`occured` → `occurred` (spelling).",
        r"\bgoverment\b": "`goverment` → `government` (spelling).",
        r"\bvery unique\b": "`very unique` → `unique` (redundant modifier).",
    }
    for pattern, msg in common_mistakes.items():
        if re.search(pattern, text, flags=(0 if pattern == r"\bi\b" else re.IGNORECASE)):
            score -= 4
            issues.append(f"**Grammar/Spelling:** {msg}")

    score = max(0, min(100, score))
    grade = (
        "Excellent" if score >= 85
        else "Good (minor fixes needed)" if score >= 70
        else "Average (needs editing)" if score >= 50
        else "Needs Major Revision"
    )
    return {
        "score": score,
        "grade": grade,
        "stats": {
            "words": word_count, "sentences": len(sentences), "paragraphs": len(paragraphs),
            "avg_sentence_len": avg_sent_len, "vocab_diversity": vocab_diversity,
            "read_time_min": read_time_min, "flesch": flesch, "readability": readability_label,
        },
        "issues": issues,
    }


def analyze_writing_with_ai(
    text: str, task_type: str, provider: str, api_key: str, model: str, lang: str
) -> str:
    prompt = (
        f"You are an expert English teacher and examiner. Write your feedback in **{lang}**. "
        f"Review this student's **{task_type}**.\n"
        "Provide a clear, structured evaluation covering:\n"
        "1. **Overall Score** (out of 10) with brief justification\n"
        "2. **Grammar & Spelling Mistakes** (quote exact wrong phrase → corrected phrase)\n"
        "3. **Syntax & Sentence Structure** (clarity, run-ons, tense consistency)\n"
        "4. **Formatting & Organization** (paragraphs, flow, intro/body/conclusion)\n"
        "5. **Vocabulary & Tone Suggestions**\n"
        "6. **Improved Version** of the weakest paragraph (or full text if short)\n\n"
        f"STUDENT TEXT:\n{text[:6000]}"
    )
    return call_llm([{"role": "user", "content": prompt}], provider=provider, api_key=api_key, model=model, max_tokens=900)


# ---------- Auto Quiz Generator ----------
def generate_quiz_offline(text: str, num_questions: int = 5, quiz_type: str = "MCQ") -> list[dict]:
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if 6 <= len(s.split()) <= 30]
    all_keywords = list({w for w in re.findall(r"\b[A-Za-z]{4,}\b", text) if w.lower() not in STOP_WORDS_HINGLISH})
    if not sentences or len(all_keywords) < 4:
        return []
    random.shuffle(sentences)
    questions = []
    if quiz_type == "True / False":
        for s in sentences:
            if len(questions) >= num_questions:
                break
            candidates = [w for w in re.findall(r"\b[A-Za-z]{4,}\b", s) if w.lower() not in STOP_WORDS_HINGLISH]
            if not candidates:
                continue
            if random.choice([True, False]):
                questions.append({
                    "question": f"True or False: {s}", "options": ["True", "False"],
                    "answer": "True", "explanation": "This statement matches the source text directly.",
                })
            else:
                orig_word = random.choice(candidates)
                alts = [w for w in all_keywords if w.lower() != orig_word.lower()]
                if not alts:
                    continue
                mutated = re.sub(rf"\b{re.escape(orig_word)}\b", random.choice(alts), s, count=1)
                questions.append({
                    "question": f"True or False: {mutated}", "options": ["True", "False"],
                    "answer": "False", "explanation": f"Correct statement: {s}",
                })
        return questions

    for s in sentences:
        if len(questions) >= num_questions:
            break
        candidates = [w for w in re.findall(r"\b[A-Za-z]{4,}\b", s) if w.lower() not in STOP_WORDS_HINGLISH]
        if not candidates:
            continue
        answer = random.choice(candidates)
        blanked = re.sub(rf"\b{re.escape(answer)}\b", "______", s, count=1)
        distractors = [w for w in all_keywords if w.lower() != answer.lower()]
        random.shuffle(distractors)
        options = [answer] + distractors[:3]
        if len(options) < 4:
            continue
        random.shuffle(options)
        questions.append({
            "question": f"Fill in the blank: {blanked}", "options": options,
            "answer": answer, "explanation": f"Original sentence: {s}",
        })
    return questions


def generate_quiz_with_ai(
    text: str, num_questions: int, quiz_type: str, provider: str, api_key: str, model: str
) -> list[dict]:
    format_hint = '"options": ["True", "False"]' if quiz_type == "True / False" else '"options": [4 distinct strings]'
    prompt = (
        f"Create {num_questions} {quiz_type} questions strictly based on the text below. "
        "Return ONLY a valid JSON array (no markdown fences, no extra text) where each object has keys:\n"
        f'"question": string, {format_hint}, "answer": exact matching string from options, "explanation": short string.\n\n'
        f"TEXT:\n{text[:5000]}"
    )
    raw = call_llm([{"role": "user", "content": prompt}], provider=provider, api_key=api_key, model=model, max_tokens=1000)
    raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.MULTILINE).strip()
    data = json.loads(raw)
    return data if isinstance(data, list) else []


def format_quiz_export(quiz_data: list[dict]) -> str:
    lines = [f"# AI Assistant Quiz Export ({datetime.now().strftime('%Y-%m-%d %H:%M')})\n"]
    for i, q in enumerate(quiz_data, 1):
        lines.append(f"## Q{i}. {q['question']}")
        for opt in q["options"]:
            lines.append(f"- [ ] {opt}")
        lines.append(f"\n**Answer:** {q['answer']}")
        if q.get("explanation"):
            lines.append(f"*{q['explanation']}*")
        lines.append("")
    return "\n".join(lines)


def format_chat_export(messages: list[dict]) -> str:
    lines = [f"# AI Assistant Chat Export ({datetime.now().strftime('%Y-%m-%d %H:%M')})\n"]
    for m in messages:
        who = "User" if m["role"] == "user" else "Assistant"
        lines.append(f"## {who}\n{m['content']}\n")
    return "\n".join(lines)


# ---------- Sidebar ----------
with st.sidebar:
    st.header("⚙️ Studio Controls")
    theme_mode = st.radio("Theme", ["Dark Ink", "Warm Paper"], horizontal=True)
    provider = st.selectbox(
        "AI Provider",
        ["Offline + Wikipedia", "Google Gemini (Free)", "Groq (Free)", "OpenAI"],
        help="Free AI ke liye Google AI Studio (Gemini) ya Groq ki free key use karein.",
    )
    api_key = ""
    model_name = DEFAULT_MODELS[provider]
    if provider != "Offline + Wikipedia":
        env_var = {
            "Google Gemini (Free)": "GEMINI_API_KEY",
            "Groq (Free)": "GROQ_API_KEY",
            "OpenAI": "OPENAI_API_KEY",
        }[provider]
        api_key = st.text_input(
            f"{provider} API Key",
            value=os.getenv(env_var, "").strip(),
            type="password",
        ).strip()
        model_name = st.text_input("Model Name", value=DEFAULT_MODELS[provider]).strip() or DEFAULT_MODELS[provider]
    use_ai = (provider != "Offline + Wikipedia") and bool(api_key)
    lang_pref = st.selectbox("Response Language (AI Mode)", ["Hinglish", "English", "Hindi"])

    st.divider()
    st.subheader("🔍 Retrieval Controls")
    top_k = st.slider("Top-K chunks", min_value=1, max_value=8, value=4)
    min_score = st.slider("Min relevance score", min_value=0.0, max_value=0.5, value=0.08, step=0.02)
    max_offline_lines = st.slider("Offline max lines", min_value=1, max_value=5, value=2)

    st.divider()
    st.subheader("📤 Upload Documents")
    uploaded_files = st.file_uploader("Add .txt, .md, or .pdf", type=["txt", "md", "pdf"], accept_multiple_files=True)
    if uploaded_files:
        for uf in uploaded_files:
            (DATA_DIR / Path(uf.name).name).write_bytes(uf.getvalue())
        st.cache_resource.clear()
        st.success("Files saved & indexed!")

    col1, col2 = st.columns(2)
    with col1:
        if st.button("🔄 Re-index", use_container_width=True):
            st.cache_resource.clear()
            st.rerun()
    with col2:
        if st.button("🗑️ Clear", use_container_width=True):
            st.session_state.messages = []
            st.session_state.quiz_data = []
            st.session_state.flashcards = []
            st.session_state.quiz_version = st.session_state.get("quiz_version", 0) + 1
            st.rerun()

inject_neo_bento_css(theme_mode)

signature = get_data_signature()
index = build_index(signature)
doc_files = [item[0] for item in signature]
chunk_count = len(index[4]) if index else 0

if "quiz_history" not in st.session_state:
    st.session_state.quiz_history = load_quiz_history()

with st.sidebar:
    st.divider()
    st.write(f"📁 Files: **{len(doc_files)}** | 📄 Chunks: **{chunk_count}**")
    st.write(f"🧠 Engine: **{model_name if use_ai else 'Offline + Wikipedia'}**")
    if doc_files:
        with st.expander("Manage loaded files"):
            for f in doc_files:
                fc1, fc2 = st.columns([4, 1])
                fc1.caption(f"`{f}`")
                if fc2.button("🗑️", key=f"del_{f}", help=f"Delete {f}"):
                    target = DATA_DIR / f
                    if target.exists():
                        target.unlink()
                        st.cache_resource.clear()
                        st.rerun()
    if st.session_state.get("messages"):
        st.download_button(
            "⬇️ Export chat (.md)",
            data=format_chat_export(st.session_state.messages),
            file_name="ai_assistant_chat.md",
            mime="text/markdown",
            use_container_width=True,
        )


# ---------- Main UI Header ----------
mode_badge = f"{provider.split(' ')[0].upper()} • {model_name}" if use_ai else "OFFLINE + WIKI"
st.markdown(
    f"""
    <div class="bento-hero">
        <div>
            <div class="bento-brand">AI Assistant <span>Pro // 04</span></div>
            <div class="bento-sub">Hybrid RAG • Summarizer • Fact-Checker • Essay Studio • Mock Test & Flashcards</div>
        </div>
        <div class="bento-badge">● {mode_badge}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

avg_acc = (
    f"{int(round(sum(r['Accuracy %'] for r in st.session_state.quiz_history) / len(st.session_state.quiz_history)))}%"
    if st.session_state.quiz_history else "—"
)
s1, s2, s3, s4 = st.columns(4)
s1.metric("Active Engine", model_name if use_ai else "Offline TF-IDF")
s2.metric("Loaded Docs", f"{len(doc_files)} files")
s3.metric("Indexed Chunks", str(chunk_count))
s4.metric("Tests / Avg Acc", f"{len(st.session_state.quiz_history)} ({avg_acc})")

tab_chat, tab_news, tab_checker, tab_quiz = st.tabs(
    ["💬 Document Chat", "📰 Fact-Checker", "📝 Essay Checker", "🎯 Quiz Arena"]
)

with tab_chat:
    if "messages" not in st.session_state:
        st.session_state.messages = []

    quick_prompts = [
        "Working hours kya hain?",
        "E-commerce website ka price?",
        "Refund policy batao",
        "Support email aur phone?",
    ]
    q_cols = st.columns(len(quick_prompts) + 1)
    selected_prompt = None
    for col, q_text in zip(q_cols[:-1], quick_prompts):
        if col.button(q_text, use_container_width=True):
            selected_prompt = q_text
    if q_cols[-1].button("📋 Summarize Docs", type="primary", use_container_width=True):
        docs = load_documents()
        if not docs:
            st.warning("Pehle sidebar se koi PDF/TXT upload karo.")
        else:
            combined = "\n\n".join(t for _, t in docs)
            if use_ai:
                with st.spinner("Summarizing documents..."):
                    try:
                        summary = call_llm(
                            [{"role": "user", "content": f"Summarize this in 6 concise bullet points in {lang_pref}:\n\n{combined[:6000]}"}],
                            provider=provider, api_key=api_key, model=model_name, max_tokens=450,
                        )
                        st.info(summary)
                    except Exception as e:
                        st.error(format_api_error(e, provider))
            else:
                pts = summarize_text_offline(combined, max_points=6)
                with st.container(border=True):
                    st.markdown("### 📋 Offline Document Summary")
                    for pt in pts:
                        st.write(f"- {pt}")

    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("sources"):
                with st.expander("Sources"):
                    for src, score in m["sources"]:
                        st.write(f"- `{src}` (score: {score:.2f})")

    user_input = st.chat_input("Apna sawal likhiye...")
    prompt = selected_prompt or user_input

    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        sources_meta = []
        with st.chat_message("assistant"):
            if index is None:
                if use_ai:
                    try:
                        with st.spinner("Soch raha hoon..."):
                            reply = call_llm(
                                [{"role": "user", "content": f"Answer concisely in 2-3 lines in {lang_pref}: {prompt}"}],
                                provider=provider, api_key=api_key, model=model_name, max_tokens=300,
                            )
                    except Exception as e:
                        reply = format_api_error(e, provider)
                else:
                    with st.spinner("Searching Wikipedia..."):
                        wiki_reply = fetch_wikipedia_summary(prompt)
                    reply = (
                        f"{wiki_reply}\n\n*(Source: Wikipedia)*" if wiki_reply
                        else "Abhi koi document load nahi hai. Sidebar se file upload karo ya apna sawal poochho."
                    )
            else:
                passages = retrieve(prompt, index, k=top_k, min_score=min_score)
                sources_meta = [(src, score) for _, src, score in passages]
                try:
                    if use_ai and passages:
                        with st.spinner("Soch raha hoon..."):
                            reply = generate_with_ai(
                                prompt, passages, st.session_state.messages[:-1],
                                provider, api_key, model_name, lang_pref,
                            )
                    elif use_ai and not passages:
                        with st.spinner("Soch raha hoon..."):
                            reply = call_llm(
                                [{"role": "user", "content": f"Answer concisely in 2-3 lines in {lang_pref}: {prompt}"}],
                                provider=provider, api_key=api_key, model=model_name, max_tokens=300,
                            )
                    else:
                        if passages:
                            reply = offline_answer(prompt, passages, max_lines=max_offline_lines)
                        else:
                            with st.spinner("Searching Wikipedia..."):
                                wiki_reply = fetch_wikipedia_summary(prompt)
                            reply = (
                                f"{wiki_reply}\n\n*(Source: Wikipedia)*" if wiki_reply
                                else "Sorry, I couldn't find this in your documents or on Wikipedia."
                            )
                except Exception as e:
                    reply = format_api_error(e, provider)
            st.markdown(reply)
            if sources_meta:
                with st.expander("Sources"):
                    for src, score in sources_meta:
                        st.write(f"- `{src}` (score: {score:.2f})")
        st.session_state.messages.append({"role": "assistant", "content": reply, "sources": sources_meta})

with tab_news:
    st.subheader("📰 Fake News Risk Checker")
    st.caption("Koi bhi WhatsApp forward, headline, ya news paste karo aur red flags + live sources check karo.")
    with st.container(border=True):
        news_input = st.text_area(
            "Paste news text here", height=150,
            placeholder="Example: BREAKING!!! Government giving free ₹5,000 to everyone! Forward to 10 groups...",
        )
        analyze_clicked = st.button("🔍 Analyze News", type="primary")
    if analyze_clicked:
        if not news_input.strip():
            st.warning("Please paste some news text first.")
        else:
            with st.spinner("Checking live news sources..."):
                live_articles = fetch_live_news(news_input, max_results=6)
                live_check = score_claim_against_live_news(news_input, live_articles)
            result = analyze_news_offline(news_input, index, live_check=live_check)
            col_a, col_b = st.columns(2)
            col_a.metric("Risk Score", f"{result['score']} / 100")
            col_b.metric("Verdict", result["verdict"].split(" (")[0])
            st.progress(result["score"] / 100)
            if result["score"] >= 60:
                st.error(f"**Status:** {result['verdict']}")
            elif result["score"] >= 30:
                st.warning(f"**Status:** {result['verdict']}")
            else:
                st.success(f"**Status:** {result['verdict']}")
            if result["flags"]:
                st.markdown("**Detected Signals:**")
                for flag in result["flags"]:
                    st.write(f"- {flag}")
            st.markdown("### 🌐 Live News Cross-Check")
            c1, c2 = st.columns(2)
            c1.metric("Live Headline Match", f"{live_check['match_pct']}%")
            c2.metric("Trusted Source Hits", str(live_check["trusted_hits"]))
            st.info(f"**Cross-Check Verdict:** {live_check['status']}")
            if live_articles:
                for art in live_articles:
                    badge = "✅ Trusted" if art["trusted"] else "ℹ️ Other"
                    with st.container(border=True):
                        st.markdown(f"**[{art['title']}]({art['link']})**")
                        st.caption(f"{badge} • {art['source']} • {art['date']}")
            else:
                st.warning("No matching live news articles found.")
            if use_ai:
                with st.spinner("Running AI analysis..."):
                    try:
                        st.markdown("### AI Analysis")
                        st.markdown(analyze_news_with_ai(news_input, live_articles, provider, api_key, model_name, lang_pref))
                    except Exception as e:
                        st.error(format_api_error(e, provider))

with tab_checker:
    st.subheader("📝 Student Essay & PDF Checker")
    st.caption("Upload a PDF/TXT file or paste an essay/passage to check formatting, grammar, readability, and style.")
    with st.container(border=True):
        task_type = st.selectbox("Document Type", ["Essay", "Passage / Paragraph", "Formal Letter / Email", "Report / Assignment", "Other"])
        uploaded_doc = st.file_uploader("Upload student file (.pdf, .txt, .md)", type=["pdf", "txt", "md"], key="student_checker_upload")
        pasted_text = st.text_area("Or paste text directly here", height=160, placeholder="Paste the student's essay or passage here...")
        check_clicked = st.button("Check Writing", type="primary")
    if check_clicked:
        final_text = ""
        if uploaded_doc is not None:
            try:
                final_text = extract_text_from_upload(uploaded_doc)
            except Exception as e:
                st.error(f"Could not read uploaded file: {e}")
        elif pasted_text.strip():
            final_text = pasted_text.strip()
        if not final_text:
            st.warning("Please upload a file or paste some text first.")
        else:
            report = analyze_writing_offline(final_text)
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Score", f"{report['score']} / 100")
            m2.metric("Words", str(report["stats"]["words"]))
            m3.metric("Vocab Diversity", f"{report['stats']['vocab_diversity']}%")
            m4.metric("Readability", f"{report['stats']['readability']} ({report['stats']['flesch']})")
            m5.metric("Read Time", f"~{report['stats']['read_time_min']} min")
            st.progress(report["score"] / 100)
            st.markdown(
                f"**Rating:** {report['grade']} • **Sentences:** {report['stats']['sentences']} • "
                f"**Paragraphs:** {report['stats']['paragraphs']} • **Avg Sentence Length:** {report['stats']['avg_sentence_len']} words"
            )
            st.markdown("### Detected Mistakes & Suggestions")
            report_md = [
                f"# Writing Review Report ({datetime.now().strftime('%Y-%m-%d %H:%M')})",
                f"- **Document Type:** {task_type}",
                f"- **Score:** {report['score']} / 100 ({report['grade']})",
                f"- **Readability:** {report['stats']['readability']} (Flesch: {report['stats']['flesch']})",
                "\n## Detected Issues",
            ]
            if report["issues"]:
                for item in report["issues"]:
                    st.write(f"- {item}")
                    report_md.append(f"- {item}")
            else:
                st.success("No major formatting or basic grammar issues detected!")
                report_md.append("- No major formatting or basic grammar issues detected.")
            if use_ai:
                with st.spinner("Running deep AI teacher review..."):
                    try:
                        ai_fb = analyze_writing_with_ai(final_text, task_type, provider, api_key, model_name, lang_pref)
                        st.markdown("### AI Detailed Review & Corrections")
                        st.markdown(ai_fb)
                        report_md.append(f"\n## AI Detailed Review\n{ai_fb}")
                    except Exception as e:
                        st.error(format_api_error(e, provider))
            full_report = "\n".join(report_md)
            dl1, dl2 = st.columns(2)
            dl1.download_button("⬇️ Download Report (.md)", data=full_report, file_name="writing_review_report.md", mime="text/markdown", use_container_width=True)
            pdf_bytes = text_to_pdf_bytes("Writing Review Report", full_report)
            if pdf_bytes:
                dl2.download_button("⬇️ Download Report (.pdf)", data=pdf_bytes, file_name="writing_review_report.pdf", mime="application/pdf", use_container_width=True)

with tab_quiz:
    st.subheader("🎯 Auto Quiz, Mock Test & Flashcards Arena")
    st.caption("Kisi bhi uploaded PDF/notes ya pasted text se MCQs, True/False, ya Revision Flashcards banao.")
    if "quiz_data" not in st.session_state:
        st.session_state.quiz_data = []
    if "flashcards" not in st.session_state:
        st.session_state.flashcards = []
    if "quiz_version" not in st.session_state:
        st.session_state.quiz_version = 0
    if "quiz_start_time" not in st.session_state:
        st.session_state.quiz_start_time = None

    with st.container(border=True):
        c_src, c_type, c_neg = st.columns([2.2, 1, 1])
        with c_src:
            quiz_source = st.radio("Quiz source", ["Upload File", "Paste Text", "Loaded Docs"], horizontal=True)
        with c_type:
            quiz_type = st.selectbox("Mode", ["MCQ", "True / False", "Flashcards"])
        with c_neg:
            neg_label = st.selectbox("Negative Marking", ["None", "-0.25", "-0.33"])
            neg_penalty = {"None": 0.0, "-0.25": 0.25, "-0.33": 1 / 3}[neg_label]

        quiz_text = ""
        if quiz_source == "Upload File":
            q_file = st.file_uploader("Upload study notes (.pdf, .txt, .md)", type=["pdf", "txt", "md"], key="quiz_upload")
            if q_file is not None:
                quiz_text = extract_text_from_upload(q_file)
        elif quiz_source == "Paste Text":
            quiz_text = st.text_area("Paste study material here", height=140, key="quiz_paste")
        else:
            docs = load_documents()
            if docs:
                quiz_text = "\n\n".join(t for _, t in docs)
                st.caption(f"Loaded {len(docs)} document(s) from `data/` folder.")
            else:
                st.warning("No documents in `data/` folder yet.")

        num_q = st.slider("Number of items", min_value=2, max_value=10, value=5)
        gen_clicked = st.button("⚡ Generate", type="primary")

    if gen_clicked:
        if not quiz_text.strip():
            st.warning("Please provide study material first.")
        elif quiz_type == "Flashcards":
            st.session_state.quiz_data = []
            st.session_state.flashcards = generate_flashcards_offline(quiz_text, num_q)
            if not st.session_state.flashcards:
                st.warning("Enough sentences nahi mile flashcards ke liye.")
        else:
            st.session_state.flashcards = []
            with st.spinner("Generating questions..."):
                try:
                    if use_ai:
                        st.session_state.quiz_data = generate_quiz_with_ai(
                            quiz_text, num_q, quiz_type, provider, api_key, model_name
                        )
                    else:
                        st.session_state.quiz_data = generate_quiz_offline(quiz_text, num_q, quiz_type)
                    st.session_state.quiz_version += 1
                    st.session_state.quiz_start_time = time.time()
                except Exception as e:
                    st.error(format_api_error(e, provider))
                    st.session_state.quiz_data = []

    if st.session_state.flashcards:
        st.divider()
        st.markdown("### 🗂️ Revision Flashcards")
        for idx, card in enumerate(st.session_state.flashcards, 1):
            with st.expander(f"Card {idx}: {card['front']}"):
                st.success(card["back"])

    if st.session_state.quiz_data:
        st.divider()
        qv = st.session_state.quiz_version
        quiz_md = format_quiz_export(st.session_state.quiz_data)
        qd1, qd2 = st.columns(2)
        qd1.download_button("⬇️ Download Quiz (.md)", data=quiz_md, file_name="ai_assistant_quiz.md", mime="text/markdown", use_container_width=True)
        quiz_pdf = text_to_pdf_bytes("AI Assistant Quiz Paper", quiz_md)
        if quiz_pdf:
            qd2.download_button("⬇️ Download Quiz (.pdf)", data=quiz_pdf, file_name="ai_assistant_quiz.pdf", mime="application/pdf", use_container_width=True)

        with st.form(f"quiz_form_{qv}"):
            user_answers = {}
            for i, q in enumerate(st.session_state.quiz_data):
                st.markdown(f"**Q{i + 1}. {q['question']}**")
                user_answers[i] = st.radio(
                    f"Select answer for Q{i + 1}", q["options"], index=None,
                    key=f"quiz_q_{qv}_{i}", label_visibility="collapsed",
                )
            submitted = st.form_submit_button("✅ Submit Test", type="primary")

        if submitted:
            elapsed = int(time.time() - st.session_state.quiz_start_time) if st.session_state.quiz_start_time else 0
            mins, secs = divmod(elapsed, 60)
            correct = wrong = skipped = 0
            total = len(st.session_state.quiz_data)
            for i, q in enumerate(st.session_state.quiz_data):
                if user_answers[i] is None:
                    skipped += 1
                    st.warning(f"Q{i + 1}: Not answered. Correct answer: **{q['answer']}**")
                elif user_answers[i] == q["answer"]:
                    correct += 1
                    st.success(f"Q{i + 1}: Correct! ({q['answer']})")
                else:
                    wrong += 1
                    st.error(f"Q{i + 1}: Wrong. Correct answer: **{q['answer']}**")
                if q.get("explanation"):
                    st.caption(q["explanation"])
            marks = round(correct - (wrong * neg_penalty), 2)
            pct = int(round(correct / total * 100))
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Marks", f"{marks} / {total}")
            c2.metric("Accuracy", f"{pct}%")
            c3.metric("Breakdown", f"✔{correct}  ✘{wrong}  —{skipped}")
            c4.metric("Time Taken", f"{mins:02d}:{secs:02d}")
            st.session_state.quiz_history.append({
                "Time": datetime.now().strftime("%H:%M:%S"),
                "Type": quiz_type.split(" ")[0],
                "Marks": f"{marks}/{total}",
                "Accuracy %": pct,
                "Duration": f"{mins:02d}:{secs:02d}",
            })
            save_quiz_history(st.session_state.quiz_history)

    if st.session_state.quiz_history:
        st.markdown("### 📊 Session Score History")
        st.dataframe(st.session_state.quiz_history, use_container_width=True, hide_index=True)
        if len(st.session_state.quiz_history) >= 2:
            st.line_chart([row["Accuracy %"] for row in st.session_state.quiz_history] )