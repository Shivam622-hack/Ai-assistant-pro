---
title: Demo Assistant
emoji: 🤖
colorFrom: blue
colorTo: indigo
sdk: streamlit
sdk_version: "1.37.0"
app_file: app.py
pinned: false
---

# Demo Assistant (RAG Chatbot)

Ek chat assistant jo tumhare documents (.txt, .md, .pdf) se jawab deta hai.

- **Offline mode:** bina API key ke bhi chalta hai, relevant text dikhata hai.
- **Claude mode:** `ANTHROPIC_API_KEY` set karne par Claude natural answer deta hai.

## Structure

```
demo-bot/
├── app.py              # Main app
├── requirements.txt
├── Dockerfile          # Render / Docker deploy ke liye
├── data/               # Yahan apni files daalo
│   └── sample_company.md
└── README.md
```

## 1. Local chalana (laptop pe)

```bash
cd demo-bot
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt

# (Optional) Claude mode ke liye
export ANTHROPIC_API_KEY="sk-ant-..."     # Windows: set ANTHROPIC_API_KEY=sk-ant-...

streamlit run app.py
```

Browser mein `http://localhost:8501` khulega.

## 2. Apna data daalna

`data/` folder mein apni files copy karo (.txt, .md, .pdf). App restart karo, wo khud index bana lega.
Sample file ko hata kar apni company / topic ki info likh do. Jitna saaf aur structured likha ho, utne accurate jawab milenge.

## 3. Free mein live karna: Hugging Face Spaces (sabse aasan)

1. https://huggingface.co pe free account banao.
2. **New Space** > SDK: **Streamlit** > Public chuno.
3. `demo-bot` ki saari files upload karo (ya git se push karo).
4. **Settings > Variables and secrets** mein `ANTHROPIC_API_KEY` add karo (Secret ki tarah, plain text mein nahi).
5. Build hone ke baad ek public link mil jaata hai, jo kisi ko bhi bhej sakte ho.

## 4. Render pe deploy karna (Docker)

1. Code ko GitHub pe push karo.
2. https://render.com > **New > Web Service** > repo chuno.
3. Runtime: **Docker**. Free plan chuno.
4. **Environment** mein `ANTHROPIC_API_KEY` add karo.
5. Deploy karo. Render ek `.onrender.com` link deta hai.

Note: Free tier thodi der idle rehne par so jaata hai, pehli request mein 30-60 second lag sakta hai. Demo se pehle ek baar khol lena.

## Config (environment variables)

| Variable | Default | Kaam |
|---|---|---|
| `ANTHROPIC_API_KEY` | (empty) | Set ho to Claude mode on |
| `CLAUDE_MODEL` | `claude-haiku-5-5` | Model badalna ho to yahan |

## Cost ka idea

Claude Haiku bahut sasta hai, ek demo ke liye kuch rupees se lekar kuch dollars tak lagte hain. Pehle apni API console mein spending limit set kar lena.

## Aage kya improve kar sakte ho

- Sahi embeddings (sentence-transformers) use karke semantic search
- Chat history save karna
- Login / password protection (Streamlit ke `st.secrets` se simple password)
- Fine-tuning (LoRA) agar model ko apne style mein bolna sikhana ho
