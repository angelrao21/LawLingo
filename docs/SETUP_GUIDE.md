# LawLingo: Reproducible Setup & Launch Guide

## 1. Prerequisites
- **Python:** `3.10+` (verified on Python `3.14` / macOS)
- **Node.js:** `18+` (for rebuilding the React frontend)
- **Optional:** Google Gemini API key (`GEMINI_API_KEY`) for live LLM search (offline fallback works without internet).

## 2. Step-by-Step Installation
```bash
# 1. Clone and enter repository
cd LawLingo

# 2. Create & activate Python virtual environment
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 -m spacy download en_core_web_sm

# 3. Configure environment variables (optional for live Gemini)
cp .env.example .env
# Set GEMINI_API_KEY=... inside .env (never commit .env)

# 4. Build React frontend (pre-built in frontend/dist/)
cd frontend
npm install --legacy-peer-deps
npm run build
cd ..
```

## 3. Data & Index Preparation (If Cloned Without Large Gitignored Indexes)
```bash
# Rebuild BM25 & SBERT indexes from processed chunks
python3 scripts/build_bm25_index.py
python3 scripts/build_semantic_index.py
```

## 4. Single-Command Startup
```bash
chmod +x start.sh
./start.sh
```
Open **`http://127.0.0.1:8000`** (Swagger API docs: **`http://127.0.0.1:8000/docs`**).

## 5. Run Verification Suite
```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 -m unittest discover tests
```
