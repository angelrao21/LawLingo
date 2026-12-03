# Contributing to LawLingo

Thank you for your interest in contributing to **LawLingo**!

## Core Architectural Principles

1. **Preserve Pipeline Independence:** The seven LLM-free NLP retrievers (`src/retrieval/`) and the 3-stage LLM pipeline (`src/llm/`) must remain strictly independent so comparative evaluations stay scientifically valid.
2. **Ground Every Output:** All retrieved precedents and citations must be verified against `data/processed/source_lookup.parquet` (`CorpusValidator`). Never fabricate case citations or evaluation metrics.
3. **Offline-First Compatibility:** Ensure backend tests and `./start.sh` continue working with `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` when no Gemini API key is configured.

## Development Workflow

```bash
# 1. Create and activate your virtual environment
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 -m spacy download en_core_web_sm

# 2. Run the full offline test suite
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 -m unittest discover tests

# 3. Build the React frontend after UI edits
cd frontend
npm install --legacy-peer-deps
npm run build
cd ..
```

## Pull Request Guidelines

- Keep pull requests focused on a single feature, bug fix, or research experiment.
- Do not commit `.env`, `.env.local`, `.venv/`, `frontend/node_modules/`, or generated `data/indexes/` files.
- Update relevant documentation in `docs/` if you add API endpoints, models, or evaluation runs.
