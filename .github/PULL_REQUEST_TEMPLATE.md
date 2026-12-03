## Summary
Briefly describe the changes introduced in this pull request.

## Category
- [ ] NLP / Retrieval Pipeline (`src/retrieval/`, `src/models/`, `src/intelligence/`)
- [ ] Independent LLM Pipeline (`src/llm/`)
- [ ] FastAPI Backend (`app/`)
- [ ] React / Three.js Frontend (`frontend/`)
- [ ] Documentation / Tests (`docs/`, `tests/`)

## Verification Checklist
- [ ] Ran the offline Python regression suite: `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 -m unittest discover tests`
- [ ] Built the React frontend without errors: `cd frontend && npm run build`
- [ ] Confirmed no API keys, `.env` files, or local machine paths were added
- [ ] Preserved strict independence between the NLP and LLM retrieval pipelines
