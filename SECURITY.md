# Security Policy

## Supported Scope

LawLingo is an academic and research prototype for Indian Supreme Court precedent retrieval and legal document analysis.

## Credential & Privacy Safeguards

- **Never commit API keys or `.env` files.** Local `.env` and `.env.local` files are excluded via `.gitignore`. Use `.env.example` (placeholders only) as a template.
- **No external telemetry:** When `GEMINI_API_KEY` is omitted or quota-exhausted (`HTTP 429`), LawLingo runs deterministically offline using local NLP models and indexes.
- **Uploaded PDFs:** Documents uploaded to `/api/analyze/pdf` are processed in-memory/temporarily via PyMuPDF for entity, rhetorical-role, and summary extraction. Avoid uploading sensitive or privileged client documents to shared instances.

## Reporting a Vulnerability

If you discover a security issue, exposed credential, or dependency vulnerability:

1. **Do not** open a public GitHub issue containing exploit details or credentials.
2. Open a private security advisory on GitHub or contact the repository maintainer directly with reproduction steps and impact details.

## Legal-Information Disclaimer

LawLingo provides legal-information retrieval and NLP analysis for research and educational purposes only. Outputs do not constitute legal advice.
