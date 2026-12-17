# Support Ticket Triage AI

Full-stack support ticket CRUD application with AI auto-triage (local Ollama or hosted Gemini API), strict schema validation, self-correcting retries, safe fallback, full `ai_runs` trace logging, IP rate limiting, Docker support, CI/CD, and a 30-case evaluation suite (Python 3 + SQLite + vanilla HTML/CSS/JS, zero external dependencies).

## LLM Providers

- **Local Ollama (default when `GEMINI_API_KEY` is unset):**
  ```bash
  ollama pull llama3.2
  python3 server.py
  ```
- **Hosted Gemini API (recommended for cloud deployment):**
  ```bash
  export LLM_PROVIDER=gemini
  export GEMINI_API_KEY=your_api_key
  python3 server.py
  ```

### Environment Variables
| Variable | Default | Purpose |
|---|---|---|
| `HOST` | `127.0.0.1` | Bind address (`0.0.0.0` in Docker/cloud) |
| `PORT` | `8000` | HTTP server port |
| `TICKETS_DB_PATH` | `data/tickets.db` | SQLite file path (mount `/data/tickets.db` in cloud) |
| `LLM_PROVIDER` | auto (`gemini` if key set, else `ollama`) | `ollama` or `gemini` |
| `OLLAMA_MODEL` / `OLLAMA_URL` | `llama3.2` / `http://127.0.0.1:11434` | Local Ollama settings |
| `GEMINI_MODEL` / `GEMINI_API_KEY` | `gemini-3.5-flash-lite` / unset | Hosted Gemini settings |
| `RATE_LIMIT_MAX` / `RATE_LIMIT_WINDOW_S` | `30` / `60` | Max triage requests per IP per window (`0` disables) |

## Run Locally

- Ticket Dashboard: `http://127.0.0.1:8000/`
- AI Run Logs UI: `http://127.0.0.1:8000/logs`

## Run the 30-Case Eval & Prompt Comparison

```bash
python3 evals/run_eval.py --compare v2 v3 --save
```

With CI/CD threshold enforcement:

```bash
python3 evals/run_eval.py --prompt v3 --min-schema-valid 95 --min-exact-match 70
```

## Deploy with Docker / Render / Railway

Build and run with Docker:

```bash
docker build -t ticket-triage-ai .
docker run -p 8000:8000 -e GEMINI_API_KEY=your_key -v ticket_data:/data ticket-triage-ai
```

For **Render** or **Railway**:
1. Push this repo to GitHub and create a Web Service (Docker or `python3 server.py`).
2. Mount a persistent disk at `/data` and set `HOST=0.0.0.0`, `TICKETS_DB_PATH=/data/tickets.db`, and `GEMINI_API_KEY`.
3. In GitHub repo **Settings → Secrets and variables → Actions**, optionally set:
   - `GEMINI_API_KEY` to enable the PR eval gate in `.github/workflows/ci.yml`
   - `DEPLOY_HOOK_URL` to trigger automatic deployment on `main` pushes

## Run Automated Tests

```bash
python3 -m unittest discover -s tests -v
```
