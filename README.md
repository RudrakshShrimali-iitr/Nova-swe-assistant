# Nova — Multi-Agent SWE Assistant

[![CI](https://github.com/RudrakshShrimali-iitr/Nova-swe-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/RudrakshShrimali-iitr/Nova-swe-assistant/actions/workflows/ci.yml)

Built in 7 vertical slices using **100% free / open-source** tools:

| Phase | Goal | Status |
|---|---|---|
| 1 | Single agent with 2 tools (`read_file`, `run_command`) in a raw loop, no framework | In Progress |
| 2 | Rebuild in LangGraph with Planner & Coder nodes | Planned |
| 3 | Tree-sitter chunking, local embeddings, Qdrant hybrid search | Planned |
| 4 | Isolated Docker sandbox + test-fix loop with retry caps | Planned |
| 5 | Wrap tools as an MCP server | Planned |
| 6 | FastAPI + PostgreSQL + GitHub PR automation | Planned |
| 7 | LiteLLM + self-hosted Langfuse + Next.js dashboard | Planned |

## Phase 1 Quickstart

1. Create a virtual environment and install dependencies:
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install -e ".[dev]"
   ```
2. Copy `.env.example` to `.env` and add a **free** API key (Google AI Studio Gemini free tier, Groq free tier, or local Ollama).
3. Run the Phase 1 agent on the included buggy `sample_repo`:
   ```powershell
   python -m nova.phase1_agent --repo sample_repo --task "Run the tests, inspect the code, and explain why the tests are failing."
   ```

## Evaluation Results

### Agent Task Benchmark (`python -m nova.eval --tasks --limit 3`)

**Pass rate:** 3/3 (100%)

| Case | Category | Lang | Passed | Retries | Time (s) | Cost ($) |
|---|---|---|---|---|---|---|
| `01_wrong_operator` | bug_fix | python | PASS | 1 | 43.0 | 0.0000 |
| `02_off_by_one` | bug_fix | python | PASS | 1 | 26.4 | 0.0000 |
| `03_none_handling` | bug_fix | python | PASS | 1 | 36.0 | 0.0000 |

Ablation (`--no-reviewer --limit 3`): **3/3 (100%)** (`49.7s`, `27.2s`, `32.5s`).

### Retrieval Evaluation (`python -m nova.eval --retrieval`)

- **Sparse (BM25):** `16/16` (`1.00` Recall@5)
- **Hybrid (RRF):** `16/16` (`1.00` Recall@5)
