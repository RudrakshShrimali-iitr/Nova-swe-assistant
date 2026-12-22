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

### Agent Task Benchmark (`python -m nova.eval --tasks`)

**Pass rate:** 18/18 (100%) — 13 Python, 2 JavaScript, 2 TypeScript, 1 Dart  
**Avg. wall time:** 53.3s/task (23.7s–79.3s) | **1st-try pass:** 12/18 (6 used 1 retry) | **Cost:** `$0.00` (free-tier Gemini)  
*Results artifact:* `tests/eval/results/run_20261222T152429Z.json`

| Case | Category | Lang | Passed | Retries | Time (s) | Cost ($) |
|---|---|---|---|---|---|---|
| `01_wrong_operator` | bug_fix | python | PASS | 1 | 69.5 | 0.0000 |
| `02_off_by_one` | bug_fix | python | PASS | 1 | 56.5 | 0.0000 |
| `03_none_handling` | bug_fix | python | PASS | 1 | 54.2 | 0.0000 |
| `04_discount_pct` | bug_fix | python | PASS | 1 | 59.8 | 0.0000 |
| `05_div_zero` | bug_fix | python | PASS | 1 | 79.3 | 0.0000 |
| `06_palindrome_case` | bug_fix | python | PASS | 1 | 60.9 | 0.0000 |
| `07_feature_multiply` | feature | python | PASS | 0 | 23.7 | 0.0000 |
| `08_feature_slugify` | feature | python | PASS | 0 | 38.6 | 0.0000 |
| `09_multifile_total` | multi_file | python | PASS | 0 | 68.4 | 0.0000 |
| `10_js_add_bug` | bug_fix | javascript | PASS | 0 | 49.4 | 0.0000 |
| `11_ts_is_even` | feature | typescript | PASS | 0 | 41.6 | 0.0000 |
| `12_dart_clamp` | bug_fix | dart | PASS | 0 | 46.1 | 0.0000 |
| `13_nested_dict_default` | bug_fix | python | PASS | 0 | 32.4 | 0.0000 |
| `14_regex_email_bug` | bug_fix | python | PASS | 0 | 45.1 | 0.0000 |
| `15_lru_memo_feature` | feature | python | PASS | 0 | 68.5 | 0.0000 |
| `16_multifile_discount_cart` | multi_file | python | PASS | 0 | 45.9 | 0.0000 |
| `17_ts_debounce_bug` | bug_fix | typescript | PASS | 0 | 42.2 | 0.0000 |
| `18_js_unique_feature` | feature | javascript | PASS | 0 | 77.3 | 0.0000 |

Ablation (`--no-reviewer --limit 3`): **3/3 (100%)** (`49.7s`, `27.2s`, `32.5s`).

### Retrieval Evaluation (`python -m nova.eval --retrieval`)

50 queries across `src/nova/` measured with local `BAAI/bge-small-en-v1.5` (dense) + `Qdrant/bm25` (sparse) + Qdrant Reciprocal Rank Fusion (hybrid):

| Mode | Hits | Total | Recall@5 |
|---|---|---|---|
| dense | 43 | 50 | 0.86 |
| sparse | 49 | 50 | 0.98 |
| hybrid | 47 | 50 | 0.94 |

*Note: Hybrid (RRF) beats dense-only by +8 points (`0.94` vs `0.86`). Pure BM25 edges out unweighted RRF on this set (`0.98` vs `0.94`) because exact function/symbol identifiers dominate code queries—a known trade-off that motivates weighted RRF fusion.*
