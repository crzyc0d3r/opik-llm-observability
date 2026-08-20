# opik-llm-observability

A step-by-step, script-based walkthrough of **LLM observability and evaluation**
with [Opik](https://github.com/comet-ml/opik), the open-source LLM evaluation
platform. Adapted from the reference tutorial in
[ai-engineering-hub/eval-and-observability](https://github.com/patchy631/ai-engineering-hub/tree/main/eval-and-observability).

## Why observability (and why evaluation)?

LLM applications fail quietly: a prompt regression, a retriever returning the
wrong chunks, a model update that doubles your cost. You cannot fix what you
cannot see. This project builds up the full observability stack in five small
scripts:

1. **Traces and spans** — every function call and LLM request recorded with
   inputs, outputs, and durations, including nested steps.
2. **Token and cost accounting** — per-call token usage and estimated cost for
   OpenAI models, plus fully local tracing with Ollama.
3. **Pipeline-level auto-instrumentation** — a LlamaIndex RAG pipeline traced
   end-to-end (chunking, embeddings, retrieval, prompt synthesis, generation)
   with a single callback handler.
4. **Closing the loop** — a versioned dataset of Q/A pairs plus an
   **LLM-as-a-judge experiment** scoring the RAG app on Hallucination,
   AnswerRelevance, ContextPrecision, and ContextRecall, so quality changes
   become measurable instead of anecdotal.

Opik is open source: you can **self-host** the backend (Docker) or use the
hosted Comet cloud. Everything here works with either.

## Code map

| File | Responsibility |
| --- | --- |
| `src/01_track_function.py` | Minimal tracing: `@track` on plain Python functions, nested spans, inputs/outputs/durations. |
| `src/02_track_openai.py` | `track_openai(...)` around an OpenAI client; multimodal (text + image URL) call to `gpt-4o-mini` with token and cost tracking. |
| `src/03_track_ollama.py` | Same integration pointed at a local Ollama server (`llama3.2:1b`) — private, fully local tracing. |
| `src/04_rag_llamaindex.py` | LlamaIndex RAG pipeline over `data/` auto-traced via `LlamaIndexCallbackHandler`. |
| `src/05_evaluate.py` | Opik dataset from `eval/test.csv` + LLM-as-a-judge evaluation with four RAG metrics (judge: `gpt-4o-mini`). |
| `data/*.txt` | Three short knowledge-base documents for a fictitious product (the "Heliodex Hub") used by the RAG pipeline. |
| `eval/test.csv` | Five question/answer/context rows grounded in the `data/` documents. |
| `.env.example` | Placeholder environment variables (`OPIK_API_KEY`, `OPENAI_API_KEY`). |
| `requirements.txt` | Python dependencies. |

## Architecture

```mermaid
flowchart TD
    subgraph app["Your application code"]
        F["Plain Python functions<br/>@track"]
        O["OpenAI client<br/>track_openai"]
        L["Ollama (OpenAI-compatible)<br/>track_openai"]
        R["LlamaIndex RAG pipeline<br/>LlamaIndexCallbackHandler"]
    end

    subgraph rag["RAG path"]
        D["data/ (.txt docs)"] --> IX["VectorStoreIndex"]
        IX --> QE["Query engine"]
    end

    QE --> R

    F --> SDK["Opik SDK"]
    O --> SDK
    L --> SDK
    R --> SDK

    SDK --> BE["Opik backend<br/>(self-hosted or Comet cloud)"]

    BE --> P["Projects<br/>traces, spans, tokens, cost"]
    BE --> DS["Datasets<br/>versioned Q/A items"]
    BE --> EX["Experiments<br/>LLM-as-a-judge scores"]

    CSV["eval/test.csv"] --> DS
    QE --> APP["my_llm_application (@track)"]
    APP --> EV["evaluate(...)<br/>Hallucination, AnswerRelevance,<br/>ContextPrecision, ContextRecall<br/>judge: gpt-4o-mini"]
    DS --> EV
    EV --> EX
```

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    |    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env   # then fill in your keys
opik configure         # pick Comet cloud (needs OPIK_API_KEY) or self-hosted
```

**Prerequisites**

- An [Opik](https://github.com/comet-ml/opik) backend: either a free Comet
  account (hosted) **or** a self-hosted instance
  (`./opik.sh` / Docker Compose from the Opik repo — no API key needed).
- An OpenAI API key for scripts `02`, `04`, and `05` (set `OPENAI_API_KEY` in `.env`).
- For script `03`: [Ollama](https://ollama.com) installed and running, plus
  `ollama pull llama3.2:1b`.

## Running the scripts (learning path)

| Step | Command | Needs |
| --- | --- | --- |
| 1. Trace any function | `python src/01_track_function.py` | Opik only |
| 2. Trace OpenAI (multimodal, tokens, cost) | `python src/02_track_openai.py` | Opik + `OPENAI_API_KEY` |
| 3. Trace a local Ollama model | `python src/03_track_ollama.py` | Opik + Ollama (`llama3.2:1b`) |
| 4. Auto-trace a RAG pipeline | `python src/04_rag_llamaindex.py` | Opik + `OPENAI_API_KEY` |
| 5. Dataset + LLM-judge evaluation | `python src/05_evaluate.py` | Opik + `OPENAI_API_KEY` |

After each run, open the Opik dashboard: steps 1–4 appear under **Projects**
(project `opik-llm-observability`), and step 5 additionally creates the
`heliodex-rag-eval` **Dataset** and an **Experiment** with per-item judge
scores linked back to the underlying traces.

## Upstream projects

- Opik (open-source LLM evaluation & observability): <https://github.com/comet-ml/opik>
- Reference tutorial this project is based on: <https://github.com/patchy631/ai-engineering-hub/tree/main/eval-and-observability>

## Notes on secrets

No real keys live in this repository. Copy `.env.example` to `.env` (which is
gitignored) and supply your own values.
