# Conversational SHL Assessment Recommender

A stateless FastAPI service that takes a recruiter from a vague hiring intent to a
grounded shortlist of SHL assessments through dialogue.

Stack: Python · FastAPI · LangGraph · LangChain · Hugging Face embeddings
(`BAAI/bge-small-en-v1.5`) · Groq (`llama-3.3-70b-versatile`) · FAISS.

## Architecture (one turn)

```
POST /chat (full messages[])
  -> extract_node      (Groq, structured)  : slots · intent · adds/drops
  -> route             (pure Python)        : refuse | clarify | recommend
       refuse   -> in-scope refusal, empty recommendations
       clarify  -> one question, empty recommendations
       recommend-> retrieve (FAISS + re-rank) -> generate (Groq, grounded)
  -> validate_node     (pure Python)        : schema · URL guard · cap 10 · end flag
  -> ChatResponse
```

Stateless: the graph is compiled without a checkpointer and invoked fresh per
request. All continuity comes from `messages[]`.

## Setup

```bash
pip install -r requirements.txt
export GROQ_API_KEY=...            # required at request time

# Place the full catalog at data/catalog.json, then build artifacts:
python ingest.py --catalog data/catalog.json
```

`ingest.py` normalizes the catalog (cleans names, maps `keys` -> `test_type`,
buckets durations), builds the FAISS index, saves `artifacts/`, and prints the
category / duration / language distributions.

## Run

```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```

- `GET  /health` -> `{"status": "ok"}`
- `POST /chat`   -> `{ "reply": str, "recommendations": [...], "end_of_conversation": bool }`

```bash
curl -s localhost:8000/chat -H 'content-type: application/json' -d '{
  "messages": [{"role":"user","content":"Hiring a mid-level Java developer, ~4 years."}]
}'
```

## Evaluate

```bash
python -m eval.replay    # Recall@10 over scripted trace scenarios
python -m eval.probes    # behavior probes: refuse / no-turn-1-rec / edits / URL guard
```

## Deploy (Render / Hugging Face Spaces)

The `Dockerfile` runs `ingest.py` at build time so `artifacts/` are baked into the
image — `/health` answers immediately on cold start (within the 2-minute window),
no scraping at runtime. Set `GROQ_API_KEY` as a secret.

## Files

| File            | Responsibility |
|-----------------|----------------|
| `catalog.py`    | Normalization: name cleaning, `keys`->`test_type`, dedup/order, duration buckets, `is_report`. |
| `ingest.py`     | Build-time: normalize + embed + build FAISS + save artifacts. |
| `retrieval.py`  | Load artifacts; dense search + structured re-rank; URL guard set. |
| `models.py`     | Pydantic: catalog item, API contract, LLM structured outputs. |
| `prompts.py`    | Extractor + grounded-generator prompts. |
| `nodes.py`      | LangGraph nodes: extract, clarify, refuse, recommend, validate. |
| `graph.py`      | `StateGraph` assembly (no checkpointer). |
| `app.py`        | FastAPI: `/health`, `/chat`. |
| `eval/`         | Replay (Recall@10) + behavior probes. |

## Design notes for the approach document

- Two LLM calls per turn (extract, generate) instead of an agent loop — a
  latency-for-determinism trade that guarantees the 30s cap and on-schema output.
- Generator is grounded on retrieved candidates only and selects by `entity_id`;
  URLs are looked up server-side, never taken from model output (anti-hallucination
  + catalog-only URL guarantee).
- Exact `IndexFlatIP` (cosine) over ~380 items — approximate indexes buy nothing.
- Reports are kept recommendable (traces include them in final shortlists); the
  instrument-vs-report distinction is used for explanation and ranking nuance.
