import asyncio
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

import database
from classifier import classify_prompt
from models import call_ollama


@asynccontextmanager
async def lifespan(app: FastAPI):
    database.init_db()
    yield


app = FastAPI(
    title="Speculative Inference Router",
    description="Routes prompts to fast or thorough inference configs based on complexity.",
    lifespan=lifespan,
)


class RouteRequest(BaseModel):
    prompt: str


@app.post("/route")
async def route_prompt(req: RouteRequest):
    classification = classify_prompt(req.prompt)

    start = time.perf_counter()
    try:
        result = await call_ollama(req.prompt, classification["mode"])
    except Exception as e:
        # 502 signals upstream (Ollama) failure, not a bug in this service
        raise HTTPException(status_code=502, detail=f"Ollama error: {e}")
    latency_ms = round((time.perf_counter() - start) * 1000, 2)

    now = datetime.now(timezone.utc).isoformat()

    metadata = {
        "timestamp":             now,
        "prompt_preview":        req.prompt[:100],
        "model_used":            "gemma3:1b",
        "mode":                  classification["mode"],
        "complexity":            classification["complexity"],
        "classification_reason": classification["reason"],
        "latency_ms":            latency_ms,
        "input_tokens":          result["input_tokens"],
        "output_tokens":         result["output_tokens"],
        "estimated_cost_usd":    result["estimated_cost_usd"],
    }

    # Run synchronous SQLite write in a thread pool to keep the event loop free
    await asyncio.to_thread(database.insert_request, metadata)

    return {
        "response": result["text"],
        "metadata": {k: v for k, v in metadata.items() if k != "prompt_preview"},
    }


@app.get("/health")
async def health():
    return {"status": "ok", "model": "gemma3:1b"}
