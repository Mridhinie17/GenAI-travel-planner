"""FastAPI backend serving the Travel Planner Pro web interface and streaming API."""

from __future__ import annotations

import json
import os
import queue
import threading
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from planner_service import DatasetStore, TravelPlannerEngine, load_datasets

STORE: DatasetStore | None = None
ENGINE: TravelPlannerEngine | None = None
PDF_REGISTRY: dict[str, str] = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    global STORE, ENGINE
    STORE = load_datasets("datasets")
    ENGINE = TravelPlannerEngine(STORE)
    yield


app = FastAPI(title="Travel Planner PRO", lifespan=lifespan)
os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")


class TravelerProfile(BaseModel):
    age: str = "24"
    gender: str = "Other"
    style: str = "Casual"


class PlanRequest(BaseModel):
    departure: str = Field(..., min_length=1)
    destination: str = Field(..., min_length=1)
    travelers: int = Field(default=2, ge=1, le=20)
    start_date: str
    end_date: str
    budget: float = Field(..., gt=0)
    preference: str = "cultural"
    traveler_profiles: list[TravelerProfile] = Field(default_factory=list)


@app.get("/")
def serve_home() -> FileResponse:
    return FileResponse("static/index.html")


@app.get("/api/metadata")
def get_metadata() -> dict[str, Any]:
    if not STORE or not ENGINE:
        raise HTTPException(status_code=503, detail="Datasets still loading")
    return {
        "counts": {
            "restaurants": int(len(STORE.swiggy_df)),
            "hotels": int(len(STORE.hotel_df)),
            "flights": int(len(STORE.flight_df)),
            "cities": len(STORE.destination_cities),
        },
        "flight_sources": STORE.flight_sources,
        "destination_cities": STORE.destination_cities,
        "groq_configured": bool(ENGINE.groq_key),
        "otm_configured": bool(ENGINE.otm_key),
    }


@app.post("/api/plan/stream")
def generate_plan_stream(req: PlanRequest) -> StreamingResponse:
    """Stream progress events via SSE and emit the final structured trip plan."""
    if not ENGINE:
        raise HTTPException(status_code=503, detail="Planner engine not ready")

    events: queue.Queue[tuple[str, Any]] = queue.Queue()
    payload = req.model_dump()

    def worker() -> None:
        try:
            result = ENGINE.generate_plan(
                payload,
                progress_cb=lambda msg, pct: events.put(("progress", {"message": msg, "percent": pct})),
            )
            events.put(("done", result))
        except Exception as exc:
            events.put(("error", {"message": str(exc)}))

    threading.Thread(target=worker, daemon=True).start()

    def event_stream():
        while True:
            kind, data = events.get()
            if kind == "done":
                pdf_path = data.pop("pdf_path", "")
                if pdf_path and os.path.exists(pdf_path):
                    PDF_REGISTRY[data["plan_id"]] = pdf_path
                data["pdf_url"] = f"/api/pdf/{data['plan_id']}"
                yield f"event: complete\ndata: {json.dumps(data)}\n\n"
                break
            if kind == "error":
                yield f"event: error\ndata: {json.dumps(data)}\n\n"
                break
            yield f"event: progress\ndata: {json.dumps(data)}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.get("/api/pdf/{plan_id}")
def download_pdf(plan_id: str) -> FileResponse:
    pdf_path = PDF_REGISTRY.get(plan_id)
    if not pdf_path or not os.path.exists(pdf_path):
        raise HTTPException(status_code=404, detail="PDF not found")
    return FileResponse(
        pdf_path,
        media_type="application/pdf",
        filename=os.path.basename(pdf_path),
    )
