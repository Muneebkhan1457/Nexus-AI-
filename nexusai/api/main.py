from __future__ import annotations

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from nexusai.core.config import get_settings
from nexusai.core.graph import run_research
from nexusai.core.langgraph_blueprint import build_langgraph_blueprint
from nexusai.core.models import HealthResponse, ResearchReport, ResearchRequest
from nexusai.retrieval.uploads import SUPPORTED_SUFFIXES, save_uploaded_document

settings = get_settings()

app = FastAPI(
    title=settings.app_name,
    version="0.1.0",
    description="Multi-agent research system with verification and confidence scoring.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(status="ok", app=settings.app_name, environment=settings.environment)


@app.get("/graph")
async def graph_blueprint() -> dict:
    return build_langgraph_blueprint()


@app.post("/research", response_model=ResearchReport)
async def research(request: ResearchRequest) -> ResearchReport:
    return await run_research(request, settings)


@app.post("/research/stream")
async def research_stream(request: ResearchRequest) -> StreamingResponse:
    async def generate():
        report = await run_research(request, settings)
        for token in report.answer.split(" "):
            yield token + " "

    return StreamingResponse(generate(), media_type="text/plain")


@app.post("/documents/upload")
async def upload_document(file: UploadFile = File(...)) -> dict:
    suffix = "." + file.filename.rsplit(".", 1)[-1].lower() if "." in file.filename else ".txt"
    if suffix not in SUPPORTED_SUFFIXES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Use: {', '.join(sorted(SUPPORTED_SUFFIXES))}",
        )
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    result = save_uploaded_document(file.filename, content, settings.documents_path)
    return {"status": "ok", **result}
