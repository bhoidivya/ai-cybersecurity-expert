"""FastAPI server for the AI Cybersecurity Expert."""

from __future__ import annotations

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.api.model_service import CybersecurityLLMService
from src.prompts import TaskMode

app = FastAPI(
    title="AI Cybersecurity Expert API",
    description=(
        "Fine-tuned LLM inference API for network security, vulnerability analysis, "
        "CVE/OWASP explanations, defensive recommendations, and CCNA/CCNP Security Q&A."
    ),
    version="0.1.0",
)

_service = CybersecurityLLMService()


def get_llm_service() -> CybersecurityLLMService:
    """FastAPI dependency returning the active LLM service."""
    return _service


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, description="Cybersecurity question or prompt.")
    context: str = Field(default="", description="Optional log, snippet, or vulnerability description.")
    mode: TaskMode = Field(default=TaskMode.GENERAL)
    max_new_tokens: int = Field(default=512, ge=32, le=2048)
    temperature: float = Field(default=0.3, ge=0.0, le=1.5)


class SpecializedRequest(BaseModel):
    input_text: str = Field(..., min_length=3, description="Primary question, CVE ID, or description.")
    context: str = Field(default="", description="Optional additional technical context.")
    max_new_tokens: int = Field(default=512, ge=32, le=2048)
    temperature: float = Field(default=0.3, ge=0.0, le=1.5)


class QueryResponse(BaseModel):
    mode: TaskMode
    answer: str
    base_model: str
    adapter_loaded: bool


class HealthResponse(BaseModel):
    status: str
    base_model: str
    model_loaded: bool
    adapter_loaded: bool


@app.get("/")
def root() -> dict[str, str]:
    """Root endpoint with API navigation links."""
    return {
        "service": "AI Cybersecurity Expert API",
        "status": "running",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", response_model=HealthResponse)
def health(service: CybersecurityLLMService = Depends(get_llm_service)) -> HealthResponse:
    return HealthResponse(
        status="ok",
        base_model=service.base_model_name,
        model_loaded=service.is_loaded,
        adapter_loaded=service.adapter_loaded,
    )


def _run_generation(
    service: CybersecurityLLMService,
    instruction: str,
    context: str,
    mode: TaskMode,
    max_new_tokens: int,
    temperature: float,
) -> QueryResponse:
    try:
        answer = service.generate(
            instruction=instruction,
            context=context,
            mode=mode,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference error: {exc}") from exc

    return QueryResponse(
        mode=mode,
        answer=answer,
        base_model=service.base_model_name,
        adapter_loaded=service.adapter_loaded,
    )


@app.post("/ask", response_model=QueryResponse)
def ask(
    req: QueryRequest,
    service: CybersecurityLLMService = Depends(get_llm_service),
) -> QueryResponse:
    return _run_generation(
        service=service,
        instruction=req.question,
        context=req.context,
        mode=req.mode,
        max_new_tokens=req.max_new_tokens,
        temperature=req.temperature,
    )


@app.post("/analyze-vulnerability", response_model=QueryResponse)
def analyze_vulnerability(
    req: SpecializedRequest,
    service: CybersecurityLLMService = Depends(get_llm_service),
) -> QueryResponse:
    return _run_generation(
        service=service,
        instruction=f"Analyze the following vulnerability description:\n{req.input_text}",
        context=req.context,
        mode=TaskMode.VULNERABILITY,
        max_new_tokens=req.max_new_tokens,
        temperature=req.temperature,
    )


@app.post("/explain-cve", response_model=QueryResponse)
def explain_cve(
    req: SpecializedRequest,
    service: CybersecurityLLMService = Depends(get_llm_service),
) -> QueryResponse:
    return _run_generation(
        service=service,
        instruction=f"Explain this CVE or OWASP weakness in detail:\n{req.input_text}",
        context=req.context,
        mode=TaskMode.CVE_OWASP,
        max_new_tokens=req.max_new_tokens,
        temperature=req.temperature,
    )


@app.post("/defensive-recommendations", response_model=QueryResponse)
def defensive_recommendations(
    req: SpecializedRequest,
    service: CybersecurityLLMService = Depends(get_llm_service),
) -> QueryResponse:
    return _run_generation(
        service=service,
        instruction=f"Generate defensive security recommendations for:\n{req.input_text}",
        context=req.context,
        mode=TaskMode.DEFENSIVE,
        max_new_tokens=req.max_new_tokens,
        temperature=req.temperature,
    )


@app.post("/ccna-ccnp", response_model=QueryResponse)
def ccna_ccnp(
    req: SpecializedRequest,
    service: CybersecurityLLMService = Depends(get_llm_service),
) -> QueryResponse:
    return _run_generation(
        service=service,
        instruction=req.input_text,
        context=req.context,
        mode=TaskMode.CCNA_CCNP,
        max_new_tokens=req.max_new_tokens,
        temperature=req.temperature,
    )
