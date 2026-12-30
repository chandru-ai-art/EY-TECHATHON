"""FastAPI backend server for NAMI – AI-Powered Citizen Service Navigator."""

from __future__ import annotations

import logging
import re
import secrets
import threading
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from .config import BASE_DIR, settings
from .db import SessionStore
from .export_pdf import build_case_file_pdf, build_conversation_pdf, format_conversation_text
from .journey import (
    CaseFileStore,
    JourneyAuditStore,
    JourneyOrchestrator,
    build_case_file,
    build_personalized_checklist,
    classify_intent,
    match_session_documents,
)
from .languages import LANGUAGES
from .models import (
    ApprovalUpdateRequest,
    ChatRequest,
    ChatResponse,
    DocumentConfirmRequest,
    DocumentInfo,
    ExportRequest,
    FeedbackRequest,
    SearchTestRequest,
    TTSRequest,
)
from .rag.document_loader import (
    SUPPORTED_EXTENSIONS,
    compute_file_hash,
    get_document_page_count,
)
from .rag.llm import get_active_llm_name
from .rag.pipeline import RAGPipeline, resolve_session_dir, validate_session_id
from .speech.stt import get_stt_status, transcribe_audio_bytes
from .speech.tts import get_tts_status, synthesize_speech

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("nami")

rag_pipeline: RAGPipeline | None = None
session_store: SessionStore | None = None
journey_orchestrator: JourneyOrchestrator | None = None
case_file_store: CaseFileStore | None = None
audit_store: JourneyAuditStore | None = None


def _sync_knowledge_documents(db: SessionStore, rag: RAGPipeline) -> dict:
    """Register filesystem knowledge docs with approval metadata WITHOUT auto-approving.

    Files inside `knowledge_base/` are explicitly flagged `is_demo=True` so sample
    demonstration guides can NEVER masquerade as organizer-approved content.
    """
    for folder_name, folder_path, is_demo in (
        ("knowledge_base", settings.knowledge_base_dir, True),
        ("uploads", settings.uploads_dir, False),
    ):
        if not folder_path.exists():
            continue
        for p in sorted(folder_path.iterdir()):
            if not p.is_file() or p.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            doc_id = f"{folder_name}:{p.name}"
            db.upsert_knowledge_document(
                document_id=doc_id,
                document_name=p.name,
                source_folder=folder_name,
                stored_path=str(p.resolve()),
                file_type=p.suffix.lower().lstrip("."),
                size_bytes=p.stat().st_size,
                document_hash=compute_file_hash(p),
                page_count=get_document_page_count(p),
                is_demo=is_demo,
                approval_status="PENDING",
            )

    all_docs = db.list_knowledge_documents()
    approved_stats = rag.reindex_approved(all_docs)
    for doc_id, status, cnt in approved_stats.get("per_doc_status", []):
        db.update_document_indexing_status(doc_id, status, cnt)
    return approved_stats


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global rag_pipeline, session_store, journey_orchestrator, case_file_store, audit_store
    settings.ensure_directories()
    session_store = SessionStore()
    rag_pipeline = RAGPipeline()
    journey_orchestrator = JourneyOrchestrator()
    case_file_store = CaseFileStore()
    audit_store = JourneyAuditStore()
    approved_stats = _sync_knowledge_documents(session_store, rag_pipeline)
    logger.info(
        "NAMI ready | Docs: %d | Approved Docs: %d | Approved Chunks: %d | Vector: %s | LLM: %s",
        len(rag_pipeline.list_documents()),
        approved_stats["approved_documents_indexed"],
        approved_stats["approved_chunks_indexed"],
        rag_pipeline.store.backend_name,
        get_active_llm_name(),
    )
    yield


app = FastAPI(
    title="NAMI – AI-Powered Citizen Service Navigator",
    description="Voice-first, multilingual, strictly grounded RAG backend for Indian citizen services.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Lightweight in-memory per-IP rate limiter (zero extra deps)
_RATE_BUCKETS: dict[str, deque[float]] = defaultdict(deque)
_RATE_LOCK = threading.Lock()
_OWNER_TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]{20,128}$")
_ALLOWED_AUDIO_EXTS = {".webm", ".wav", ".mp3", ".m4a", ".mp4", ".ogg", ".flac", ".aac"}
_UPLOAD_CHUNK_SIZE = 1024 * 1024  # 1 MB chunks


@app.middleware("http")
async def rate_limit_middleware(request: Request, call_next):
    rpm = settings.rate_limit_rpm
    path = request.url.path
    if rpm > 0 and path.startswith("/api/") and path != "/api/health":
        client_ip = (request.client.host if request.client else "unknown") or "unknown"
        now = time.monotonic()
        cutoff = now - 60.0
        with _RATE_LOCK:
            bucket = _RATE_BUCKETS[client_ip]
            while bucket and bucket[0] < cutoff:
                bucket.popleft()
            if len(bucket) >= rpm:
                return JSONResponse(
                    status_code=429,
                    content={"detail": "Too many requests. Please slow down and try again."},
                    headers={"Retry-After": "60"},
                )
            bucket.append(now)
    return await call_next(request)


def _get_owner_id(request: Request, response: Response | None = None, create: bool = False) -> str:
    """Resolve the cryptographically random HttpOnly browser-session ownership token."""
    existing = request.cookies.get(settings.session_cookie_name, "")
    if existing and _OWNER_TOKEN_RE.fullmatch(existing):
        return existing
    if not create or response is None:
        return ""
    new_owner = secrets.token_urlsafe(32)
    response.set_cookie(
        key=settings.session_cookie_name,
        value=new_owner,
        httponly=True,
        samesite="lax",
        secure=settings.session_cookie_secure,
        path="/",
        max_age=60 * 60 * 24 * 30,  # 30 days
    )
    return new_owner


def _validate_sid_or_400(session_id: str) -> str:
    try:
        return validate_session_id(session_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _assert_session_owner(
    db: SessionStore, session_id: str, owner_id: str, *, allow_missing: bool = False
) -> None:
    existing_owner = db.get_session_owner(session_id)
    if existing_owner is None:
        if allow_missing:
            return
        raise HTTPException(status_code=404, detail="Session not found.")
    if not owner_id or not secrets.compare_digest(existing_owner, owner_id):
        raise HTTPException(status_code=403, detail="Access denied for this session.")


async def _read_upload_limited(upload: UploadFile, max_bytes: int) -> bytes:
    """Stream-read an uploaded file in bounded chunks, rejecting oversized payloads early."""
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(_UPLOAD_CHUNK_SIZE)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"File exceeds {max_bytes // (1024 * 1024)} MB limit.",
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _validate_file_signature(ext: str, content: bytes) -> bool:
    """Basic magic-byte sanity check so renamed executables/blobs fail cleanly."""
    if not content:
        return False
    if ext == ".pdf":
        return content.startswith(b"%PDF")
    if ext == ".docx":
        return content.startswith(b"PK\x03\x04")
    if ext == ".png":
        return content.startswith(b"\x89PNG\r\n\x1a\n")
    if ext in (".jpg", ".jpeg"):
        return content.startswith(b"\xff\xd8\xff")
    if ext == ".webp":
        return len(content) >= 12 and content[:4] == b"RIFF" and content[8:12] == b"WEBP"
    if ext in (".txt", ".md"):
        return b"\x00" not in content[:4096]
    return True


def _get_rag() -> RAGPipeline:
    if rag_pipeline is None:
        raise HTTPException(status_code=503, detail="Knowledge base is still initializing.")
    return rag_pipeline


def _get_db() -> SessionStore:
    if session_store is None:
        raise HTTPException(status_code=503, detail="Session store is not ready.")
    return session_store


def _get_journey() -> JourneyOrchestrator:
    if journey_orchestrator is None:
        raise HTTPException(status_code=503, detail="Journey engine is not ready.")
    return journey_orchestrator


def _get_case_store() -> CaseFileStore:
    if case_file_store is None:
        raise HTTPException(status_code=503, detail="Case file store is not ready.")
    return case_file_store


def _get_audit() -> JourneyAuditStore:
    if audit_store is None:
        raise HTTPException(status_code=503, detail="Audit store is not ready.")
    return audit_store


def _collect_doc_excerpts(rag: RAGPipeline, sid: str, session_docs: list[dict]) -> dict[int, str]:
    """Read short local excerpts from the session's existing vector index (zero raw disk re-reads)."""
    excerpts: dict[int, str] = {}
    s_store = rag._session_stores.get(sid)
    if s_store is None:
        return excerpts
    by_name: dict[str, str] = {}
    for c in s_store.chunks:
        name = c.get("document_name", "")
        if name and name not in by_name:
            by_name[name] = str(c.get("text") or "")[:400]
    for d in session_docs:
        fn = str(d.get("filename") or "")
        if fn in by_name:
            excerpts[int(d["id"])] = by_name[fn]
    return excerpts


def _verify_admin(x_admin_token: str | None = Header(default=None)) -> None:
    if settings.is_production and not settings.admin_token:
        raise HTTPException(
            status_code=503,
            detail="Admin portal is disabled until ADMIN_TOKEN is configured.",
        )
    if settings.admin_token and not secrets.compare_digest(
        x_admin_token or "", settings.admin_token
    ):
        raise HTTPException(status_code=401, detail="Invalid or missing admin token.")


def _safe_filename(name: str) -> str:
    base = Path(name).name
    cleaned = re.sub(r"[^A-Za-z0-9._\-\u0900-\u0DFF]", "_", base)
    return cleaned.strip("._") or "document.txt"


@app.get("/api/health")
def health() -> dict:
    rag = _get_rag()
    db = _get_db()
    return {
        "status": "ok",
        "documents": len(rag.list_documents()),
        "chunks": len(rag.store.chunks),
        "vector_backend": rag.store.backend_name,
        "llm_provider": get_active_llm_name(),
        "stt_provider": get_stt_status(),
        "tts_provider": get_tts_status(),
        "admin_auth_required": bool(settings.admin_token) or settings.is_production,
        "feedback": db.get_feedback_stats(),
    }


@app.get("/api/languages")
def list_languages() -> list[dict]:
    return [
        {
            "code": lang.code,
            "name_en": lang.name_en,
            "name_native": lang.name_native,
            "flag": lang.flag,
            "speech_locale": lang.speech_locale,
            "edge_voice": lang.edge_voice,
        }
        for lang in LANGUAGES.values()
    ]


@app.post("/api/chat", response_model=ChatResponse)
def chat(req: ChatRequest, request: Request, response: Response) -> ChatResponse:
    rag = _get_rag()
    db = _get_db()
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    owner_id = _get_owner_id(request, response, create=True)
    req_sid = _validate_sid_or_400(req.session_id) if req.session_id else None
    if req_sid:
        _assert_session_owner(db, req_sid, owner_id, allow_missing=True)

    try:
        session_id = db.ensure_session(
            session_id=req_sid,
            language=req.language,
            title_hint=question,
            owner_id=owner_id,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    history = db.get_history(session_id, limit=8)

    db.add_message(
        session_id=session_id,
        role="user",
        content=question,
        language=req.language,
    )

    session_docs = db.list_session_documents(session_id)
    doc_paths = [Path(d["stored_path"]) for d in session_docs]

    # Refuse official eligibility/approval decisions deterministically
    if classify_intent(question) == "REQUEST_OFFICIAL_DECISION":
        _get_audit().record_event(
            session_id=session_id,
            owner_id=owner_id,
            event_type="UNSUPPORTED_REQUEST_REFUSED",
            source_layer="none",
            refusal_reason="Official eligibility/approval decisions cannot be made by NAMI.",
        )
        refusal_map = {
            "en": "I cannot make an official eligibility or approval decision. Only the authorized government office can officially approve or reject an application.",
            "hi": "मैं पात्रता या मंजूरी का आधिकारिक निर्णय नहीं ले सकता। आवेदन को स्वीकार या अस्वीकार करने का अधिकार केवल संबंधित सरकारी कार्यालय के पास है।",
            "ta": "நான் அதிகாரப்பூர்வ தகுதி அல்லது ஒப்புதல் முடிவை எடுக்க முடியாது. விண்ணப்பத்தை அங்கீகரிக்கும் அதிகாரம் சம்பந்தப்பட்ட அரசு அலுவலகத்திற்கு மட்டுமே உள்ளது.",
        }
        refusal_text = refusal_map.get(req.language, refusal_map["en"])
        msg_id = db.add_message(
            session_id=session_id,
            role="assistant",
            content=refusal_text,
            language=req.language,
            grounded=False,
            sources=[],
            provider="journey-guardrail",
        )
        return ChatResponse(
            session_id=session_id,
            message_id=msg_id,
            question=question,
            answer=refusal_text,
            language=req.language,
            reply_language=req.language,
            is_hinglish=False,
            grounded=False,
            sources=[],
            provider="journey-guardrail",
            suggested_questions=[],
            grounding_layer="none",
            approved_sources=[],
            citizen_sources=[],
        )

    result = rag.route_and_answer(
        session_id=session_id,
        doc_paths=doc_paths,
        question=question,
        selected_language=req.language,
        history=history,
        simplify=req.simplify,
        previous_answer=req.previous_answer,
    )

    sources_dict = [s.model_dump() for s in result["sources"]]
    msg_id = db.add_message(
        session_id=session_id,
        role="assistant",
        content=result["answer"],
        language=result["reply_language"],
        grounded=result["grounded"],
        sources=sources_dict,
        provider=result["provider"],
    )

    _get_audit().record_event(
        session_id=session_id,
        owner_id=owner_id,
        event_type="CHAT_TURN_PROCESSED",
        source_layer=str(result.get("grounding_layer", "none")),
        source_ids=[s.document_id or s.document_name for s in result["sources"]],
    )

    return ChatResponse(
        session_id=session_id,
        message_id=msg_id,
        question=question,
        answer=result["answer"],
        language=req.language,
        reply_language=result["reply_language"],
        is_hinglish=result["is_hinglish"],
        grounded=result["grounded"],
        sources=result["sources"],
        provider=result["provider"],
        suggested_questions=result["suggested_questions"],
        grounding_layer=result.get("grounding_layer", "none"),
        approved_sources=result.get("approved_sources", []),
        citizen_sources=result.get("citizen_sources", []),
    )


@app.post("/api/feedback")
def submit_feedback(req: FeedbackRequest, request: Request) -> dict:
    db = _get_db()
    owner_id = _get_owner_id(request, create=False)
    if not owner_id:
        raise HTTPException(status_code=403, detail="Access denied for this message.")
    ok = db.set_feedback(req.message_id, req.rating, req.comment, owner_id=owner_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Message not found.")
    return {"ok": True, "message_id": req.message_id, "rating": req.rating}


@app.post("/api/stt")
async def speech_to_text(
    audio: UploadFile = File(...),
    language: str = Form(default="hi"),
) -> dict:
    filename = audio.filename or "audio.webm"
    ext = Path(filename).suffix.lower() or ".webm"
    if ext not in _ALLOWED_AUDIO_EXTS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported audio format '{ext}'.",
        )
    if audio.content_type and not (
        audio.content_type.startswith("audio/") or audio.content_type in ("video/webm", "application/octet-stream")
    ):
        raise HTTPException(status_code=400, detail="Invalid audio MIME type.")
    data = await _read_upload_limited(audio, settings.max_stt_bytes)
    try:
        return transcribe_audio_bytes(
            audio_bytes=data,
            filename=filename,
            language=language,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        # 501 cleanly signals browser fallback without alarming errors
        raise HTTPException(status_code=501, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("STT failed")
        raise HTTPException(status_code=500, detail=f"STT error: {exc}") from exc


@app.post("/api/tts")
async def text_to_speech(req: TTSRequest) -> Response:
    try:
        audio_bytes, media_type, provider = await synthesize_speech(
            text=req.text, language=req.language, slow=req.slow
        )
        return Response(
            content=audio_bytes,
            media_type=media_type,
            headers={
                "X-TTS-Provider": provider,
                "Cache-Control": "public, max-age=3600",
            },
        )
    except Exception as exc:
        logger.warning("TTS synthesis unavailable: %s", exc)
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/sessions")
def list_sessions(request: Request) -> list[dict]:
    owner_id = _get_owner_id(request, create=False)
    if not owner_id:
        return []
    return _get_db().list_sessions(owner_id=owner_id)


@app.get("/api/sessions/{session_id}")
def get_session(session_id: str, request: Request) -> dict:
    sid = _validate_sid_or_400(session_id)
    db = _get_db()
    owner_id = _get_owner_id(request, create=False)
    _assert_session_owner(db, sid, owner_id)
    data = db.get_session(sid, owner_id=owner_id)
    if not data:
        raise HTTPException(status_code=404, detail="Session not found.")
    return data


@app.delete("/api/sessions/{session_id}")
def delete_session(session_id: str, request: Request) -> dict:
    sid = _validate_sid_or_400(session_id)
    db = _get_db()
    owner_id = _get_owner_id(request, create=False)
    _assert_session_owner(db, sid, owner_id)
    ok = db.delete_session(sid, owner_id=owner_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Session not found.")
    _get_rag().clear_session_index(sid)
    return {"ok": True}


# ---------------------------------------------------------------------------
# Session-Scoped Document Upload Endpoints (Upload -> Ask Only From These)
# ---------------------------------------------------------------------------


@app.get("/api/sessions/{session_id}/documents")
def list_session_docs(session_id: str, request: Request) -> list[dict]:
    sid = _validate_sid_or_400(session_id)
    db = _get_db()
    owner_id = _get_owner_id(request, create=False)
    existing_owner = db.get_session_owner(sid)
    if existing_owner is None:
        return []
    if not owner_id or not secrets.compare_digest(existing_owner, owner_id):
        raise HTTPException(status_code=403, detail="Access denied for this session.")
    docs = db.list_session_documents(sid)
    return [
        {
            "id": d["id"],
            "filename": d["filename"],
            "file_type": d["file_type"],
            "size_bytes": d["size_bytes"],
            "chunks_count": d["chunks_count"],
            "created_at": d["created_at"],
        }
        for d in docs
    ]


@app.post("/api/sessions/{session_id}/documents")
async def upload_session_documents(
    session_id: str,
    request: Request,
    response: Response,
    files: list[UploadFile] = File(...),
    language: str = Form(default="ta"),
) -> dict:
    """Upload one or more documents (PDF, DOCX, TXT, MD, or Image) for this session only."""
    sid = _validate_sid_or_400(session_id)
    db = _get_db()
    rag = _get_rag()
    owner_id = _get_owner_id(request, response, create=True)
    _assert_session_owner(db, sid, owner_id, allow_missing=True)

    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")

    try:
        session_upload_dir = resolve_session_dir(settings.uploads_dir, sid)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    session_upload_dir.mkdir(parents=True, exist_ok=True)

    first_name = files[0].filename or "Uploaded document"
    try:
        db.ensure_session(
            session_id=sid, language=language, title_hint=first_name, owner_id=owner_id
        )
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc

    uploaded: list[dict] = []
    errors: list[str] = []

    for f in files:
        if not f.filename:
            continue
        ext = Path(f.filename).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
            errors.append(f"{f.filename}: unsupported file type '{ext}' (allowed: {allowed})")
            continue

        safe_name = _safe_filename(f.filename)
        if not safe_name.lower().endswith(ext):
            safe_name = f"{Path(safe_name).stem}{ext}"

        try:
            content = await _read_upload_limited(f, settings.max_upload_bytes)
        except HTTPException as exc:
            errors.append(f"{f.filename}: {exc.detail}")
            continue

        if not _validate_file_signature(ext, content):
            errors.append(f"{f.filename}: file content does not match extension '{ext}'")
            continue

        dest = (session_upload_dir / safe_name).resolve()
        if session_upload_dir.resolve() not in dest.parents:
            errors.append(f"{f.filename}: invalid file destination")
            continue
        dest.write_bytes(content)

        # Immediately validate & extract text so bad/unreadable images fail loudly
        try:
            from .rag.document_loader import load_document_chunks

            chunks = load_document_chunks(
                path=dest,
                source_folder=f"session:{sid}",
                chunk_size=settings.rag_chunk_size,
                overlap=settings.rag_chunk_overlap,
            )
            if not chunks:
                dest.unlink(missing_ok=True)
                errors.append(f"{f.filename}: no readable text found")
                continue
        except Exception as exc:
            dest.unlink(missing_ok=True)
            errors.append(f"{f.filename}: {exc}")
            continue

        record = db.add_session_document(
            session_id=sid,
            filename=safe_name,
            stored_path=str(dest),
            file_type=ext.lstrip("."),
            size_bytes=len(content),
            chunks_count=len(chunks),
        )
        _get_audit().record_event(
            session_id=sid,
            owner_id=owner_id,
            event_type="DOCUMENT_UPLOADED",
            source_layer="citizen_upload",
            source_ids=[f"session:{sid}:{safe_name}"],
            new_status="UPLOADED",
        )
        uploaded.append(
            {
                "id": record["id"],
                "filename": record["filename"],
                "file_type": record["file_type"],
                "size_bytes": record["size_bytes"],
                "chunks_count": record["chunks_count"],
                "created_at": record["created_at"],
            }
        )

    if not uploaded and errors:
        raise HTTPException(status_code=400, detail="; ".join(errors))

    all_docs = db.list_session_documents(sid)
    total_chunks = rag.build_session_index(
        session_id=sid,
        doc_paths=[Path(d["stored_path"]) for d in all_docs],
    )

    return {
        "ok": True,
        "session_id": sid,
        "uploaded": uploaded,
        "documents": [
            {
                "id": d["id"],
                "filename": d["filename"],
                "file_type": d["file_type"],
                "size_bytes": d["size_bytes"],
                "chunks_count": d["chunks_count"],
                "created_at": d["created_at"],
            }
            for d in all_docs
        ],
        "total_chunks": total_chunks,
        "errors": errors,
    }


@app.delete("/api/sessions/{session_id}/documents/{doc_id}")
def delete_session_doc(session_id: str, doc_id: int, request: Request) -> dict:
    sid = _validate_sid_or_400(session_id)
    db = _get_db()
    rag = _get_rag()
    owner_id = _get_owner_id(request, create=False)
    _assert_session_owner(db, sid, owner_id)
    doc = db.get_session_document(sid, doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")

    uploads_dir = resolve_session_dir(settings.uploads_dir, sid)
    target = Path(doc["stored_path"]).resolve()
    if uploads_dir in target.parents:
        target.unlink(missing_ok=True)
    db.delete_session_document(sid, doc_id)

    remaining = db.list_session_documents(sid)
    total_chunks = rag.build_session_index(
        session_id=sid,
        doc_paths=[Path(d["stored_path"]) for d in remaining],
    )
    return {
        "ok": True,
        "deleted_id": doc_id,
        "remaining_documents": len(remaining),
        "total_chunks": total_chunks,
    }


@app.post("/api/export")
def export_conversation(req: ExportRequest, request: Request) -> Response:
    db = _get_db()
    title = req.title or "NAMI Citizen Conversation"
    messages = req.messages or []

    if req.session_id:
        sid = _validate_sid_or_400(req.session_id)
        owner_id = _get_owner_id(request, create=False)
        _assert_session_owner(db, sid, owner_id)
        if not messages:
            sess = db.get_session(sid, owner_id=owner_id)
            if not sess:
                raise HTTPException(status_code=404, detail="Session not found.")
            title = sess["title"]
            messages = sess["messages"]

    if not messages:
        raise HTTPException(status_code=400, detail="No messages to export.")

    if req.format == "pdf":
        pdf_bytes = build_conversation_pdf(title=title, messages=messages)
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": 'attachment; filename="nami-conversation.pdf"'},
        )

    text_content = format_conversation_text(title=title, messages=messages)
    return PlainTextResponse(
        content=text_content,
        media_type="text/plain; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="nami-conversation.txt"'},
    )


# ---------------------------------------------------------------------------
# Phase D: Checklist, Readiness, Case File, Mock Referral & Audit Endpoints
# ---------------------------------------------------------------------------


def _build_session_case_bundle(sid: str, owner_id: str | None, language: str = "en"):
    db = _get_db()
    rag = _get_rag()
    orch = _get_journey()

    session_docs = db.list_session_documents(sid)
    state = orch.state_store.get(sid, owner_id=owner_id)
    journey = orch.get_journey(state.journey_id if state else None)
    excerpts = _collect_doc_excerpts(rag, sid, session_docs)
    evidence = match_session_documents(
        journey=journey,
        session_docs=session_docs,
        collected_facts=state.collected_facts if state else {},
        doc_excerpts=excerpts,
    )
    checklist, readiness = build_personalized_checklist(
        journey=journey,
        state=state,
        evidence_matches=evidence,
    )
    sess = db.get_session(sid, owner_id=owner_id)
    original_request = sess["title"] if sess else ""
    rep_lang = sess["language"] if sess else language
    case_file = build_case_file(
        session_id=sid,
        journey=journey,
        state=state,
        session_docs=session_docs,
        evidence_matches=evidence,
        original_request=original_request,
        language=rep_lang,
    )
    return state, journey, evidence, checklist, readiness, case_file


@app.get("/api/journey/{session_id}/checklist")
def get_journey_checklist(session_id: str, request: Request) -> dict:
    sid = _validate_sid_or_400(session_id)
    db = _get_db()
    owner_id = _get_owner_id(request, create=False)
    _assert_session_owner(db, sid, owner_id)
    state, journey, evidence, checklist, readiness, _cf = _build_session_case_bundle(sid, owner_id)
    _get_audit().record_event(
        session_id=sid,
        owner_id=owner_id,
        journey_id=journey.journey_id if journey else None,
        event_type="CHECKLIST_GENERATED",
        source_layer="approved_pack" if journey else "none",
    )
    return {
        "session_id": sid,
        "journey_id": journey.journey_id if journey else None,
        "journey_name": journey.journey_name if journey else None,
        "current_stage": state.current_stage if state else "INITIAL",
        "items": [i.model_dump() for i in checklist],
        "evidence": [e.model_dump() for e in evidence],
        "readiness": readiness.model_dump(),
    }


@app.get("/api/journey/{session_id}/readiness")
def get_journey_readiness(session_id: str, request: Request) -> dict:
    sid = _validate_sid_or_400(session_id)
    db = _get_db()
    owner_id = _get_owner_id(request, create=False)
    _assert_session_owner(db, sid, owner_id)
    state, journey, evidence, _checklist, readiness, _cf = _build_session_case_bundle(sid, owner_id)
    return {
        "session_id": sid,
        "journey_id": journey.journey_id if journey else None,
        "journey_name": journey.journey_name if journey else None,
        "current_stage": state.current_stage if state else "INITIAL",
        "confirmed_facts": (
            {k: v.value for k, v in state.collected_facts.items() if v.user_confirmed}
            if state else {}
        ),
        "missing_facts": state.missing_facts if state else [],
        "unresolved_facts": state.unresolved_facts if state else [],
        "current_question": state.current_question if state else None,
        "readiness": readiness.model_dump(),
        "evidence": [e.model_dump() for e in evidence],
    }


@app.get("/api/journey/{session_id}/case-file")
def get_journey_case_file(session_id: str, request: Request) -> dict:
    sid = _validate_sid_or_400(session_id)
    db = _get_db()
    owner_id = _get_owner_id(request, create=False)
    _assert_session_owner(db, sid, owner_id)
    existing = _get_case_store().get_latest(sid, owner_id=owner_id)
    if existing is not None:
        return existing.model_dump()
    _state, journey, _ev, _chk, _rd, cf = _build_session_case_bundle(sid, owner_id)
    _get_case_store().save(cf, owner_id=owner_id)
    return cf.model_dump()


@app.post("/api/journey/{session_id}/case-file/generate")
def generate_journey_case_file(session_id: str, request: Request) -> dict:
    sid = _validate_sid_or_400(session_id)
    db = _get_db()
    owner_id = _get_owner_id(request, create=False)
    _assert_session_owner(db, sid, owner_id)
    _state, journey, _ev, _chk, _rd, cf = _build_session_case_bundle(sid, owner_id)
    _get_case_store().save(cf, owner_id=owner_id)
    _get_audit().record_event(
        session_id=sid,
        owner_id=owner_id,
        journey_id=journey.journey_id if journey else None,
        event_type="CASE_FILE_GENERATED",
        source_layer="approved_pack" if journey else "none",
        new_status=cf.case_status,
    )
    return cf.model_dump()


@app.get("/api/journey/{session_id}/case-file/export.json")
def export_case_file_json(session_id: str, request: Request) -> Response:
    sid = _validate_sid_or_400(session_id)
    db = _get_db()
    owner_id = _get_owner_id(request, create=False)
    _assert_session_owner(db, sid, owner_id)
    _state, _journey, _ev, _chk, _rd, cf = _build_session_case_bundle(sid, owner_id)
    _get_case_store().save(cf, owner_id=owner_id)
    safe_name = f"nami-case-file-{sid}.json"
    return Response(
        content=cf.model_dump_json(indent=2),
        media_type="application/json; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{safe_name}"'},
    )


@app.get("/api/journey/{session_id}/case-file/export.pdf")
def export_case_file_pdf(session_id: str, request: Request) -> Response:
    sid = _validate_sid_or_400(session_id)
    db = _get_db()
    owner_id = _get_owner_id(request, create=False)
    _assert_session_owner(db, sid, owner_id)
    _state, _journey, _ev, _chk, _rd, cf = _build_session_case_bundle(sid, owner_id)
    _get_case_store().save(cf, owner_id=owner_id)
    pdf_bytes = build_case_file_pdf(cf.model_dump())
    safe_name = f"nami-case-file-{sid}.pdf"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{safe_name}"'},
    )


@app.get("/api/journey/{session_id}/audit")
def get_journey_audit(session_id: str, request: Request) -> list[dict]:
    sid = _validate_sid_or_400(session_id)
    db = _get_db()
    owner_id = _get_owner_id(request, create=False)
    _assert_session_owner(db, sid, owner_id)
    events = _get_audit().list_events(sid, owner_id=owner_id)
    return [e.model_dump() for e in events]


@app.post("/api/journey/{session_id}/documents/{document_id}/confirm")
def confirm_session_doc(
    session_id: str,
    document_id: int,
    req: DocumentConfirmRequest,
    request: Request,
) -> dict:
    sid = _validate_sid_or_400(session_id)
    db = _get_db()
    owner_id = _get_owner_id(request, create=False)
    _assert_session_owner(db, sid, owner_id)
    existing = db.get_session_document(sid, document_id)
    if not existing:
        raise HTTPException(status_code=404, detail="Session document not found.")
    prev_status = existing.get("verification_status", "UPLOADED")
    updated = db.confirm_session_document(
        session_id=sid,
        doc_id=document_id,
        confirmed=req.confirmed,
        verification_status=req.verification_status,
    )
    _get_audit().record_event(
        session_id=sid,
        owner_id=owner_id,
        event_type="DOCUMENT_STATUS_CHANGED",
        source_layer="citizen_upload",
        source_ids=[f"session:{sid}:{existing['filename']}"],
        previous_status=prev_status,
        new_status=(updated or {}).get("verification_status"),
    )
    return {"ok": True, "document": updated}


# ---------------------------------------------------------------------------
# Admin Knowledge Base Endpoints
# ---------------------------------------------------------------------------


@app.get("/api/admin/documents", response_model=list[DocumentInfo])
def admin_list_documents(_: None = Depends(_verify_admin)) -> list[dict]:
    rag = _get_rag()
    db = _get_db()
    docs = rag.list_documents()
    meta_by_id = {d["document_id"]: d for d in db.list_knowledge_documents()}
    enriched: list[dict] = []
    for item in docs:
        doc_id = f"{item['source_folder']}:{item['filename']}"
        meta = meta_by_id.get(doc_id)
        if meta:
            item.update(
                {
                    "document_id": meta["document_id"],
                    "approval_status": meta["approval_status"],
                    "is_demo": bool(meta["is_demo"]),
                    "approval_authority": meta["approval_authority"],
                    "version": meta["version"],
                    "effective_date": meta["effective_date"],
                    "expiry_date": meta["expiry_date"],
                    "upload_timestamp": meta["upload_timestamp"],
                    "document_hash": meta["document_hash"],
                    "page_count": meta["page_count"],
                    "indexing_status": meta["indexing_status"],
                }
            )
        else:
            item["document_id"] = doc_id
            item["is_demo"] = item["source_folder"] == "knowledge_base"
        enriched.append(item)
    return enriched


@app.post("/api/admin/documents/upload")
async def admin_upload_document(
    file: UploadFile = File(...),
    _: None = Depends(_verify_admin),
) -> dict:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename.")
    ext = Path(file.filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {allowed}",
        )

    safe_name = _safe_filename(file.filename)
    if not safe_name.lower().endswith(ext):
        safe_name = f"{Path(safe_name).stem}{ext}"

    content = await _read_upload_limited(file, settings.max_upload_bytes)
    if not _validate_file_signature(ext, content):
        raise HTTPException(
            status_code=400,
            detail=f"File content does not match extension '{ext}'.",
        )

    dest = (settings.uploads_dir / safe_name).resolve()
    if settings.uploads_dir.resolve() not in dest.parents:
        raise HTTPException(status_code=400, detail="Invalid upload destination.")
    dest.write_bytes(content)

    # Register as PENDING — NEVER auto-approved merely because an admin uploaded it!
    db = _get_db()
    rag = _get_rag()
    doc_id = f"uploads:{safe_name}"
    db.upsert_knowledge_document(
        document_id=doc_id,
        document_name=safe_name,
        source_folder="uploads",
        stored_path=str(dest),
        file_type=ext.lstrip("."),
        size_bytes=len(content),
        document_hash=compute_file_hash(dest),
        page_count=get_document_page_count(dest),
        is_demo=False,
        approval_status="PENDING",
    )

    stats = rag.reindex_all()
    approved_stats = _sync_knowledge_documents(db, rag)
    return {
        "ok": True,
        "document_id": doc_id,
        "filename": safe_name,
        "approval_status": "PENDING",
        "size_bytes": len(content),
        **stats,
        "approved_documents_indexed": approved_stats["approved_documents_indexed"],
        "approved_chunks_indexed": approved_stats["approved_chunks_indexed"],
    }


@app.patch("/api/admin/documents/{document_id:path}/approval")
def admin_update_document_approval(
    document_id: str,
    req: ApprovalUpdateRequest,
    _: None = Depends(_verify_admin),
) -> dict:
    db = _get_db()
    rag = _get_rag()
    doc = db.get_knowledge_document(document_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    if bool(doc.get("is_demo")) and req.approval_status == "APPROVED":
        raise HTTPException(
            status_code=400,
            detail="Sample demo guides cannot be approved as official organizer information.",
        )

    updated = db.update_document_approval(
        document_id=document_id,
        approval_status=req.approval_status,
        approval_authority=req.approval_authority,
        version=req.version,
        effective_date=req.effective_date,
        expiry_date=req.expiry_date,
    )
    approved_stats = _sync_knowledge_documents(db, rag)
    return {
        "ok": True,
        "document": updated,
        "approved_documents_indexed": approved_stats["approved_documents_indexed"],
        "approved_chunks_indexed": approved_stats["approved_chunks_indexed"],
    }


@app.delete("/api/admin/documents/{source_folder}/{filename}")
def admin_delete_document(
    source_folder: str,
    filename: str,
    _: None = Depends(_verify_admin),
) -> dict:
    if source_folder not in ("knowledge_base", "uploads"):
        raise HTTPException(status_code=400, detail="Invalid folder.")
    folder = settings.knowledge_base_dir if source_folder == "knowledge_base" else settings.uploads_dir
    target = (folder / Path(filename).name).resolve()
    if folder.resolve() not in target.parents or not target.exists():
        raise HTTPException(status_code=404, detail="Document not found.")

    target.unlink()
    stats = _get_rag().reindex_all()
    return {"ok": True, "deleted": filename, **stats}


@app.post("/api/admin/reindex")
def admin_reindex(_: None = Depends(_verify_admin)) -> dict:
    return {"ok": True, **_get_rag().reindex_all()}


@app.post("/api/admin/search")
def admin_search_test(
    req: SearchTestRequest,
    _: None = Depends(_verify_admin),
) -> dict:
    rag = _get_rag()
    expanded = rag.expand_query(req.query)
    hits = rag.store.search(expanded, top_k=req.top_k)
    return {"query": req.query, "expanded_query": expanded, "results": hits}


# ---------------------------------------------------------------------------
# Built Frontend Static Serving (single-process production mode)
# ---------------------------------------------------------------------------

FRONTEND_DIST = BASE_DIR / "frontend" / "dist"
if (FRONTEND_DIST / "assets").exists():
    app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIST / "assets")), name="assets")


@app.get("/{full_path:path}")
def serve_spa(full_path: str):
    if full_path.startswith("api/"):
        raise HTTPException(status_code=404, detail="API route not found.")
    if FRONTEND_DIST.exists():
        candidate = (FRONTEND_DIST / full_path).resolve()
        if full_path and candidate.is_file() and FRONTEND_DIST.resolve() in candidate.parents:
            return FileResponse(str(candidate))
        index_html = FRONTEND_DIST / "index.html"
        if index_html.exists():
            return FileResponse(str(index_html))
    return PlainTextResponse(
        "NAMI backend is running. Build frontend with `cd frontend && npm run build` or run Vite dev server."
    )
