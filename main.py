import os
import base64
import csv
import httpx

from contextlib import asynccontextmanager
from typing import Optional
from pathlib import Path

from dotenv import load_dotenv

from fastapi import FastAPI, HTTPException, UploadFile, File, Header
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel


# =========================================================
# CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")

AUDICLABS_API_KEY = os.getenv("AUDICLABS_API_KEY")
AUDICLABS_BASE_URL = "https://api.audiclabs.com/v1"


# =========================================================
# DATABASE & RAG IMPORTS
# =========================================================

from db import (
    init_db,
    authenticate_user,
    get_user_by_username,
    list_tenants,
    create_tenant,
    create_user,
    list_users,
    upsert_entities_from_csv,
    upsert_events_from_csv,
    create_entity,
    get_entity,
    list_entities,
    create_event,
    get_event,
    list_events,
    save_chat,
    list_chat_logs,
)

from rag import (
    ask_nivu,
    clean_for_tts,
    reload_csv_to_chroma,
    TRAVEL_CSV,
    EVENTS_CSV,
)


# =========================================================
# ROLE & TENANT HELPERS
# =========================================================

def resolve_actor(username: Optional[str]) -> Optional[dict]:
    if not username:
        return None
    return get_user_by_username(username)


def require_staff_actor(username: Optional[str], allowed_roles: tuple[str, ...]) -> dict:
    actor = resolve_actor(username)
    if not actor:
        raise HTTPException(
            status_code=401,
            detail="Authentication required. Please log in first."
        )
    if actor.get("role") not in allowed_roles:
        raise HTTPException(
            status_code=403,
            detail=f"Role '{actor.get('role')}' is not authorized for this action."
        )
    return actor


def effective_tenant_for_read(actor: Optional[dict], requested_tenant: Optional[str]) -> str:
    if actor and actor.get("role") == "super_admin":
        return requested_tenant or "all"
    if actor and actor.get("role") == "admin":
        return actor.get("tenant_id") or "nivu_demo"
    if actor and actor.get("role") == "client":
        return actor.get("tenant_id") or "nivu_demo"
    if requested_tenant and requested_tenant != "all":
        return requested_tenant
    return "nivu_demo"


def read_events_from_csv():
    if not EVENTS_CSV.exists():
        return []
    with open(EVENTS_CSV, "r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        return [
            {
                str(key).strip(): str(value or "").strip()
                for key, value in row.items()
                if key is not None
            }
            for row in reader
        ]


def get_event_id(event: dict):
    possible_keys = ["event_id", "id", "eventid", "event_code"]
    for key, value in event.items():
        if key.strip().lower() in possible_keys:
            return str(value).strip()
    return None


def find_event(event_id: str, tenant_id: Optional[str] = None):
    db_event = get_event(event_id, tenant_id=tenant_id)
    if db_event:
        return db_event

    if tenant_id and tenant_id != "all" and tenant_id != "nivu_demo":
        return None

    for event in read_events_from_csv():
        current_id = get_event_id(event)
        if current_id and current_id.lower() == event_id.lower():
            return event
    return None


def find_events(
    tenant_id: Optional[str] = None,
    city: Optional[str] = None,
    status: Optional[str] = None
):
    db_events = list_events(tenant_id=tenant_id, city=city, status=status)
    if db_events:
        return db_events

    if tenant_id and tenant_id != "all" and tenant_id != "nivu_demo":
        return []

    events = read_events_from_csv()
    if city:
        events = [
            e for e in events
            if any(k.lower() == "city" and v.lower() == city.lower() for k, v in e.items())
        ]
    if status:
        events = [
            e for e in events
            if any(k.lower() == "status" and v.lower() == status.lower() for k, v in e.items())
        ]
    return events


# =========================================================
# APPLICATION LIFESPAN
# =========================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    upsert_entities_from_csv(str(TRAVEL_CSV), tenant_id="nivu_demo")
    upsert_events_from_csv(str(EVENTS_CSV), tenant_id="nivu_demo")
    yield


# =========================================================
# FASTAPI APPLICATION
# =========================================================

app = FastAPI(
    title="NiVU AI Travel Companion",
    version="1.2.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


# =========================================================
# REQUEST MODELS
# =========================================================

class LoginRequest(BaseModel):
    username: str
    password: str


class ChatRequest(BaseModel):
    query: str
    username: Optional[str] = None
    tenant_id: str = "nivu_demo"
    language: str = "en-US"


class TenantCreateRequest(BaseModel):
    id: str
    name: str
    region: str = "India"


class UserCreateRequest(BaseModel):
    username: str
    password: str
    role: str = "client"
    tenant_id: str = "nivu_demo"
    full_name: str = ""


class EntityCreateRequest(BaseModel):
    name: str
    city: str
    category: str = "attraction"
    tenant_id: Optional[str] = None
    state: str = ""
    neighborhood: str = ""
    price_tier: str = ""
    highlights: str = ""
    practical_info: str = ""
    description: str = ""


class EventCreateRequest(BaseModel):
    event_name: str
    city: str
    event_category: str = "festival"
    tenant_id: Optional[str] = None
    venue: str = ""
    address: str = ""
    start_date: str = ""
    end_date: str = ""
    start_time: str = ""
    end_time: str = ""
    description: str = ""
    highlights: str = ""
    ticket_price: str = ""
    booking_url: str = ""
    status: str = "upcoming"


# =========================================================
# FRONTEND ROUTES
# =========================================================

def get_frontend_file():
    frontend_file = BASE_DIR / "nivu_index.html"
    if not frontend_file.exists():
        raise HTTPException(status_code=404, detail="nivu_index.html not found.")
    return frontend_file


@app.get("/nivu", response_class=FileResponse)
def nivu_home():
    return FileResponse(get_frontend_file())


@app.get("/nivu/events/{event_id}", response_class=FileResponse)
def nivu_event_page(event_id: str):
    return FileResponse(get_frontend_file())


@app.get("/nivu/entities/{slug}", response_class=FileResponse)
def nivu_entity_page(slug: str):
    return FileResponse(get_frontend_file())


# =========================================================
# AUDICLABS HELPERS
# =========================================================

def check_audiclabs_key():
    if not AUDICLABS_API_KEY:
        raise HTTPException(status_code=500, detail="AUDICLABS_API_KEY is missing.")


async def create_audiclabs_ticket(service: str):
    check_audiclabs_key()
    if service not in ["stt", "tts"]:
        raise HTTPException(status_code=400, detail="Service must be stt or tts.")

    headers = {
        "Authorization": f"Bearer {AUDICLABS_API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {"service": service, "endpoint": "stream"}

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(
                f"{AUDICLABS_BASE_URL}/tickets",
                headers=headers,
                json=payload
            )
        if response.is_error:
            raise HTTPException(status_code=502, detail=f"AudicLabs ticket error: {response.text}")
        result = response.json()
        if not result.get("ticket") or not result.get("url"):
            raise HTTPException(status_code=502, detail="Invalid ticket response from AudicLabs.")
        return {"ticket": result["ticket"], "url": result["url"]}
    except httpx.RequestError:
        raise HTTPException(status_code=502, detail="Could not connect to AudicLabs.")


@app.post("/api/ticket/{service}")
async def audiclabs_ticket(service: str):
    return await create_audiclabs_ticket(service)


async def speech_to_text(audio: UploadFile):
    check_audiclabs_key()
    audio_data = await audio.read()
    if not audio_data:
        raise HTTPException(status_code=400, detail="Empty audio file.")

    headers = {"Authorization": f"Bearer {AUDICLABS_API_KEY}"}
    files = {
        "file": (
            audio.filename or "recording.webm",
            audio_data,
            audio.content_type or "application/octet-stream"
        )
    }
    data = {"model": "audic-stt-1"}

    async with httpx.AsyncClient(timeout=120.0) as client:
        response = await client.post(
            f"{AUDICLABS_BASE_URL}/stt/transcriptions",
            headers=headers,
            files=files,
            data=data
        )
    if response.is_error:
        raise HTTPException(status_code=502, detail=f"AudicLabs STT error: {response.text}")

    transcript = response.json().get("text", "").strip()
    if not transcript:
        raise HTTPException(status_code=422, detail="Could not recognize speech.")
    return transcript


async def text_to_speech(text: str):
    check_audiclabs_key()
    if not text:
        raise HTTPException(status_code=400, detail="No text provided for speech generation.")

    headers = {
        "Authorization": f"Bearer {AUDICLABS_API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": "audic-tts-1",
        "input": text[:5000],
        "voice": "voice_priya_en_in",
        "speed": 1.0,
        "response_format": "mp3",
        "stream": False
    }

    async with httpx.AsyncClient(timeout=120.0) as client:
        response = await client.post(
            f"{AUDICLABS_BASE_URL}/tts/speech",
            headers=headers,
            json=payload
        )
    if response.is_error:
        raise HTTPException(status_code=502, detail=f"AudicLabs TTS error: {response.text}")
    return response.content


# =========================================================
# BASIC & AUTH ROUTES
# =========================================================

@app.get("/")
def home():
    return {
        "message": "Welcome to NiVU AI Travel Companion",
        "status": "running",
        "version": "1.2.0"
    }


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/auth/login")
def login(request: LoginRequest):
    user = authenticate_user(request.username, request.password)
    if not user:
        raise HTTPException(status_code=401, detail="Invalid username or password.")
    return {"message": "Login successful", "user": user}


# =========================================================
# ROLE-PROTECTED ADMIN & SUPER ADMIN ROUTES
# =========================================================

@app.get("/admin/overview")
def admin_overview(x_username: Optional[str] = Header(default=None)):
    actor = require_staff_actor(x_username, ("admin", "super_admin"))
    scope_tenant = "all" if actor["role"] == "super_admin" else actor["tenant_id"]

    return {
        "actor": actor,
        "scope_tenant": scope_tenant,
        "tenants": list_tenants() if actor["role"] == "super_admin" else [
            t for t in list_tenants() if t["id"] == actor["tenant_id"]
        ],
        "users": list_users(tenant_id=scope_tenant),
        "entities_count": len(list_entities(tenant_id=scope_tenant)),
        "events_count": len(find_events(tenant_id=scope_tenant)),
        "recent_chats": list_chat_logs(tenant_id=scope_tenant, limit=25),
    }


@app.post("/admin/tenants")
def api_create_tenant(
    payload: TenantCreateRequest,
    x_username: Optional[str] = Header(default=None)
):
    require_staff_actor(x_username, ("super_admin",))
    try:
        tenant = create_tenant(payload.id, payload.name, payload.region)
        return {"tenant": tenant}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/admin/users")
def api_create_user(
    payload: UserCreateRequest,
    x_username: Optional[str] = Header(default=None)
):
    actor = require_staff_actor(x_username, ("admin", "super_admin"))
    target_tenant = (
        payload.tenant_id
        if actor["role"] == "super_admin" and payload.tenant_id
        else actor["tenant_id"]
    )
    if actor["role"] == "admin" and payload.role == "super_admin":
        raise HTTPException(status_code=403, detail="Admins cannot create super_admin accounts.")
    try:
        user = create_user(
            username=payload.username,
            password=payload.password,
            role=payload.role,
            tenant_id=target_tenant,
            full_name=payload.full_name,
        )
        return {"user": user}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/admin/entities")
def api_create_entity(
    payload: EntityCreateRequest,
    x_username: Optional[str] = Header(default=None)
):
    actor = require_staff_actor(x_username, ("admin", "super_admin"))
    target_tenant = (
        payload.tenant_id
        if actor["role"] == "super_admin" and payload.tenant_id
        else actor["tenant_id"]
    )
    try:
        entity = create_entity({**payload.model_dump(), "tenant_id": target_tenant})
        chunks = reload_csv_to_chroma()
        return {"entity": entity, "indexed_chunks": chunks}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/admin/events")
def api_create_event(
    payload: EventCreateRequest,
    x_username: Optional[str] = Header(default=None)
):
    actor = require_staff_actor(x_username, ("admin", "super_admin"))
    target_tenant = (
        payload.tenant_id
        if actor["role"] == "super_admin" and payload.tenant_id
        else actor["tenant_id"]
    )
    try:
        event = create_event({**payload.model_dump(), "tenant_id": target_tenant})
        chunks = reload_csv_to_chroma()
        return {"event": event, "indexed_chunks": chunks}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/admin/reindex")
def api_reindex_rag(x_username: Optional[str] = Header(default=None)):
    require_staff_actor(x_username, ("admin", "super_admin"))
    try:
        chunks = reload_csv_to_chroma()
        return {"status": "reindexed", "indexed_chunks": chunks}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# =========================================================
# CHAT & VOICE ROUTES
# =========================================================

@app.post("/chat")
def chat(request: ChatRequest):
    query = request.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    actor = resolve_actor(request.username)
    tenant_id = effective_tenant_for_read(actor, request.tenant_id)

    try:
        answer = ask_nivu(
            query,
            language=request.language,
            tenant_id=tenant_id,
            role=actor.get("role") if actor else None,
        )
        if request.username:
            save_chat(request.username, tenant_id, query, answer)
        return {"query": query, "answer": answer, "tenant_id": tenant_id}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/voice/chat")
async def voice_chat(
    audio: UploadFile = File(...),
    username: Optional[str] = None,
    tenant_id: str = "nivu_demo",
    language: str = "en-US"
):
    actor = resolve_actor(username)
    scoped_tenant = effective_tenant_for_read(actor, tenant_id)

    try:
        transcript = await speech_to_text(audio)
        answer = ask_nivu(
            transcript,
            language=language,
            tenant_id=scoped_tenant,
            role=actor.get("role") if actor else None,
        )
        speech_text = clean_for_tts(answer)
        audio_response = await text_to_speech(speech_text)

        if username:
            save_chat(username, scoped_tenant, transcript, answer)

        audio_base64 = base64.b64encode(audio_response).decode("utf-8")
        return {
            "transcript": transcript,
            "answer": answer,
            "audio": audio_base64,
            "audio_type": "audio/mpeg"
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# =========================================================
# EVENTS & TRAVEL ENTITIES
# =========================================================

@app.get("/events")
def get_events(
    tenant_id: str = "nivu_demo",
    city: Optional[str] = None,
    status: Optional[str] = None,
    x_username: Optional[str] = Header(default=None)
):
    actor = resolve_actor(x_username)
    scoped_tenant = effective_tenant_for_read(actor, tenant_id)
    return {
        "events": find_events(tenant_id=scoped_tenant, city=city, status=status)
    }


@app.get("/events/{event_id}")
def event_details(
    event_id: str,
    tenant_id: Optional[str] = None,
    x_username: Optional[str] = Header(default=None)
):
    actor = resolve_actor(x_username)
    scoped_tenant = effective_tenant_for_read(actor, tenant_id)
    event = find_event(event_id, tenant_id=scoped_tenant)
    if not event:
        raise HTTPException(status_code=404, detail="Event not found.")
    return {"event": event}


@app.get("/entities")
def entities(
    tenant_id: str = "nivu_demo",
    city: Optional[str] = None,
    x_username: Optional[str] = Header(default=None)
):
    actor = resolve_actor(x_username)
    scoped_tenant = effective_tenant_for_read(actor, tenant_id)
    return {
        "entities": list_entities(tenant_id=scoped_tenant, city=city)
    }


@app.get("/entities/{slug}")
def entity_details(
    slug: str,
    tenant_id: str = "nivu_demo",
    x_username: Optional[str] = Header(default=None)
):
    actor = resolve_actor(x_username)
    scoped_tenant = effective_tenant_for_read(actor, tenant_id)
    entity = get_entity(slug, tenant_id=scoped_tenant)
    if not entity:
        raise HTTPException(status_code=404, detail="Travel entity not found.")
    return {"entity": entity}