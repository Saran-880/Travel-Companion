import os
import re
import hashlib
from pathlib import Path
from datetime import datetime
from typing import Optional, List

from zoneinfo import ZoneInfo
from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_community.document_loaders import CSVLoader
from langchain_community.retrievers import BM25Retriever
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq

try:
    from langchain.retrievers import EnsembleRetriever
except ImportError:
    from langchain_classic.retrievers import EnsembleRetriever

from db import init_db, list_entities, list_events


BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR.parent / ".env", override=False)
load_dotenv(BASE_DIR / ".env", override=False)

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

TRAVEL_CSV = BASE_DIR / "nivu_travel_data.csv"
EVENTS_CSV = BASE_DIR / "nivu_events.csv"

CHROMA_DIR = str(BASE_DIR / "nivu_chroma_db")
COLLECTION_NAME = "nivu_travel_rag"

GROQ_MODELS = [
    "openai/gpt-oss-120b",
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
]



embedding_model = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)

vector_store = Chroma(
    collection_name=COLLECTION_NAME,
    embedding_function=embedding_model,
    persist_directory=CHROMA_DIR
)


_chunks_cache: List[Document] = []
_indexed: bool = False



def get_current_date() -> str:
    try:
        india_timezone = ZoneInfo("Asia/Kolkata")
        current_time = datetime.now(india_timezone)
    except Exception:
        current_time = datetime.now()
    return current_time.strftime("%A, %d %B %Y")



def load_documents() -> List[Document]:
    documents: List[Document] = []

    csv_files = [
        (TRAVEL_CSV, "travel"),
        (EVENTS_CSV, "event")
    ]

    for csv_path, source_type in csv_files:
        if not csv_path.exists():
            continue

        loader = CSVLoader(file_path=str(csv_path), encoding="utf-8")
        loaded_docs = loader.load()

        for doc in loaded_docs:
            tenant_match = re.search(r"tenant_id:\s*([^\s,]+)", doc.page_content, flags=re.IGNORECASE)
            tenant_id = tenant_match.group(1).strip() if tenant_match else "nivu_demo"
            doc.metadata["source_type"] = source_type
            doc.metadata["tenant_id"] = tenant_id

            if source_type == "event":
                match = re.search(r"event_id:\s*([^\s,]+)", doc.page_content, flags=re.IGNORECASE)
                if match:
                    doc.metadata["event_id"] = match.group(1).strip()

        documents.extend(loaded_docs)

    try:
        init_db()
        for ent in list_entities(tenant_id="all"):
            content = (
                f"tenant_id: {ent.get('tenant_id', 'nivu_demo')}, "
                f"slug: {ent.get('slug', '')}, "
                f"name: {ent.get('name', '')}, "
                f"category: {ent.get('category', '')}, "
                f"city: {ent.get('city', '')}, "
                f"state: {ent.get('state', '')}, "
                f"neighborhood: {ent.get('neighborhood', '')}, "
                f"price_tier: {ent.get('price_tier', '')}, "
                f"highlights: {ent.get('highlights', '')}, "
                f"practical_info: {ent.get('practical_info', '')}, "
                f"description: {ent.get('description', '')}"
            )
            documents.append(Document(
                page_content=content,
                metadata={
                    "source_type": "travel",
                    "tenant_id": ent.get("tenant_id", "nivu_demo"),
                    "slug": ent.get("slug", "")
                }
            ))

        for evt in list_events(tenant_id="all"):
            content = (
                f"tenant_id: {evt.get('tenant_id', 'nivu_demo')}, "
                f"event_id: {evt.get('event_id', '')}, "
                f"event_name: {evt.get('event_name', '')}, "
                f"event_category: {evt.get('event_category', '')}, "
                f"city: {evt.get('city', '')}, "
                f"venue: {evt.get('venue', '')}, "
                f"address: {evt.get('address', '')}, "
                f"start_date: {evt.get('start_date', '')}, "
                f"end_date: {evt.get('end_date', '')}, "
                f"start_time: {evt.get('start_time', '')}, "
                f"end_time: {evt.get('end_time', '')}, "
                f"ticket_price: {evt.get('ticket_price', '')}, "
                f"status: {evt.get('status', 'upcoming')}, "
                f"description: {evt.get('description', '')}, "
                f"highlights: {evt.get('highlights', '')}"
            )
            documents.append(Document(
                page_content=content,
                metadata={
                    "source_type": "event",
                    "tenant_id": evt.get("tenant_id", "nivu_demo"),
                    "event_id": evt.get("event_id", "")
                }
            ))
    except Exception as exc:
        print(f"DB document load warning: {exc}")

    return documents


# =========================================================
# SPLIT, DETERMINISTIC SYNC & TENANT-SCOPED RETRIEVAL
# =========================================================

def split_documents(documents: List[Document]) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )
    return splitter.split_documents(documents)


def _chunk_id(chunk: Document) -> str:
    """Single canonical identity key used for both deduplication and Chroma IDs."""
    canonical = (
        f"{chunk.metadata.get('tenant_id', 'nivu_demo')}|"
        f"{chunk.metadata.get('source_type', '')}|"
        f"{chunk.page_content}"
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def sync_vector_store(chunks: List[Document]):
    """
    Keep ChromaDB strictly synchronized with current chunks:
    1. Deduplicate incoming chunks by canonical ID.
    2. Delete stale IDs no longer present in source data.
    3. Add only missing chunks.
    """
    unique_by_id = {}
    for chunk in chunks:
        cid = _chunk_id(chunk)
        if cid not in unique_by_id:
            unique_by_id[cid] = chunk

    existing = vector_store.get(include=[])
    existing_ids = set(existing.get("ids") or [])
    valid_ids = set(unique_by_id.keys())

    stale_ids = list(existing_ids - valid_ids)
    if stale_ids:
        vector_store.delete(ids=stale_ids)
        print(f"Removed {len(stale_ids)} stale chunks from ChromaDB.")

    new_ids = [cid for cid in unique_by_id if cid not in existing_ids]
    if new_ids:
        new_docs = [unique_by_id[cid] for cid in new_ids]
        vector_store.add_documents(documents=new_docs, ids=new_ids)
        print(f"Indexed {len(new_ids)} new chunks.")
    elif not stale_ids:
        print("ChromaDB is already up to date.")


def initialize_rag():
    global _chunks_cache, _indexed

    if _indexed and _chunks_cache:
        return

    documents = load_documents()
    if not documents:
        raise ValueError("No documents found. Check CSV files or SQLite database.")

    chunks = split_documents(documents)
    if not chunks:
        raise ValueError("No chunks generated from source documents.")

    _chunks_cache = chunks
    sync_vector_store(chunks)
    _indexed = True


def reload_csv_to_chroma() -> int:
    global _chunks_cache, _indexed

    documents = load_documents()
    chunks = split_documents(documents)
    if not chunks:
        raise ValueError("No documents available for indexing.")

    sync_vector_store(chunks)
    _chunks_cache = chunks
    _indexed = True
    return len(chunks)


def resolve_authorized_scope(tenant_id: Optional[str], role: Optional[str]) -> str:
    """Only verified super_admin actors may query across all tenants."""
    if role == "super_admin":
        return tenant_id or "all"
    if not tenant_id or tenant_id == "all":
        return "nivu_demo"
    return tenant_id


def retrieve_scoped_docs(query: str, tenant_id: str) -> List[Document]:
    """Strictly isolate retrieval to tenant_id (or global only if tenant_id == 'all')."""
    initialize_rag()

    is_global = tenant_id == "all"
    scoped_chunks = (
        _chunks_cache
        if is_global
        else [c for c in _chunks_cache if c.metadata.get("tenant_id") == tenant_id]
    )

    if not scoped_chunks:
        return []

    k = min(6, len(scoped_chunks))
    bm25_retriever = BM25Retriever.from_documents(scoped_chunks)
    bm25_retriever.k = k

    search_kwargs = {"k": k, "lambda_mult": 0.7}
    if not is_global:
        search_kwargs["filter"] = {"tenant_id": tenant_id}

    chroma_retriever = vector_store.as_retriever(
        search_type="mmr",
        search_kwargs=search_kwargs
    )

    ensemble = EnsembleRetriever(
        retrievers=[bm25_retriever, chroma_retriever],
        weights=[0.4, 0.6]
    )

    docs = ensemble.invoke(query)

    if is_global:
        return docs

    return [doc for doc in docs if doc.metadata.get("tenant_id") == tenant_id]


def invoke_groq_with_fallback(prompt: str) -> str:
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is not configured.")

    last_error = None
    for model_name in GROQ_MODELS:
        try:
            llm = ChatGroq(
                model=model_name,
                groq_api_key=GROQ_API_KEY,
                temperature=0.2
            )
            response = llm.invoke(prompt)
            content = response.content
            if isinstance(content, list):
                content = "\n".join(
                    str(part.get("text", "")) if isinstance(part, dict) else str(part)
                    for part in content
                )
            text = str(content).strip()
            if text:
                return text
        except Exception as exc:
            last_error = exc
            continue

    raise RuntimeError(f"All Groq models failed: {last_error}")


# =========================================================
# CLEAN TEXT FOR TTS & LANGUAGES
# =========================================================

def clean_for_tts(text: str) -> str:
    if not text:
        return ""

    cleaned = str(text)
    cleaned = re.sub(r"\[([^\]]*)\]\(/nivu/events/[^)]+\)", r"\1", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\[See Details:\s*/events/[^]]+\]", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\[See Details\]", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"<[^>]+>", "", cleaned)
    cleaned = re.sub(r"[*_`#]", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


LANGUAGE_NAMES = {
    "en-US": "English (United States)",
    "en-GB": "English (United Kingdom)",
    "es-419": "Spanish (Latin America / US)",
    "es-ES": "Spanish (Spain)",
    "fr-FR": "French (France)",
    "fr-CA": "French (Canada)",
    "it-IT": "Italian",
    "pt-BR": "Portuguese (Brazil)",
    "pt-PT": "Portuguese (Portugal)",
    "nl-NL": "Dutch",
    "hi-IN": "Hindi",
    "te-IN": "Telugu",
}



def ask_nivu(
    query: str,
    language: str = "en-US",
    tenant_id: Optional[str] = None,
    role: Optional[str] = None
) -> str:
    if not query or not str(query).strip():
        return "Please enter a question so I can help you."

    response_language = LANGUAGE_NAMES.get(language, "English (United States)")
    current_date = get_current_date()

    effective_scope = resolve_authorized_scope(tenant_id, role)
    retrieved_docs = retrieve_scoped_docs(query, tenant_id=effective_scope)

    if not retrieved_docs:
        return "I couldn't find sufficient information in your workspace's travel data."

    context = "\n\n".join(doc.page_content for doc in retrieved_docs)

    prompt = f"""
You are NiVU, an AI Travel Companion for India.
You help users discover travel destinations, hotels, restaurants, attractions, and events.

CURRENT DATE: {current_date}
CURRENT TIMEZONE: Asia/Kolkata (Indian Standard Time)
TENANT SCOPE: {effective_scope}

RULES:
1. Rely strictly on RETRIEVED CONTEXT for travel places, events, dates, timings, prices, and locations. Do not invent facts or slugs/IDs.
2. Always respond in {response_language}, preserving official place, event, and city names.
3. Use clear headings and bullet points; NEVER output raw HTML tags or HTML attributes.
4. When mentioning a travel entity with a known slug, append: [See Details](/nivu/entities/ENTITY_SLUG)
5. When mentioning an event with a known event_id, append: [See Details](/nivu/events/EVENT_ID)

RETRIEVED CONTEXT:
{context}

USER QUESTION:
{query}

ANSWER:
"""
    return invoke_groq_with_fallback(prompt)


if __name__ == "__main__":
    initialize_rag()
    print(ask_nivu("What events are happening in Hyderabad?", language="en-US", tenant_id="nivu_demo"))
