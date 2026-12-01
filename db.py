import os
import re
import sqlite3
import hashlib

from pathlib import Path
from typing import Optional, List, Dict

import pandas as pd



BASE_DIR = Path(__file__).resolve().parent

DB_PATH = os.getenv(
    "NIVU_DB_PATH",
    str(BASE_DIR / "nivu.db")
)

TRAVEL_CSV = BASE_DIR / "nivu_travel_data.csv"
EVENTS_CSV = BASE_DIR / "nivu_events.csv"



def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(
        DB_PATH,
        check_same_thread=False
    )
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn



def hash_password(password: str) -> str:
    return hashlib.sha256(
        password.encode("utf-8")
    ).hexdigest()


def make_slug(name: str, city: Optional[str] = None) -> str:
    base = f"{name}-{city}" if city else name
    return re.sub(
        r"[^a-z0-9]+",
        "-",
        base.lower()
    ).strip("-")[:80]


def clean_value(value, default="") -> str:
    if pd.isna(value):
        return default
    return str(value).strip()



def init_db():
    conn = get_conn()
    cur = conn.cursor()

    cur.executescript(
        """
        CREATE TABLE IF NOT EXISTS tenants (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            region TEXT DEFAULT 'India',
            status TEXT DEFAULT 'active',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            role TEXT NOT NULL CHECK(
                role IN ('super_admin', 'admin', 'client')
            ),
            tenant_id TEXT NOT NULL,
            full_name TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (tenant_id)
                REFERENCES tenants(id)
        );

        CREATE TABLE IF NOT EXISTS entities (
            slug TEXT PRIMARY KEY,
            tenant_id TEXT NOT NULL,
            name TEXT NOT NULL,
            category TEXT NOT NULL,
            city TEXT NOT NULL,
            state TEXT,
            neighborhood TEXT,
            price_tier TEXT,
            highlights TEXT,
            practical_info TEXT,
            description TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (tenant_id)
                REFERENCES tenants(id)
        );

        CREATE TABLE IF NOT EXISTS events (
            event_id TEXT PRIMARY KEY,
            tenant_id TEXT NOT NULL,
            event_name TEXT NOT NULL,
            event_category TEXT,
            city TEXT NOT NULL,
            venue TEXT,
            address TEXT,
            start_date TEXT,
            end_date TEXT,
            start_time TEXT,
            end_time TEXT,
            description TEXT,
            highlights TEXT,
            ticket_price TEXT,
            booking_url TEXT,
            organizer TEXT,
            contact TEXT,
            status TEXT DEFAULT 'upcoming',
            source_url TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (tenant_id)
                REFERENCES tenants(id)
        );

        CREATE TABLE IF NOT EXISTS chat_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT,
            tenant_id TEXT,
            query TEXT,
            answer TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        CREATE INDEX IF NOT EXISTS idx_entities_tenant
        ON entities(tenant_id);

        CREATE INDEX IF NOT EXISTS idx_entities_city
        ON entities(city);

        CREATE INDEX IF NOT EXISTS idx_events_tenant
        ON events(tenant_id);

        CREATE INDEX IF NOT EXISTS idx_events_city
        ON events(city);

        CREATE INDEX IF NOT EXISTS idx_events_status
        ON events(status);

        CREATE INDEX IF NOT EXISTS idx_chat_logs_tenant
        ON chat_logs(tenant_id);
        """
    )

    tenants = [
        ("nivu_global", "NiVU Platform Global", "All India"),
        ("nivu_demo", "NiVU India Travel Demo", "Pan India"),
        ("telangana_tourism", "Telangana Tourism Board", "Telangana"),
    ]

    cur.executemany(
        """
        INSERT OR IGNORE INTO tenants
        (id, name, region)
        VALUES (?, ?, ?)
        """,
        tenants
    )

    demo_users = [
        (
            "superadmin",
            hash_password("1234"),
            "super_admin",
            "nivu_global",
            "Saran (Super Admin)"
        ),
        (
            "admin",
            hash_password("1234"),
            "admin",
            "nivu_demo",
            "Demo City Admin"
        ),
        (
            "client",
            hash_password("1234"),
            "client",
            "nivu_demo",
            "Traveller Client"
        ),
    ]

    cur.executemany(
        """
        INSERT OR IGNORE INTO users
        (username, password_hash, role, tenant_id, full_name)
        VALUES (?, ?, ?, ?, ?)
        """,
        demo_users
    )

    conn.commit()
    conn.close()
    print("NiVU database initialized successfully.")



def authenticate_user(username: str, password: str) -> Optional[Dict]:
    conn = get_conn()
    try:
        row = conn.execute(
            """
            SELECT id, username, role, tenant_id, full_name
            FROM users
            WHERE username = ? AND password_hash = ?
            """,
            (username.strip(), hash_password(password))
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def get_user_by_username(username: Optional[str]) -> Optional[Dict]:
    if not username:
        return None
    conn = get_conn()
    try:
        row = conn.execute(
            """
            SELECT id, username, role, tenant_id, full_name
            FROM users
            WHERE username = ?
            """,
            (username.strip(),)
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def list_tenants() -> List[Dict]:
    conn = get_conn()
    try:
        rows = conn.execute(
            "SELECT id, name, region, status, created_at FROM tenants ORDER BY name"
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def create_tenant(tenant_id: str, name: str, region: str = "India") -> Dict:
    clean_id = re.sub(r"[^a-z0-9_]+", "_", tenant_id.strip().lower()).strip("_")
    if not clean_id or not name.strip():
        raise ValueError("Tenant ID and name are required.")
    conn = get_conn()
    try:
        conn.execute(
            """
            INSERT INTO tenants (id, name, region, status)
            VALUES (?, ?, ?, 'active')
            """,
            (clean_id, name.strip(), region.strip() or "India")
        )
        conn.commit()
        row = conn.execute(
            "SELECT id, name, region, status, created_at FROM tenants WHERE id = ?",
            (clean_id,)
        ).fetchone()
        return dict(row)
    finally:
        conn.close()


def create_user(
    username: str,
    password: str,
    role: str,
    tenant_id: str,
    full_name: str = ""
) -> Dict:
    clean_user = (username or "").strip()
    if not clean_user or not password:
        raise ValueError("Username and password are required.")
    if role not in ("super_admin", "admin", "client"):
        raise ValueError("Role must be super_admin, admin, or client.")

    conn = get_conn()
    try:
        tenant_exists = conn.execute(
            "SELECT 1 FROM tenants WHERE id = ?",
            (tenant_id,)
        ).fetchone()
        if not tenant_exists:
            raise ValueError(f"Tenant '{tenant_id}' does not exist.")

        conn.execute(
            """
            INSERT INTO users (username, password_hash, role, tenant_id, full_name)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                clean_user,
                hash_password(password),
                role,
                tenant_id,
                (full_name or clean_user).strip()
            )
        )
        conn.commit()
        row = conn.execute(
            "SELECT id, username, role, tenant_id, full_name, created_at FROM users WHERE username = ?",
            (clean_user,)
        ).fetchone()
        return dict(row)
    finally:
        conn.close()


def list_users(tenant_id: Optional[str] = None) -> List[Dict]:
    conn = get_conn()
    try:
        query = "SELECT id, username, role, tenant_id, full_name, created_at FROM users WHERE 1=1"
        params = []
        if tenant_id and tenant_id != "all":
            query += " AND tenant_id = ?"
            params.append(tenant_id)
        query += " ORDER BY id"
        rows = conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()



def upsert_entities_from_csv(
    csv_path: str = str(TRAVEL_CSV),
    tenant_id: str = "nivu_demo"
) -> int:
    if not os.path.exists(csv_path):
        print(f"Travel CSV not found: {csv_path}")
        return 0

    df = pd.read_csv(csv_path).fillna("")
    conn = get_conn()
    count = 0

    try:
        for _, row in df.iterrows():
            name = clean_value(row.get("name"))
            city = clean_value(row.get("city"))
            if not name or not city:
                continue

            row_tenant = clean_value(row.get("tenant_id"), tenant_id)
            slug = clean_value(row.get("slug")) or make_slug(name, city)

            conn.execute(
                """
                INSERT INTO entities (
                    slug, tenant_id, name, category, city, state,
                    neighborhood, price_tier, highlights, practical_info, description
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(slug) DO UPDATE SET
                    tenant_id = excluded.tenant_id,
                    name = excluded.name,
                    category = excluded.category,
                    city = excluded.city,
                    state = excluded.state,
                    neighborhood = excluded.neighborhood,
                    price_tier = excluded.price_tier,
                    highlights = excluded.highlights,
                    practical_info = excluded.practical_info,
                    description = excluded.description
                """,
                (
                    slug,
                    row_tenant,
                    name,
                    clean_value(row.get("category"), "general"),
                    city,
                    clean_value(row.get("state")),
                    clean_value(row.get("neighborhood")),
                    clean_value(row.get("price_tier")),
                    clean_value(row.get("highlights")),
                    clean_value(row.get("practical_info")),
                    clean_value(row.get("description"))
                )
            )
            count += 1

        conn.commit()
    finally:
        conn.close()

    return count


def create_entity(payload: Dict) -> Dict:
    name = (payload.get("name") or "").strip()
    city = (payload.get("city") or "").strip()
    tenant_id = (payload.get("tenant_id") or "nivu_demo").strip()
    if not name or not city:
        raise ValueError("Entity name and city are required.")

    slug = (payload.get("slug") or "").strip() or make_slug(name, city)
    conn = get_conn()
    try:
        conn.execute(
            """
            INSERT INTO entities (
                slug, tenant_id, name, category, city, state,
                neighborhood, price_tier, highlights, practical_info, description
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(slug) DO UPDATE SET
                tenant_id = excluded.tenant_id,
                name = excluded.name,
                category = excluded.category,
                city = excluded.city,
                state = excluded.state,
                neighborhood = excluded.neighborhood,
                price_tier = excluded.price_tier,
                highlights = excluded.highlights,
                practical_info = excluded.practical_info,
                description = excluded.description
            """,
            (
                slug,
                tenant_id,
                name,
                (payload.get("category") or "attraction").strip(),
                city,
                (payload.get("state") or "").strip(),
                (payload.get("neighborhood") or "").strip(),
                (payload.get("price_tier") or "").strip(),
                (payload.get("highlights") or "").strip(),
                (payload.get("practical_info") or "").strip(),
                (payload.get("description") or "").strip(),
            )
        )
        conn.commit()
        row = conn.execute("SELECT * FROM entities WHERE slug = ?", (slug,)).fetchone()
        return dict(row)
    finally:
        conn.close()


def get_entity(
    slug: str,
    tenant_id: Optional[str] = None
) -> Optional[Dict]:
    conn = get_conn()
    try:
        query = "SELECT * FROM entities WHERE slug = ?"
        params = [slug]
        if tenant_id and tenant_id != "all":
            query += " AND tenant_id = ?"
            params.append(tenant_id)
        row = conn.execute(query, params).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def list_entities(
    tenant_id: Optional[str] = None,
    city: Optional[str] = None
) -> List[Dict]:
    conn = get_conn()
    try:
        query = "SELECT * FROM entities WHERE 1=1"
        params = []
        if tenant_id and tenant_id != "all":
            query += " AND tenant_id = ?"
            params.append(tenant_id)
        if city:
            query += " AND LOWER(city) = LOWER(?)"
            params.append(city.strip())
        query += " ORDER BY city, category, name"
        rows = conn.execute(query, params).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()



def upsert_events_from_csv(
    csv_path: str = str(EVENTS_CSV),
    tenant_id: str = "nivu_demo"
) -> int:
    if not os.path.exists(csv_path):
        print(f"Events CSV not found: {csv_path}")
        return 0

    df = pd.read_csv(csv_path).fillna("")
    conn = get_conn()
    count = 0

    try:
        for _, row in df.iterrows():
            event_name = clean_value(row.get("event_name"))
            city = clean_value(row.get("city"))
            if not event_name or not city:
                continue

            row_tenant = clean_value(row.get("tenant_id"), tenant_id)
            event_id = clean_value(row.get("event_id")) or make_slug(event_name, city)

            conn.execute(
                """
                INSERT INTO events (
                    event_id, tenant_id, event_name, event_category, city,
                    venue, address, start_date, end_date, start_time, end_time,
                    description, highlights, ticket_price, booking_url,
                    organizer, contact, status, source_url
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(event_id) DO UPDATE SET
                    tenant_id = excluded.tenant_id,
                    event_name = excluded.event_name,
                    event_category = excluded.event_category,
                    city = excluded.city,
                    venue = excluded.venue,
                    address = excluded.address,
                    start_date = excluded.start_date,
                    end_date = excluded.end_date,
                    start_time = excluded.start_time,
                    end_time = excluded.end_time,
                    description = excluded.description,
                    highlights = excluded.highlights,
                    ticket_price = excluded.ticket_price,
                    booking_url = excluded.booking_url,
                    organizer = excluded.organizer,
                    contact = excluded.contact,
                    status = excluded.status,
                    source_url = excluded.source_url
                """,
                (
                    event_id,
                    row_tenant,
                    event_name,
                    clean_value(row.get("event_category")),
                    city,
                    clean_value(row.get("venue")),
                    clean_value(row.get("address")),
                    clean_value(row.get("start_date")),
                    clean_value(row.get("end_date")),
                    clean_value(row.get("start_time")),
                    clean_value(row.get("end_time")),
                    clean_value(row.get("description")),
                    clean_value(row.get("highlights")),
                    clean_value(row.get("ticket_price")),
                    clean_value(row.get("booking_url")),
                    clean_value(row.get("organizer")),
                    clean_value(row.get("contact")),
                    clean_value(row.get("status"), "upcoming"),
                    clean_value(row.get("source_url"))
                )
            )
            count += 1

        conn.commit()
    finally:
        conn.close()

    return count


def create_event(payload: Dict) -> Dict:
    event_name = (payload.get("event_name") or "").strip()
    city = (payload.get("city") or "").strip()
    tenant_id = (payload.get("tenant_id") or "nivu_demo").strip()
    if not event_name or not city:
        raise ValueError("Event name and city are required.")

    event_id = (payload.get("event_id") or "").strip() or make_slug(event_name, city)
    conn = get_conn()
    try:
        conn.execute(
            """
            INSERT INTO events (
                event_id, tenant_id, event_name, event_category, city,
                venue, address, start_date, end_date, start_time, end_time,
                description, highlights, ticket_price, booking_url,
                organizer, contact, status, source_url
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(event_id) DO UPDATE SET
                tenant_id = excluded.tenant_id,
                event_name = excluded.event_name,
                event_category = excluded.event_category,
                city = excluded.city,
                venue = excluded.venue,
                address = excluded.address,
                start_date = excluded.start_date,
                end_date = excluded.end_date,
                start_time = excluded.start_time,
                end_time = excluded.end_time,
                description = excluded.description,
                highlights = excluded.highlights,
                ticket_price = excluded.ticket_price,
                booking_url = excluded.booking_url,
                organizer = excluded.organizer,
                contact = excluded.contact,
                status = excluded.status,
                source_url = excluded.source_url
            """,
            (
                event_id,
                tenant_id,
                event_name,
                (payload.get("event_category") or "festival").strip(),
                city,
                (payload.get("venue") or "").strip(),
                (payload.get("address") or "").strip(),
                (payload.get("start_date") or "").strip(),
                (payload.get("end_date") or "").strip(),
                (payload.get("start_time") or "").strip(),
                (payload.get("end_time") or "").strip(),
                (payload.get("description") or "").strip(),
                (payload.get("highlights") or "").strip(),
                (payload.get("ticket_price") or "").strip(),
                (payload.get("booking_url") or "").strip(),
                (payload.get("organizer") or "").strip(),
                (payload.get("contact") or "").strip(),
                (payload.get("status") or "upcoming").strip(),
                (payload.get("source_url") or "").strip(),
            )
        )
        conn.commit()
        row = conn.execute("SELECT * FROM events WHERE event_id = ?", (event_id,)).fetchone()
        return dict(row)
    finally:
        conn.close()


def get_event(
    event_id: str,
    tenant_id: Optional[str] = None
) -> Optional[Dict]:
    conn = get_conn()
    try:
        query = "SELECT * FROM events WHERE event_id = ?"
        params = [event_id]
        if tenant_id and tenant_id != "all":
            query += " AND tenant_id = ?"
            params.append(tenant_id)
        row = conn.execute(query, params).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def list_events(
    tenant_id: Optional[str] = None,
    city: Optional[str] = None,
    status: Optional[str] = None
) -> List[Dict]:
    conn = get_conn()
    try:
        query = "SELECT * FROM events WHERE 1=1"
        params = []
        if tenant_id and tenant_id != "all":
            query += " AND tenant_id = ?"
            params.append(tenant_id)
        if city:
            query += " AND LOWER(city) = LOWER(?)"
            params.append(city.strip())
        if status:
            query += " AND LOWER(status) = LOWER(?)"
            params.append(status.strip())
        query += " ORDER BY start_date, start_time"
        rows = conn.execute(query, params).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()



def save_chat(username: str, tenant_id: str, query: str, answer: str):
    conn = get_conn()
    try:
        conn.execute(
            """
            INSERT INTO chat_logs (username, tenant_id, query, answer)
            VALUES (?, ?, ?, ?)
            """,
            (username, tenant_id, query, answer)
        )
        conn.commit()
    finally:
        conn.close()


def list_chat_logs(tenant_id: Optional[str] = None, limit: int = 50) -> List[Dict]:
    conn = get_conn()
    try:
        query = "SELECT id, username, tenant_id, query, answer, created_at FROM chat_logs WHERE 1=1"
        params = []
        if tenant_id and tenant_id != "all":
            query += " AND tenant_id = ?"
            params.append(tenant_id)
        query += " ORDER BY id DESC LIMIT ?"
        params.append(limit)
        rows = conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


if __name__ == "__main__":
    init_db()
    loaded_entities = upsert_entities_from_csv(str(TRAVEL_CSV), tenant_id="nivu_demo")
    loaded_events = upsert_events_from_csv(str(EVENTS_CSV), tenant_id="nivu_demo")
    print(f"\nTravel entities loaded: {loaded_entities}")
    print(f"Events loaded: {loaded_events}")
