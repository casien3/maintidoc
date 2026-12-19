"""Local simulation. Only the trusted UI can issue approvals."""
import hashlib
import json
import secrets
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

from pydantic import BaseModel, Field

from .config import settings

EQUIPMENT = {
    "P-101": ["Inspection du joint effectuée", "Vibration signalée au dernier contrôle"],
    "M-202": ["Contrôle des connexions effectué", "Ventilation nettoyée"],
}


class Draft(BaseModel):
    equipment_id: str
    title: str = Field(min_length=1, max_length=120)
    description: str = Field(min_length=1, max_length=2000)


class Ticket(Draft):
    id: int
    status: str


def authorized(equipment_id: str, allowed: set[str]) -> None:
    if equipment_id not in allowed or equipment_id not in EQUIPMENT:
        raise PermissionError("Accès à cet équipement refusé")


@contextmanager
def database():
    path = Path(settings.data_dir) / "maintenance.sqlite3"
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        with conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS approvals (
                    digest TEXT PRIMARY KEY, actor TEXT, payload TEXT, expires INTEGER
                );
                CREATE TABLE IF NOT EXISTS tickets (
                    id INTEGER PRIMARY KEY, equipment TEXT, actor TEXT, payload TEXT,
                    UNIQUE(actor, payload)
                );
            """)
            yield conn
    finally:
        conn.close()


def payload(draft: Draft) -> str:
    return json.dumps(draft.model_dump(), ensure_ascii=False, sort_keys=True)


def digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def approve(draft: Draft, actor: str) -> str:
    token = secrets.token_urlsafe(32)
    with database() as conn:
        conn.execute(
            "INSERT INTO approvals VALUES (?, ?, ?, ?)",
            (digest(token), actor, payload(draft), int(time.time()) + 300),
        )
    return token


def create(draft: Draft, actor: str, token: str) -> dict:
    body = payload(draft)
    with database() as conn:
        conn.execute("BEGIN IMMEDIATE")
        approval = conn.execute(
            "SELECT actor, payload, expires FROM approvals WHERE digest = ?", (digest(token),)
        ).fetchone()
        if (
            approval is None or approval["actor"] != actor or approval["payload"] != body
            or approval["expires"] <= time.time()
        ):
            raise PermissionError("Approbation absente, expirée ou incompatible")
        conn.execute(
            "INSERT INTO tickets (equipment, actor, payload) VALUES (?, ?, ?) "
            "ON CONFLICT(actor, payload) DO NOTHING",
            (draft.equipment_id, actor, body),
        )
        ticket = conn.execute(
            "SELECT id FROM tickets WHERE actor = ? AND payload = ?", (actor, body)
        ).fetchone()
        return {"id": ticket["id"], **draft.model_dump(), "status": "open"}


def open_tickets(equipment_id: str) -> list[dict]:
    with database() as conn:
        rows = conn.execute(
            "SELECT id, payload FROM tickets WHERE equipment = ? ORDER BY id", (equipment_id,)
        ).fetchall()
    return [{"id": row["id"], **json.loads(row["payload"])} for row in rows]
