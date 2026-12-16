"""Persistent SQLite storage for multi-project workspaces, documents, analyses, and chat history."""

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sqlite3
from typing import Any, Dict, Iterator, List, Optional
import uuid

from app.core.config import PROJECT_ROOT

DB_PATH = PROJECT_ROOT / "data" / "platform.db"


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def make_project_id(name: str) -> str:
    """Generate a URL-safe, unique project identifier from a project name."""
    slug = re.sub(r"[^a-z0-9]+", "-", name.strip().lower()).strip("-")[:24] or "project"
    return f"{slug}-{uuid.uuid4().hex[:6]}"


def make_doc_id() -> str:
    """Generate a unique document identifier."""
    return f"doc_{uuid.uuid4().hex[:12]}"


class PlatformDatabase:
    """Thread-safe SQLite repository for projects, documents, analyses, and chat messages."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = Path(db_path or DB_PATH)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS projects (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    stored_path TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    file_size INTEGER NOT NULL DEFAULT 0,
                    extracted_chars INTEGER NOT NULL DEFAULT 0,
                    chunks_count INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'indexed',
                    verified INTEGER NOT NULL DEFAULT 1,
                    content_hash TEXT NOT NULL DEFAULT '',
                    error_message TEXT NOT NULL DEFAULT '',
                    uploaded_at TEXT NOT NULL,
                    FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS analyses (
                    project_id TEXT PRIMARY KEY,
                    dossier_json TEXT NOT NULL,
                    health_score INTEGER NOT NULL DEFAULT 100,
                    health_label TEXT NOT NULL DEFAULT 'Healthy',
                    analyzed_at TEXT NOT NULL,
                    FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS chat_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    project_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    sources_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS generated_docs (
                    project_id TEXT PRIMARY KEY,
                    doc_json TEXT NOT NULL,
                    generated_at TEXT NOT NULL,
                    FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS health_reports (
                    project_id TEXT PRIMARY KEY,
                    health_json TEXT NOT NULL,
                    overall_score INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'At Risk',
                    calculated_at TEXT NOT NULL,
                    FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
                );
                """
            )
            # Safe migration for existing platform.db files created before `verified` column
            cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(documents)").fetchall()
            }
            if "verified" not in cols:
                conn.execute(
                    "ALTER TABLE documents ADD COLUMN verified INTEGER NOT NULL DEFAULT 1"
                )
            if "content_hash" not in cols:
                conn.execute(
                    "ALTER TABLE documents ADD COLUMN content_hash TEXT NOT NULL DEFAULT ''"
                )

    # ---------------------------------------------------------------- Projects
    def create_project(
        self, name: str, description: str = "", project_id: Optional[str] = None
    ) -> Dict[str, Any]:
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Project name cannot be empty.")
        pid = project_id or make_project_id(clean_name)
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO projects (id, name, description, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (pid, clean_name, description.strip(), now, now),
            )
        return self.get_project(pid)  # type: ignore[return-value]

    def ensure_project(self, project_id: str, name: str, description: str = "") -> Dict[str, Any]:
        existing = self.get_project(project_id)
        if existing:
            return existing
        return self.create_project(name=name, description=description, project_id=project_id)

    def get_project(self, project_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT p.*,
                       (SELECT COUNT(*) FROM documents d WHERE d.project_id = p.id) AS document_count,
                       (SELECT COALESCE(SUM(d.chunks_count), 0) FROM documents d WHERE d.project_id = p.id AND d.status = 'indexed') AS total_chunks,
                       a.health_score,
                       a.health_label,
                       a.analyzed_at
                FROM projects p
                LEFT JOIN analyses a ON a.project_id = p.id
                WHERE p.id = ?
                """,
                (project_id,),
            ).fetchone()
            return dict(row) if row else None

    def list_projects(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT p.*,
                       (SELECT COUNT(*) FROM documents d WHERE d.project_id = p.id) AS document_count,
                       (SELECT COALESCE(SUM(d.chunks_count), 0) FROM documents d WHERE d.project_id = p.id AND d.status = 'indexed') AS total_chunks,
                       a.health_score,
                       a.health_label,
                       a.analyzed_at
                FROM projects p
                LEFT JOIN analyses a ON a.project_id = p.id
                ORDER BY p.created_at DESC
                """
            ).fetchall()
            return [dict(r) for r in rows]

    def delete_project(self, project_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM projects WHERE id = ?", (project_id,))
            return cur.rowcount > 0

    def touch_project(self, project_id: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE projects SET updated_at = ? WHERE id = ?",
                (utc_now_iso(), project_id),
            )

    # --------------------------------------------------------------- Documents
    def add_document(
        self,
        project_id: str,
        filename: str,
        stored_path: str,
        file_type: str,
        file_size: int,
        extracted_chars: int,
        chunks_count: int,
        status: str = "indexed",
        verified: bool = True,
        content_hash: str = "",
        error_message: str = "",
        doc_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        did = doc_id or make_doc_id()
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    id, project_id, filename, stored_path, file_type, file_size,
                    extracted_chars, chunks_count, status, verified, content_hash, error_message, uploaded_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    did,
                    project_id,
                    filename,
                    stored_path,
                    file_type,
                    file_size,
                    extracted_chars,
                    chunks_count,
                    status,
                    1 if verified else 0,
                    content_hash,
                    error_message,
                    now,
                ),
            )
            conn.execute("UPDATE projects SET updated_at = ? WHERE id = ?", (now, project_id))
        return self.get_document(did)  # type: ignore[return-value]

    def find_duplicate_document(
        self, project_id: str, filename: str, content_hash: str
    ) -> Optional[Dict[str, Any]]:
        """Return an existing indexed document in this project with matching content hash or identical filename/hash."""
        if not content_hash:
            return None
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM documents
                WHERE project_id = ? AND status = 'indexed' AND content_hash = ?
                LIMIT 1
                """,
                (project_id, content_hash),
            ).fetchone()
            return dict(row) if row else None

    def get_document(self, doc_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
            return dict(row) if row else None

    def list_documents(self, project_id: str) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM documents
                WHERE project_id = ?
                ORDER BY uploaded_at DESC, filename ASC
                """,
                (project_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def delete_document(self, project_id: str, doc_id: str) -> Optional[Dict[str, Any]]:
        doc = self.get_document(doc_id)
        if not doc or doc["project_id"] != project_id:
            return None
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM documents WHERE id = ? AND project_id = ?",
                (doc_id, project_id),
            )
            conn.execute(
                "UPDATE projects SET updated_at = ? WHERE id = ?",
                (utc_now_iso(), project_id),
            )
        return doc

    # ---------------------------------------------------------------- Analyses
    def save_analysis(
        self,
        project_id: str,
        dossier: Dict[str, Any],
        health_score: int,
        health_label: str,
    ) -> Dict[str, Any]:
        now = utc_now_iso()
        serialized = json.dumps(dossier)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO analyses (project_id, dossier_json, health_score, health_label, analyzed_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(project_id) DO UPDATE SET
                    dossier_json = excluded.dossier_json,
                    health_score = excluded.health_score,
                    health_label = excluded.health_label,
                    analyzed_at = excluded.analyzed_at
                """,
                (project_id, serialized, health_score, health_label, now),
            )
            conn.execute("UPDATE projects SET updated_at = ? WHERE id = ?", (now, project_id))
        return {
            "project_id": project_id,
            "dossier": dossier,
            "health_score": health_score,
            "health_label": health_label,
            "analyzed_at": now,
        }

    def get_analysis(self, project_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM analyses WHERE project_id = ?", (project_id,)
            ).fetchone()
            if not row:
                return None
            return {
                "project_id": row["project_id"],
                "dossier": json.loads(row["dossier_json"]),
                "health_score": row["health_score"],
                "health_label": row["health_label"],
                "analyzed_at": row["analyzed_at"],
            }

    # ----------------------------------------------------------- Chat Messages
    def add_chat_message(
        self,
        project_id: str,
        role: str,
        content: str,
        sources: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        now = utc_now_iso()
        src_json = json.dumps(sources or [])
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO chat_messages (project_id, role, content, sources_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (project_id, role, content, src_json, now),
            )
            msg_id = cur.lastrowid
        return {
            "id": msg_id,
            "project_id": project_id,
            "role": role,
            "content": content,
            "sources": sources or [],
            "created_at": now,
        }

    def list_chat_messages(self, project_id: str, limit: int = 100) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM chat_messages
                WHERE project_id = ?
                ORDER BY id ASC
                LIMIT ?
                """,
                (project_id, limit),
            ).fetchall()
            return [
                {
                    "id": r["id"],
                    "project_id": r["project_id"],
                    "role": r["role"],
                    "content": r["content"],
                    "sources": json.loads(r["sources_json"] or "[]"),
                    "created_at": r["created_at"],
                }
                for r in rows
            ]

    def clear_chat_messages(self, project_id: str) -> int:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM chat_messages WHERE project_id = ?", (project_id,))
            return cur.rowcount

    # -------------------------------------------------- Generated Documentation
    def save_documentation(self, project_id: str, documentation: Dict[str, Any]) -> Dict[str, Any]:
        now = utc_now_iso()
        serialized = json.dumps(documentation)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO generated_docs (project_id, doc_json, generated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(project_id) DO UPDATE SET
                    doc_json = excluded.doc_json,
                    generated_at = excluded.generated_at
                """,
                (project_id, serialized, now),
            )
            conn.execute("UPDATE projects SET updated_at = ? WHERE id = ?", (now, project_id))
        return {
            "project_id": project_id,
            "generated_at": now,
            "documentation": documentation,
        }

    def get_documentation(self, project_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM generated_docs WHERE project_id = ?", (project_id,)
            ).fetchone()
            if not row:
                return None
            return {
                "project_id": row["project_id"],
                "generated_at": row["generated_at"],
                "documentation": json.loads(row["doc_json"]),
            }

    # --------------------------------------------------- Project Health Reports
    def save_health(
        self,
        project_id: str,
        health_report: Dict[str, Any],
        overall_score: int,
        status: str,
    ) -> Dict[str, Any]:
        now = utc_now_iso()
        serialized = json.dumps(health_report)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO health_reports (project_id, health_json, overall_score, status, calculated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(project_id) DO UPDATE SET
                    health_json = excluded.health_json,
                    overall_score = excluded.overall_score,
                    status = excluded.status,
                    calculated_at = excluded.calculated_at
                """,
                (project_id, serialized, overall_score, status, now),
            )
            conn.execute("UPDATE projects SET updated_at = ? WHERE id = ?", (now, project_id))
        return {
            "project_id": project_id,
            "overall_score": overall_score,
            "status": status,
            "calculated_at": now,
            "health": health_report,
        }

    def get_health(self, project_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM health_reports WHERE project_id = ?", (project_id,)
            ).fetchone()
            if not row:
                return None
            return {
                "project_id": row["project_id"],
                "overall_score": row["overall_score"],
                "status": row["status"],
                "calculated_at": row["calculated_at"],
                "health": json.loads(row["health_json"]),
            }
