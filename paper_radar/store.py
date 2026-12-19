"""SQLite persistence + FTS5 retrieval index."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from .models import Paper, Score
from .utils import ensure_dir, log, now_iso

SCHEMA = """
CREATE TABLE IF NOT EXISTS papers (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    abstract TEXT,
    authors TEXT,
    categories TEXT,
    primary_category TEXT,
    published TEXT,
    updated TEXT,
    comment TEXT,
    journal_ref TEXT,
    doi TEXT,
    abs_url TEXT,
    pdf_url TEXT,
    hf_upvotes INTEGER DEFAULT 0,
    code_url TEXT,
    venue TEXT,
    fetched_at TEXT
);

CREATE TABLE IF NOT EXISTS scores (
    day TEXT NOT NULL,
    paper_id TEXT NOT NULL,
    rank INTEGER,
    final REAL,
    heuristic REAL,
    llm_score REAL,
    dims TEXT,
    llm_dims TEXT,
    tier TEXT,
    reasons TEXT,
    topics TEXT,
    keywords TEXT,
    one_liner TEXT,
    why TEXT,
    risks TEXT,
    model TEXT,
    prompt_version TEXT,
    created_at TEXT,
    PRIMARY KEY (day, paper_id)
);
CREATE INDEX IF NOT EXISTS idx_scores_day ON scores(day, rank);

CREATE TABLE IF NOT EXISTS summaries (
    paper_id TEXT NOT NULL,
    kind TEXT NOT NULL DEFAULT 'daily',
    content TEXT,
    model TEXT,
    created_at TEXT,
    PRIMARY KEY (paper_id, kind)
);

CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY,
    paper_id TEXT NOT NULL,
    section TEXT,
    ord INTEGER,
    text TEXT
);
CREATE INDEX IF NOT EXISTS idx_chunks_paper ON chunks(paper_id);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    paper_id UNINDEXED,
    section UNINDEXED,
    text,
    tokenize = 'unicode61 remove_diacritics 2'
);

CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    paper_id TEXT NOT NULL,
    day TEXT,
    rating TEXT,
    note TEXT,
    created_at TEXT
);

CREATE TABLE IF NOT EXISTS runs (
    day TEXT PRIMARY KEY,
    started_at TEXT,
    finished_at TEXT,
    status TEXT,
    meta TEXT
);

CREATE TABLE IF NOT EXISTS qa_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT,
    question TEXT,
    paper_id TEXT,
    answer TEXT,
    citations TEXT,
    mode TEXT
);
"""


class Store:
    def __init__(self, path: Any):
        self.path = Path(path)
        ensure_dir(self.path.parent)
        self.conn = sqlite3.connect(str(self.path), timeout=30)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.init_schema()

    # ------------------------------------------------------------------
    def init_schema(self) -> None:
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    def close(self) -> None:
        try:
            self.conn.commit()
            self.conn.close()
        except Exception:  # noqa: BLE001
            pass

    def __enter__(self) -> "Store":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # ------------------------------------------------------------- papers
    def upsert_papers(self, papers: Iterable[Paper]) -> int:
        rows = []
        stamp = now_iso()
        for p in papers:
            rows.append(
                (
                    p.id,
                    p.title,
                    p.abstract,
                    json.dumps(p.authors, ensure_ascii=False),
                    json.dumps(p.categories, ensure_ascii=False),
                    p.primary_category,
                    p.published,
                    p.updated,
                    p.comment,
                    p.journal_ref,
                    p.doi,
                    p.abs_url,
                    p.pdf_url,
                    int(p.hf_upvotes or 0),
                    p.code_url or "",
                    p.accepted_venue or "",
                    stamp,
                )
            )
        self.conn.executemany(
            """INSERT INTO papers (id,title,abstract,authors,categories,primary_category,published,updated,
                comment,journal_ref,doi,abs_url,pdf_url,hf_upvotes,code_url,venue,fetched_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(id) DO UPDATE SET
                 title=excluded.title, abstract=excluded.abstract, authors=excluded.authors,
                 categories=excluded.categories, primary_category=excluded.primary_category,
                 published=excluded.published, updated=excluded.updated, comment=excluded.comment,
                 journal_ref=excluded.journal_ref, doi=excluded.doi, abs_url=excluded.abs_url,
                 pdf_url=excluded.pdf_url, hf_upvotes=excluded.hf_upvotes, code_url=excluded.code_url,
                 venue=excluded.venue, fetched_at=excluded.fetched_at""",
            rows,
        )
        self.conn.commit()
        return len(rows)

    def get_paper(self, paper_id: str) -> Optional[Dict[str, Any]]:
        row = self.conn.execute("SELECT * FROM papers WHERE id = ?", (paper_id,)).fetchone()
        return self._paper_row(row) if row else None

    def get_papers(self, ids: Iterable[str]) -> Dict[str, Dict[str, Any]]:
        ids = list(ids)
        if not ids:
            return {}
        placeholders = ",".join("?" for _ in ids)
        rows = self.conn.execute(f"SELECT * FROM papers WHERE id IN ({placeholders})", ids).fetchall()
        return {row["id"]: self._paper_row(row) for row in rows}

    @staticmethod
    def _paper_row(row: sqlite3.Row) -> Dict[str, Any]:
        data = dict(row)
        for key in ("authors", "categories"):
            try:
                data[key] = json.loads(data.get(key) or "[]")
            except ValueError:
                data[key] = []
        return data

    # ------------------------------------------------------------- scores
    def save_scores(self, day: str, scored: List[Any]) -> None:
        stamp = now_iso()
        rows = []
        for item in scored:
            s: Score = item.score
            rows.append(
                (
                    day,
                    s.paper_id,
                    s.rank,
                    s.final,
                    s.heuristic,
                    s.llm_score,
                    json.dumps(s.dims, ensure_ascii=False),
                    json.dumps(s.llm_dims, ensure_ascii=False),
                    s.tier,
                    json.dumps(s.reasons, ensure_ascii=False),
                    json.dumps(s.matched_topics, ensure_ascii=False),
                    json.dumps(s.matched_keywords, ensure_ascii=False),
                    s.one_liner,
                    s.why,
                    s.risks,
                    s.model,
                    s.prompt_version,
                    stamp,
                )
            )
        self.conn.executemany(
            """INSERT INTO scores (day,paper_id,rank,final,heuristic,llm_score,dims,llm_dims,tier,reasons,
                topics,keywords,one_liner,why,risks,model,prompt_version,created_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(day,paper_id) DO UPDATE SET
                 rank=excluded.rank, final=excluded.final, heuristic=excluded.heuristic,
                 llm_score=excluded.llm_score, dims=excluded.dims, llm_dims=excluded.llm_dims,
                 tier=excluded.tier, reasons=excluded.reasons, topics=excluded.topics,
                 keywords=excluded.keywords, one_liner=excluded.one_liner, why=excluded.why,
                 risks=excluded.risks, model=excluded.model, prompt_version=excluded.prompt_version,
                 created_at=excluded.created_at""",
            rows,
        )
        self.conn.commit()

    def get_day_scores(self, day: str) -> List[Dict[str, Any]]:
        rows = self.conn.execute(
            """SELECT s.*, p.title, p.authors, p.categories, p.abstract, p.abs_url, p.pdf_url,
                      p.primary_category, p.published, p.comment, p.code_url AS paper_code_url, p.venue
               FROM scores s JOIN papers p ON p.id = s.paper_id
               WHERE s.day = ? ORDER BY s.rank ASC""",
            (day,),
        ).fetchall()
        out = []
        for row in rows:
            data = dict(row)
            for key in ("dims", "llm_dims", "reasons", "topics", "keywords"):
                try:
                    data[key] = json.loads(data.get(key) or "{}" if key in ("dims", "llm_dims") else data.get(key) or "[]")
                except ValueError:
                    data[key] = {} if key in ("dims", "llm_dims") else []
            try:
                data["authors"] = json.loads(data.get("authors") or "[]")
                data["categories"] = json.loads(data.get("categories") or "[]")
            except ValueError:
                data["authors"] = []
                data["categories"] = []
            out.append(data)
        return out

    # ---------------------------------------------------------- summaries
    def save_summary(self, paper_id: str, content: str, model: str = "", kind: str = "daily") -> None:
        self.conn.execute(
            """INSERT INTO summaries (paper_id,kind,content,model,created_at) VALUES (?,?,?,?,?)
               ON CONFLICT(paper_id,kind) DO UPDATE SET content=excluded.content,
                 model=excluded.model, created_at=excluded.created_at""",
            (paper_id, kind, content, model, now_iso()),
        )
        self.conn.commit()

    def get_summary(self, paper_id: str, kind: str = "daily") -> Optional[str]:
        row = self.conn.execute(
            "SELECT content FROM summaries WHERE paper_id=? AND kind=?", (paper_id, kind)
        ).fetchone()
        return row["content"] if row else None

    # -------------------------------------------------------------- chunks
    def save_chunks(self, paper_id: str, chunks: List[Dict[str, str]]) -> int:
        self.conn.execute("DELETE FROM chunks WHERE paper_id=?", (paper_id,))
        self.conn.execute("DELETE FROM chunks_fts WHERE paper_id=?", (paper_id,))
        rows = []
        for idx, chunk in enumerate(chunks):
            rows.append((paper_id, chunk.get("section") or "Body", idx, chunk.get("text") or ""))
        self.conn.executemany(
            "INSERT INTO chunks (paper_id,section,ord,text) VALUES (?,?,?,?)", rows
        )
        # keep FTS rowids in sync with chunks ids
        rows_with_id = self.conn.execute(
            "SELECT id, paper_id, section, text FROM chunks WHERE paper_id=?", (paper_id,)
        ).fetchall()
        self.conn.executemany(
            "INSERT INTO chunks_fts (rowid,paper_id,section,text) VALUES (?,?,?,?)",
            [(r["id"], r["paper_id"], r["section"], r["text"]) for r in rows_with_id],
        )
        self.conn.commit()
        return len(rows)

    def has_chunks(self, paper_id: str) -> bool:
        row = self.conn.execute("SELECT 1 FROM chunks WHERE paper_id=? LIMIT 1", (paper_id,)).fetchone()
        return row is not None

    def search_chunks(
        self,
        terms: List[str],
        limit: int = 12,
        paper_id: Optional[str] = None,
        days: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        terms = [t for t in dict.fromkeys(terms) if t and len(t) > 1][:16]
        if not terms:
            return []
        match = " OR ".join('"' + t.replace('"', "") + '"' for t in terms)
        sql = """SELECT f.rowid AS rid, f.paper_id, f.section, f.text, bm25(chunks_fts) AS bm
                 FROM chunks_fts f WHERE chunks_fts MATCH ?"""
        params: List[Any] = [match]
        if paper_id:
            sql += " AND f.paper_id = ?"
            params.append(paper_id)
        sql += " ORDER BY bm LIMIT ?"
        params.append(int(limit) * 3)
        try:
            rows = self.conn.execute(sql, params).fetchall()
        except sqlite3.OperationalError as exc:
            log(f"FTS 查询失败，退回 LIKE：{exc}")
            like = "%" + terms[0] + "%"
            sql2 = "SELECT rowid AS rid, paper_id, section, text, 0 AS bm FROM chunks WHERE text LIKE ?"
            params2: List[Any] = [like]
            if paper_id:
                sql2 += " AND paper_id = ?"
                params2.append(paper_id)
            sql2 += " LIMIT ?"
            params2.append(int(limit) * 3)
            rows = self.conn.execute(sql2, params2).fetchall()

        out = []
        for row in rows:
            out.append(
                {
                    "chunk_id": row["rid"],
                    "paper_id": row["paper_id"],
                    "section": row["section"],
                    "text": row["text"],
                    "score": float(-row["bm"]) if row["bm"] else 0.0,
                }
            )
        return out

    # ------------------------------------------------------------ feedback
    def add_feedback(self, paper_id: str, rating: str, note: str = "", day: str = "") -> None:
        self.conn.execute(
            "INSERT INTO feedback (paper_id,day,rating,note,created_at) VALUES (?,?,?,?,?)",
            (paper_id, day, rating, note, now_iso()),
        )
        self.conn.commit()

    def feedback_counts(self) -> Dict[str, Dict[str, int]]:
        rows = self.conn.execute(
            "SELECT paper_id, SUM(rating='up') AS up, SUM(rating='down') AS down FROM feedback GROUP BY paper_id"
        ).fetchall()
        return {r["paper_id"]: {"up": int(r["up"] or 0), "down": int(r["down"] or 0)} for r in rows}

    # ---------------------------------------------------------------- runs
    def start_run(self, day: str, meta: Dict[str, Any]) -> None:
        self.conn.execute(
            """INSERT INTO runs (day,started_at,status,meta) VALUES (?,?,?,?)
               ON CONFLICT(day) DO UPDATE SET started_at=excluded.started_at, status=excluded.status, meta=excluded.meta""",
            (day, now_iso(), "running", json.dumps(meta, ensure_ascii=False)),
        )
        self.conn.commit()

    def finish_run(self, day: str, status: str, meta: Dict[str, Any]) -> None:
        self.conn.execute(
            "UPDATE runs SET finished_at=?, status=?, meta=? WHERE day=?",
            (now_iso(), status, json.dumps(meta, ensure_ascii=False), day),
        )
        self.conn.commit()

    def log_qa(self, question: str, answer: str, citations: List[Dict[str, Any]], mode: str, paper_id: str = "") -> None:
        self.conn.execute(
            "INSERT INTO qa_log (created_at,question,paper_id,answer,citations,mode) VALUES (?,?,?,?,?,?)",
            (now_iso(), question, paper_id, answer, json.dumps(citations, ensure_ascii=False), mode),
        )
        self.conn.commit()

    def stats(self) -> Dict[str, Any]:
        def scalar(sql: str, params: Tuple[Any, ...] = ()) -> int:
            row = self.conn.execute(sql, params).fetchone()
            return int(row[0] or 0) if row else 0

        return {
            "papers": scalar("SELECT COUNT(*) FROM papers"),
            "days": scalar("SELECT COUNT(DISTINCT day) FROM scores"),
            "scored": scalar("SELECT COUNT(*) FROM scores"),
            "chunks": scalar("SELECT COUNT(*) FROM chunks"),
            "summaries": scalar("SELECT COUNT(*) FROM summaries"),
            "feedback": scalar("SELECT COUNT(*) FROM feedback"),
            "latest_day": (self.conn.execute("SELECT MAX(day) FROM scores").fetchone() or [None])[0],
        }
