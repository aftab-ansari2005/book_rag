"""SQLite metadata and corpus storage for books, pages, sentences, chunks, and figures."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from src.config import settings

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS books (
    book_id     TEXT PRIMARY KEY,
    title       TEXT NOT NULL,
    author      TEXT DEFAULT '',
    edition     TEXT DEFAULT '',
    file_path   TEXT NOT NULL,
    sha256      TEXT NOT NULL,
    n_pages     INTEGER NOT NULL,
    is_scanned  INTEGER NOT NULL DEFAULT 0,
    created_at  TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS pages (
    book_id      TEXT NOT NULL,
    page_phys    INTEGER NOT NULL,
    page_printed TEXT,
    raw_text     TEXT NOT NULL,
    norm_text    TEXT NOT NULL,
    PRIMARY KEY (book_id, page_phys),
    FOREIGN KEY (book_id) REFERENCES books(book_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS sentences (
    sid          TEXT PRIMARY KEY,
    book_id      TEXT NOT NULL,
    page_phys    INTEGER NOT NULL,
    page_printed TEXT,
    sent_no      INTEGER NOT NULL,
    text_raw     TEXT NOT NULL,
    text_norm    TEXT NOT NULL,
    section      TEXT DEFAULT '',
    block_type   TEXT NOT NULL DEFAULT 'body',
    char_start   INTEGER NOT NULL,
    char_end     INTEGER NOT NULL,
    spans_pages  INTEGER NOT NULL DEFAULT 0,
    dehyphenated INTEGER NOT NULL DEFAULT 0,
    prev_sid     TEXT,
    next_sid     TEXT,
    FOREIGN KEY (book_id) REFERENCES books(book_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_sent_book_page ON sentences(book_id, page_phys);

CREATE TABLE IF NOT EXISTS chunks (
    cid          TEXT PRIMARY KEY,
    book_id      TEXT NOT NULL,
    page_start   INTEGER NOT NULL,
    page_end     INTEGER NOT NULL,
    section      TEXT DEFAULT '',
    text_norm    TEXT NOT NULL,
    sentence_ids TEXT NOT NULL,
    FOREIGN KEY (book_id) REFERENCES books(book_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_chunk_book ON chunks(book_id);

CREATE TABLE IF NOT EXISTS figures (
    fid          TEXT PRIMARY KEY,
    book_id      TEXT NOT NULL,
    page_phys    INTEGER NOT NULL,
    page_printed TEXT,
    bbox         TEXT NOT NULL,
    fig_label    TEXT,
    caption      TEXT,
    image_path   TEXT NOT NULL,
    section      TEXT DEFAULT '',
    kind         TEXT NOT NULL,
    vlm_desc     TEXT,
    FOREIGN KEY (book_id) REFERENCES books(book_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_fig_book_page ON figures(book_id, page_phys);

CREATE TABLE IF NOT EXISTS sentence_figure_links (
    sid       TEXT NOT NULL,
    fid       TEXT NOT NULL,
    link_type TEXT NOT NULL,
    PRIMARY KEY (sid, fid, link_type),
    FOREIGN KEY (sid) REFERENCES sentences(sid) ON DELETE CASCADE,
    FOREIGN KEY (fid) REFERENCES figures(fid) ON DELETE CASCADE
);
"""


class CorpusDB:
    """Thin SQLite wrapper for the book corpus."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = Path(db_path or settings.sqlite_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON;")

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "CorpusDB":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def init_schema(self) -> None:
        """Create all required tables and indexes."""
        self.conn.executescript(SCHEMA_SQL)
        self.conn.commit()

    def upsert_book(
        self,
        book_id: str,
        title: str,
        author: str,
        edition: str,
        file_path: str,
        sha256: str,
        n_pages: int,
        is_scanned: bool,
    ) -> None:
        """Insert or update a registered book record."""
        self.conn.execute(
            """
            INSERT INTO books (book_id, title, author, edition, file_path, sha256, n_pages, is_scanned)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(book_id) DO UPDATE SET
                title=excluded.title,
                author=excluded.author,
                edition=excluded.edition,
                file_path=excluded.file_path,
                sha256=excluded.sha256,
                n_pages=excluded.n_pages,
                is_scanned=excluded.is_scanned
            """,
            (book_id, title, author, edition, file_path, sha256, n_pages, int(is_scanned)),
        )
        self.conn.commit()

    def get_book(self, book_id: str) -> Optional[Dict[str, Any]]:
        row = self.conn.execute("SELECT * FROM books WHERE book_id = ?", (book_id,)).fetchone()
        return dict(row) if row else None

    def list_books(self) -> List[Dict[str, Any]]:
        rows = self.conn.execute("SELECT * FROM books ORDER BY book_id").fetchall()
        return [dict(r) for r in rows]

    def replace_book_pages_and_sentences(
        self,
        book_id: str,
        pages: Iterable[Dict[str, Any]],
        sentences: Iterable[Dict[str, Any]],
    ) -> None:
        """Atomically replace all pages and sentences for a given book."""
        with self.conn:
            self.conn.execute("DELETE FROM sentences WHERE book_id = ?", (book_id,))
            self.conn.execute("DELETE FROM pages WHERE book_id = ?", (book_id,))
            self.conn.executemany(
                """
                INSERT INTO pages (book_id, page_phys, page_printed, raw_text, norm_text)
                VALUES (:book_id, :page_phys, :page_printed, :raw_text, :norm_text)
                """,
                pages,
            )
            self.conn.executemany(
                """
                INSERT INTO sentences (
                    sid, book_id, page_phys, page_printed, sent_no,
                    text_raw, text_norm, section, block_type,
                    char_start, char_end, spans_pages, dehyphenated,
                    prev_sid, next_sid
                ) VALUES (
                    :sid, :book_id, :page_phys, :page_printed, :sent_no,
                    :text_raw, :text_norm, :section, :block_type,
                    :char_start, :char_end, :spans_pages, :dehyphenated,
                    :prev_sid, :next_sid
                )
                """,
                sentences,
            )

    def get_page_text(self, book_id: str, page_phys: int) -> str:
        row = self.conn.execute(
            "SELECT raw_text FROM pages WHERE book_id = ? AND page_phys = ?",
            (book_id, page_phys),
        ).fetchone()
        return row["raw_text"] if row else ""

    def fetch_sentences(self, sids: Sequence[str]) -> List[Dict[str, Any]]:
        """Fetch sentences by ID along with book title, preserving reading order."""
        if not sids:
            return []
        placeholders = ",".join("?" for _ in sids)
        rows = self.conn.execute(
            f"""
            SELECT s.*, b.title AS book_title
            FROM sentences s
            JOIN books b ON s.book_id = b.book_id
            WHERE s.sid IN ({placeholders})
            ORDER BY s.book_id, s.page_phys, s.sent_no
            """,
            tuple(sids),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_sample_sentences(self, book_id: str, limit: int = 20) -> List[Dict[str, Any]]:
        rows = self.conn.execute(
            """
            SELECT * FROM sentences
            WHERE book_id = ? AND block_type = 'body'
            ORDER BY RANDOM()
            LIMIT ?
            """,
            (book_id, limit),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_book_sentences(self, book_id: str) -> List[Dict[str, Any]]:
        """Fetch all sentences for a book in reading order."""
        rows = self.conn.execute(
            """
            SELECT * FROM sentences
            WHERE book_id = ?
            ORDER BY page_phys, sent_no
            """,
            (book_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_zero_sentence_pages(self, book_id: str) -> List[int]:
        """Return physical page numbers that produced zero sentences."""
        rows = self.conn.execute(
            """
            SELECT p.page_phys
            FROM pages p
            LEFT JOIN sentences s
              ON s.book_id = p.book_id AND s.page_phys = p.page_phys
            WHERE p.book_id = ? AND s.sid IS NULL
            ORDER BY p.page_phys
            """,
            (book_id,),
        ).fetchall()
        return [int(r["page_phys"]) for r in rows]

    def replace_book_chunks(
        self, book_id: str, chunks: Iterable[Dict[str, Any]]
    ) -> None:
        """Atomically replace passage chunks for a given book."""
        with self.conn:
            self.conn.execute("DELETE FROM chunks WHERE book_id = ?", (book_id,))
            self.conn.executemany(
                """
                INSERT INTO chunks (
                    cid, book_id, page_start, page_end, section, text_norm, sentence_ids
                ) VALUES (
                    :cid, :book_id, :page_start, :page_end, :section, :text_norm, :sentence_ids
                )
                """,
                chunks,
            )

    def fetch_chunks(self, cids: Sequence[str]) -> List[Dict[str, Any]]:
        """Fetch passage chunks by ID, decoding sentence_ids JSON."""
        if not cids:
            return []
        placeholders = ",".join("?" for _ in cids)
        rows = self.conn.execute(
            f"SELECT * FROM chunks WHERE cid IN ({placeholders})",
            tuple(cids),
        ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["sentence_ids"] = json.loads(d["sentence_ids"])
            out.append(d)
        return out

    def fetch_sentences_with_neighbours(
        self, seed_sids: Sequence[str], window: int = 2
    ) -> List[Dict[str, Any]]:
        """Fetch seed sentences plus ±window neighbours via prev_sid/next_sid links."""
        if not seed_sids:
            return []
        collected: Dict[str, Dict[str, Any]] = {}
        frontier = list(dict.fromkeys(seed_sids))

        # Fetch seed rows first
        for row in self.fetch_sentences(frontier):
            collected[row["sid"]] = row

        for _ in range(max(0, window)):
            next_ids = []
            for sid in frontier:
                row = collected.get(sid)
                if not row:
                    continue
                for nb in (row.get("prev_sid"), row.get("next_sid")):
                    if nb and nb not in collected:
                        next_ids.append(nb)
            if not next_ids:
                break
            next_ids = list(dict.fromkeys(next_ids))
            for row in self.fetch_sentences(next_ids):
                collected[row["sid"]] = row
            frontier = next_ids

        return sorted(
            collected.values(),
            key=lambda r: (r["book_id"], r["page_phys"], r["sent_no"]),
        )

    def replace_book_figures(
        self,
        book_id: str,
        figures: Iterable[Dict[str, Any]],
        links: Iterable[Dict[str, str]],
    ) -> None:
        """Atomically replace figures and sentence-figure links for a given book."""
        with self.conn:
            self.conn.execute(
                "DELETE FROM sentence_figure_links WHERE fid IN (SELECT fid FROM figures WHERE book_id = ?)",
                (book_id,),
            )
            self.conn.execute("DELETE FROM figures WHERE book_id = ?", (book_id,))
            self.conn.executemany(
                """
                INSERT INTO figures (
                    fid, book_id, page_phys, page_printed, bbox,
                    fig_label, caption, image_path, section, kind, vlm_desc
                ) VALUES (
                    :fid, :book_id, :page_phys, :page_printed, :bbox,
                    :fig_label, :caption, :image_path, :section, :kind, :vlm_desc
                )
                """,
                figures,
            )
            self.conn.executemany(
                """
                INSERT OR IGNORE INTO sentence_figure_links (sid, fid, link_type)
                VALUES (:sid, :fid, :link_type)
                """,
                links,
            )

    def list_book_figures(self, book_id: str) -> List[Dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM figures WHERE book_id = ? ORDER BY page_phys, fid",
            (book_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_figure(self, fid: str) -> Optional[Dict[str, Any]]:
        row = self.conn.execute(
            """
            SELECT f.*, b.title AS book_title
            FROM figures f
            JOIN books b ON f.book_id = b.book_id
            WHERE f.fid = ?
            """,
            (fid,),
        ).fetchone()
        return dict(row) if row else None

    def get_figures_on_page(self, book_id: str, page_phys: int) -> List[Dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM figures WHERE book_id = ? AND page_phys = ? ORDER BY fid",
            (book_id, page_phys),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_figure_links_for_sentence(self, sid: str) -> List[Dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT sid, fid, link_type FROM sentence_figure_links WHERE sid = ?",
            (sid,),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_stats(self) -> List[Dict[str, Any]]:
        rows = self.conn.execute(
            """
            SELECT
                b.book_id,
                b.title,
                b.n_pages,
                b.is_scanned,
                (SELECT COUNT(*) FROM pages p WHERE p.book_id = b.book_id) AS indexed_pages,
                (SELECT COUNT(*) FROM sentences s WHERE s.book_id = b.book_id) AS n_sentences,
                (SELECT COUNT(*) FROM chunks c WHERE c.book_id = b.book_id) AS n_chunks,
                (SELECT COUNT(*) FROM figures f WHERE f.book_id = b.book_id) AS n_figures
            FROM books b
            ORDER BY b.book_id
            """
        ).fetchall()
        return [dict(r) for r in rows]
