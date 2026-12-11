"""
SQLite persistence for the movie recommender.

Flow:
  1. FastAPI calls init_db() on startup → creates tables if missing.
  2. Routes/services call get_connection() for reads/writes.
  3. Ratings update movies + genre_scores; recommendations read those tables.

Database file: data/recommender.db (created automatically on first connect).
"""

import sqlite3
from pathlib import Path

# Resolve path relative to this file so it works regardless of cwd.
# Project layout: movie-recommender/data/recommender.db
DB_PATH = Path(__file__).parent.parent / "data" / "recommender.db"

# SQL used once at startup to define the schema.
_SCHEMA = """
-- Cached movie metadata from TMDB (id matches TMDB movie id).
CREATE TABLE IF NOT EXISTS movies (
    id           INTEGER PRIMARY KEY,   -- TMDB movie id (not auto-increment)
    title        TEXT NOT NULL,
    overview     TEXT,
    poster_path  TEXT,                  -- TMDB path segment, e.g. /abc.jpg
    release_year INTEGER,
    genres       TEXT                   -- JSON array of genre name strings
);

-- One rating per movie (enforced by idx_ratings_movie_id after migration).
CREATE TABLE IF NOT EXISTS ratings (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    movie_id   INTEGER NOT NULL,
    rating     INTEGER NOT NULL CHECK (rating BETWEEN 1 AND 5),
    created_at TEXT DEFAULT (datetime('now')),
    FOREIGN KEY (movie_id) REFERENCES movies (id)
);

-- Running totals for genre-weighted recommendations (see recommender.py).
-- avg preference for a genre = total / count
CREATE TABLE IF NOT EXISTS genre_scores (
    genre TEXT PRIMARY KEY,
    total REAL NOT NULL DEFAULT 0,
    count INTEGER NOT NULL DEFAULT 0
);
"""


def get_connection() -> sqlite3.Connection:
    """
    Open a new SQLite connection.

    - Creates data/ and the .db file on first use.
    - row_factory=Row lets you access columns by name: row["title"].
    - check_same_thread=False is safe for FastAPI when each request opens
      its own connection (context manager closes it after use).
    """
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row

    # SQLite disables foreign keys by default; turn them on for referential integrity.
    conn.execute("PRAGMA foreign_keys = ON")

    return conn


def _migrate_one_rating_per_movie(conn: sqlite3.Connection) -> None:
    """Keep only the latest rating per movie, then enforce uniqueness."""
    conn.execute(
        """
        DELETE FROM ratings
        WHERE id NOT IN (
            SELECT MAX(id) FROM ratings GROUP BY movie_id
        )
        """
    )
    conn.execute(
        """
        CREATE UNIQUE INDEX IF NOT EXISTS idx_ratings_movie_id
        ON ratings (movie_id)
        """
    )


def init_db() -> None:
    """Create all tables if they do not exist. Called once at app startup."""
    with get_connection() as conn:
        conn.executescript(_SCHEMA)
        _migrate_one_rating_per_movie(conn)
        conn.commit()
