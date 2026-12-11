"""
Recommendation engine — genre-weighted scoring.

How it works:
1. Each rating updates `ratings` and increments `genre_scores` per genre.
2. genre_scores stores running sums: average = total / count.
3. Top genres drive TMDB discover; cold start uses popular movies.
4. Already-rated movies are excluded from recommendation results.
"""

from __future__ import annotations

import json
import sqlite3
from typing import Any

from app import services
from app.database import get_connection
from app.services.ml_recommender import get_ml_recommender

# In-memory caches for TMDB recommendation responses (cleared on rating changes).
_recommendations_cache: dict[tuple[Any, ...], dict[str, Any]] = {}
_similar_cache: dict[tuple[Any, ...], dict[str, Any]] = {}


class DuplicateRatingError(Exception):
    """Raised when creating a rating for a movie that is already rated."""

    def __init__(self, movie_id: int) -> None:
        self.movie_id = movie_id
        super().__init__(f"Movie {movie_id} is already rated")


class RatingNotFoundError(Exception):
    """Raised when updating or deleting a rating that does not exist."""

    def __init__(self, movie_id: int) -> None:
        self.movie_id = movie_id
        super().__init__(f"No rating found for movie {movie_id}")


def _clear_caches() -> None:
    _recommendations_cache.clear()
    _similar_cache.clear()
    # Refit ML model when ratings change
    ml_rec = get_ml_recommender()
    ml_rec.fit()


def _parse_genres(genres_json: str | None) -> list[str]:
    return json.loads(genres_json or "[]")


def _add_genre_contributions(
    conn: sqlite3.Connection, genres: list[str], rating: int
) -> None:
    """Add one rating's value to each genre's running total and count."""
    for genre in genres:
        conn.execute(
            """
            INSERT INTO genre_scores (genre, total, count)
            VALUES (?, ?, 1)
            ON CONFLICT(genre) DO UPDATE SET
                total = total + excluded.total,
                count = count + 1
            """,
            (genre, float(rating)),
        )


def _remove_genre_contributions(
    conn: sqlite3.Connection, genres: list[str], rating: int
) -> None:
    """Subtract a rating from genre totals; delete the genre row when count reaches 0."""
    for genre in genres:
        row = conn.execute(
            "SELECT total, count FROM genre_scores WHERE genre = ?", (genre,)
        ).fetchone()
        if row is None:
            continue

        new_count = int(row["count"]) - 1
        if new_count <= 0:
            conn.execute("DELETE FROM genre_scores WHERE genre = ?", (genre,))
        else:
            conn.execute(
                """
                UPDATE genre_scores
                SET total = total - ?, count = count - 1
                WHERE genre = ?
                """,
                (float(rating), genre),
            )


def _apply_genre_rating_delta(
    conn: sqlite3.Connection, genres: list[str], old_rating: int, new_rating: int
) -> None:
    """Adjust genre totals when the score changes but genre list stays the same."""
    delta = float(new_rating - old_rating)
    if delta == 0:
        return
    for genre in genres:
        conn.execute(
            "UPDATE genre_scores SET total = total + ? WHERE genre = ?",
            (delta, genre),
        )


def _upsert_movie(
    conn: sqlite3.Connection, movie_id: int, movie_data: dict[str, Any]
) -> list[str]:
    """Insert or update cached movie metadata; return genre names."""
    genres: list[str] = movie_data.get("genre_names", [])
    conn.execute(
        """
        INSERT INTO movies (id, title, overview, poster_path, release_year, genres)
        VALUES (:id, :title, :overview, :poster_path, :release_year, :genres)
        ON CONFLICT(id) DO UPDATE SET
            title        = excluded.title,
            overview     = excluded.overview,
            poster_path  = excluded.poster_path,
            release_year = excluded.release_year,
            genres       = excluded.genres
        """,
        {
            "id": movie_id,
            "title": movie_data.get("title", ""),
            "overview": movie_data.get("overview", ""),
            "poster_path": movie_data.get("poster_path"),
            "release_year": movie_data.get("release_year"),
            "genres": json.dumps(genres),
        },
    )
    return genres


def _rating_row(conn: sqlite3.Connection, movie_id: int) -> sqlite3.Row | None:
    return conn.execute(
        """
        SELECT r.rating, m.genres
        FROM ratings r
        JOIN movies m ON m.id = r.movie_id
        WHERE r.movie_id = ?
        """,
        (movie_id,),
    ).fetchone()


def get_rating_for_movie(movie_id: int) -> int | None:
    """
    Return the user's existing 1–5 rating for a movie, or None if not rated.
    """
    with get_connection() as conn:
        row = conn.execute(
            "SELECT rating FROM ratings WHERE movie_id = ? LIMIT 1",
            (movie_id,),
        ).fetchone()
    return int(row["rating"]) if row else None


def has_rating(movie_id: int) -> bool:
    """Return True if the user has already rated this movie."""
    return get_rating_for_movie(movie_id) is not None


def save_rating(movie_id: int, movie_data: dict[str, Any], rating: int) -> None:
    """
    Create a new rating and increment genre_scores.

    Runs in a single transaction. Raises DuplicateRatingError if already rated.
    """
    with get_connection() as conn:
        try:
            conn.execute("BEGIN")
            if conn.execute(
                "SELECT 1 FROM ratings WHERE movie_id = ? LIMIT 1", (movie_id,)
            ).fetchone():
                raise DuplicateRatingError(movie_id)

            genres = _upsert_movie(conn, movie_id, movie_data)
            conn.execute(
                "INSERT INTO ratings (movie_id, rating) VALUES (?, ?)",
                (movie_id, rating),
            )
            _add_genre_contributions(conn, genres, rating)
            conn.commit()
        except Exception:
            conn.rollback()
            raise

    _clear_caches()


def update_rating(
    movie_id: int,
    new_rating: int,
    movie_data: dict[str, Any] | None = None,
) -> None:
    """
    Change an existing rating and adjust genre_scores.

    When genres are unchanged, only totals are delta-updated.
    When movie metadata supplies new genres, old contributions are removed
    and new ones are added. Raises RatingNotFoundError if not rated.
    """
    with get_connection() as conn:
        try:
            conn.execute("BEGIN")
            row = _rating_row(conn, movie_id)
            if row is None:
                raise RatingNotFoundError(movie_id)

            old_rating = int(row["rating"])
            old_genres = _parse_genres(row["genres"])

            if movie_data is not None:
                new_genres = _upsert_movie(conn, movie_id, movie_data)
            else:
                new_genres = old_genres

            if set(old_genres) == set(new_genres):
                _apply_genre_rating_delta(conn, new_genres, old_rating, new_rating)
            else:
                _remove_genre_contributions(conn, old_genres, old_rating)
                _add_genre_contributions(conn, new_genres, new_rating)

            conn.execute(
                "UPDATE ratings SET rating = ? WHERE movie_id = ?",
                (new_rating, movie_id),
            )
            conn.commit()
        except Exception:
            conn.rollback()
            raise

    _clear_caches()


def delete_rating(movie_id: int) -> None:
    """
    Remove a rating and decrement genre_scores for that movie's genres.

    Runs in a single transaction. Raises RatingNotFoundError if not rated.
    """
    with get_connection() as conn:
        try:
            conn.execute("BEGIN")
            row = _rating_row(conn, movie_id)
            if row is None:
                raise RatingNotFoundError(movie_id)

            old_rating = int(row["rating"])
            genres = _parse_genres(row["genres"])

            conn.execute("DELETE FROM ratings WHERE movie_id = ?", (movie_id,))
            _remove_genre_contributions(conn, genres, old_rating)
            conn.commit()
        except Exception:
            conn.rollback()
            raise

    _clear_caches()


def get_stats() -> dict[str, Any]:
    """
    Aggregate rating statistics.

    Returns:
        total_rated: number of rated movies
        average_rating: mean user score (1–5), rounded to 1 decimal, or 0.0
        favourite_genre: genre with highest average user rating, or None
    """
    with get_connection() as conn:
        totals = conn.execute(
            "SELECT COUNT(*) AS total, AVG(rating) AS avg_rating FROM ratings"
        ).fetchone()
        fav = conn.execute(
            """
            SELECT genre
            FROM genre_scores
            WHERE count > 0
            ORDER BY total * 1.0 / count DESC
            LIMIT 1
            """
        ).fetchone()

    total = int(totals["total"] or 0)
    avg = float(totals["avg_rating"] or 0.0)

    return {
        "total_rated": total,
        "average_rating": round(avg, 1) if total else 0.0,
        "favourite_genre": fav["genre"] if fav else None,
    }


def get_preferences_stats() -> dict[str, Any]:
    """Alias for API routes that expect legacy field names."""
    stats = get_stats()
    return {
        "total_movies_rated": stats["total_rated"],
        "average_rating": stats["average_rating"],
        "favourite_genre": stats["favourite_genre"],
    }


def get_top_genres(limit: int = 3) -> list[str]:
    """Return genre names ranked by average user rating (highest first)."""
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT genre
            FROM genre_scores
            WHERE count > 0
            ORDER BY total * 1.0 / count DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [row["genre"] for row in rows]


def get_rated_ids() -> set[int]:
    """Return TMDB ids for every movie the user has rated."""
    with get_connection() as conn:
        rows = conn.execute("SELECT DISTINCT movie_id FROM ratings").fetchall()
    return {int(row["movie_id"]) for row in rows}


def get_all_ratings() -> list[dict[str, Any]]:
    """Return all ratings joined with movie info, newest first."""
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT m.id, m.title, m.poster_path, m.release_year, m.genres,
                   r.rating, r.created_at
            FROM ratings r
            JOIN movies m ON m.id = r.movie_id
            ORDER BY r.created_at DESC
            """
        ).fetchall()

    results: list[dict[str, Any]] = []
    for row in rows:
        d = dict(row)
        d["genre_names"] = _parse_genres(d.pop("genres"))
        d["poster_url"] = (
            f"https://image.tmdb.org/t/p/w500{d['poster_path']}"
            if d.get("poster_path")
            else None
        )
        results.append(d)
    return results


async def resolve_genre_name(genre: str) -> str | None:
    """Map user input to a canonical TMDB genre name (case-insensitive)."""
    needle = genre.strip().lower()
    if not needle:
        return None
    genre_map = await services.tmdb.get_genre_map()
    for name in genre_map.values():
        if name.lower() == needle:
            return name
    return None


def _filter_results(
    movies: list[dict[str, Any]],
    *,
    rated_ids: set[int],
    min_rating: float,
    limit: int,
) -> list[dict[str, Any]]:
    """Drop rated movies, apply min_rating, and cap list length."""
    filtered: list[dict[str, Any]] = []
    for movie in movies:
        if movie.get("id") in rated_ids:
            continue
        vote = float(movie.get("vote_average") or 0.0)
        if min_rating > 0 and vote < min_rating:
            continue
        filtered.append(movie)
        if len(filtered) >= limit:
            break
    return filtered


def _recommendations_cache_key(
    *,
    page: int,
    limit: int,
    genre: str | None,
    min_rating: float,
) -> tuple[Any, ...]:
    return (page, limit, (genre or "").lower(), round(min_rating, 2))


async def get_recommendations(
    *,
    n: int = 12,
    page: int = 1,
    genre: str | None = None,
    min_rating: float = 0.0,
    refresh: bool = False,
) -> dict[str, Any]:
    """
    Return personalised recommendations using ML-based content filtering.

    Uses TF-IDF and cosine similarity on movie overviews and genres.
    Falls back to TMDB discover/popular for cold start or genre filtering.
    Returns dict with keys: based_on_genres, results, count, page.
    """
    cache_key = _recommendations_cache_key(
        page=page, limit=n, genre=genre, min_rating=min_rating
    )
    if not refresh and cache_key in _recommendations_cache:
        return _recommendations_cache[cache_key]

    rated_ids = get_rated_ids()
    rated_movies = get_all_ratings()

    # Use ML recommender if we have rated movies and no genre filter
    if rated_movies and not genre:
        ml_rec = get_ml_recommender()
        ml_recommendations = ml_rec.get_recommendations(
            rated_movies=rated_movies,
            n=n,
            exclude_ids=rated_ids
        )

        if ml_recommendations:
            # Format ML recommendations to match expected structure
            results = []
            for movie in ml_recommendations:
                results.append({
                    "id": movie["id"],
                    "title": movie["title"],
                    "overview": movie["overview"],
                    "poster_path": None,  # ML model doesn't have poster data
                    "release_year": movie["release_year"],
                    "genre_names": movie["genres"],
                    "vote_average": 0.0,  # ML similarity score used instead
                    "similarity_score": movie.get("similarity_score", 0.0)
                })

            payload = {
                "based_on_genres": ["ML Content-Based"],
                "results": results,
                "count": len(results),
                "page": page,
            }
            _recommendations_cache[cache_key] = payload
            return payload

    # Fallback to genre-based or popular for cold start/genre filter
    if genre:
        canonical = await resolve_genre_name(genre)
        if not canonical:
            return {
                "based_on_genres": [],
                "results": [],
                "count": 0,
                "page": page,
            }
        based_on_genres = [canonical]
    else:
        based_on_genres = get_top_genres(limit=3)

    if based_on_genres:
        data = await services.tmdb.discover_by_genres(
            based_on_genres, page=page, min_rating=min_rating
        )
    else:
        data = await services.tmdb.get_popular_movies(page=page)

    results = _filter_results(
        data.get("results", []),
        rated_ids=rated_ids,
        min_rating=min_rating,
        limit=n,
    )

    payload = {
        "based_on_genres": based_on_genres,
        "results": results,
        "count": len(results),
        "page": page,
    }
    _recommendations_cache[cache_key] = payload
    return payload


async def get_similar_recommendations(
    movie_id: int,
    *,
    n: int = 12,
    page: int = 1,
    min_rating: float = 0.0,
    refresh: bool = False,
) -> dict[str, Any]:
    """
    Return similar movies using ML-based content similarity or TMDB fallback.

    Uses cosine similarity on movie overviews and genres for ML recommendations.
    Falls back to TMDB similar movies API if ML model has insufficient data.
    Returns dict with keys: movie_id, results, count, page.
    """
    cache_key = (movie_id, page, n, round(min_rating, 2))
    if not refresh and cache_key in _similar_cache:
        return _similar_cache[cache_key]

    rated_ids = get_rated_ids()
    
    # Try ML-based similarity first
    ml_rec = get_ml_recommender()
    ml_similar = ml_rec.get_similar_movies(
        movie_id=movie_id,
        n=n,
        exclude_ids=rated_ids
    )

    if ml_similar:
        # Format ML recommendations to match expected structure
        results = []
        for movie in ml_similar:
            results.append({
                "id": movie["id"],
                "title": movie["title"],
                "overview": movie["overview"],
                "poster_path": None,  # ML model doesn't have poster data
                "release_year": movie["release_year"],
                "genre_names": movie["genres"],
                "vote_average": 0.0,  # ML similarity score used instead
                "similarity_score": movie.get("similarity_score", 0.0)
            })

        payload = {
            "movie_id": movie_id,
            "results": results,
            "count": len(results),
            "page": page,
        }
        _similar_cache[cache_key] = payload
        return payload

    # Fallback to TMDB similar movies
    data = await services.tmdb.get_similar_movies(movie_id, page=page)
    results = _filter_results(
        data.get("results", []),
        rated_ids=rated_ids,
        min_rating=min_rating,
        limit=n,
    )

    payload = {
        "movie_id": movie_id,
        "results": results,
        "count": len(results),
        "page": page,
    }
    _similar_cache[cache_key] = payload
    return payload
