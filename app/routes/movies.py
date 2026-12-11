"""
Movie discovery routes backed by TMDB.

Mounted at /api/movies/* (see main.py).
"""

from collections.abc import Awaitable, Callable
from typing import Any, TypeVar

from fastapi import APIRouter, HTTPException, Path, Query
from pydantic import BaseModel, ConfigDict, Field

from app.services import tmdb
from app.services.tmdb import (
    TMDBAuthError,
    TMDBError,
    TMDBNetworkError,
    TMDBNotFoundError,
)

router = APIRouter(prefix="/movies", tags=["movies"])

T = TypeVar("T")


# --- Response schemas (documented in OpenAPI /docs) ---


class MovieSummary(BaseModel):
    """A movie card as returned in paginated lists."""

    model_config = ConfigDict(extra="ignore")

    id: int
    title: str
    overview: str | None = None
    poster_path: str | None = None
    poster_url: str | None = None
    release_year: str | None = None
    genre_names: list[str] = Field(default_factory=list)
    vote_average: float | None = None
    vote_count: int | None = None
    popularity: float | None = None


class PaginatedMoviesResponse(BaseModel):
    """
    TMDB paginated list shape.

    `results` items include enriched fields: poster_url, release_year, genre_names.
    """

    page: int
    results: list[MovieSummary]
    total_pages: int
    total_results: int


class Genre(BaseModel):
    id: int
    name: str


class MovieDetail(BaseModel):
    """Full movie record from TMDB plus enriched display fields."""

    model_config = ConfigDict(extra="ignore")

    id: int
    title: str
    overview: str | None = None
    poster_path: str | None = None
    poster_url: str | None = None
    backdrop_path: str | None = None
    release_date: str | None = None
    release_year: str | None = None
    genres: list[Genre] = Field(default_factory=list)
    genre_names: list[str] = Field(default_factory=list)
    vote_average: float | None = None
    vote_count: int | None = None
    popularity: float | None = None
    runtime: int | None = None
    status: str | None = None
    tagline: str | None = None
    original_language: str | None = None
    adult: bool | None = None


async def _call_tmdb(fn: Callable[[], Awaitable[T]]) -> T:
    """Run a TMDB coroutine and translate service errors into HTTP responses."""
    try:
        return await fn()
    except TMDBAuthError as exc:
        raise HTTPException(
            status_code=503,
            detail="Movie service is not configured. Set TMDB_API_KEY in .env",
        ) from exc
    except TMDBNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except TMDBNetworkError as exc:
        raise HTTPException(
            status_code=503,
            detail="Could not reach TMDB. Check your network and try again.",
        ) from exc
    except TMDBError as exc:
        raise HTTPException(
            status_code=502,
            detail=exc.message,
        ) from exc


@router.get("/search", response_model=PaginatedMoviesResponse)
async def search(
    q: str = Query(..., min_length=1, description="Movie title or keyword to search for"),
    page: int = Query(1, ge=1, le=500, description="TMDB results page (1–500)"),
) -> dict[str, Any]:
    """
    Search TMDB by title.

    **Query params**
    - `q`: search text (required, non-empty after trim)
    - `page`: pagination index, 1–500 per TMDB limits

    **Returns** `{ page, results[], total_pages, total_results }` where each result
    is a `MovieSummary` with `poster_url`, `release_year`, and `genre_names`.
    """
    query = q.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    return await _call_tmdb(lambda: tmdb.search_movies(query, page=page))


@router.get("/popular", response_model=PaginatedMoviesResponse)
async def popular(
    page: int = Query(1, ge=1, le=500, description="TMDB results page (1–500)"),
) -> dict[str, Any]:
    """
    List TMDB's currently popular movies (cold-start / browse use case).

    **Query params**
    - `page`: pagination index, 1–500

    **Returns** Same paginated shape as `/search`.
    """
    return await _call_tmdb(lambda: tmdb.get_popular_movies(page=page))


@router.get("/{movie_id}", response_model=MovieDetail)
async def get_movie(
    movie_id: int = Path(..., gt=0, description="TMDB movie id (positive integer)"),
) -> dict[str, Any]:
    """
    Fetch full details for one movie.

    **Path params**
    - `movie_id`: TMDB numeric id (must be > 0)

    **Returns** `MovieDetail` including runtime, status, genres, and enriched URLs.
    """
    return await _call_tmdb(lambda: tmdb.get_movie_details(movie_id))

@router.get("/movies/popular")
async def get_popular(page: int = 1):
    """Fetch popular movies from TMDB (used for cold-start on the For You page)."""
    try:
        return await tmdb.get_popular_movies(page=page)
    except Exception as e:
        raise HTTPException(503, f"Could not reach TMDB: {e}")
        