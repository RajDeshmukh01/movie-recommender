"""
Personalised recommendation routes.

Mounted at /api/recommendations/* (see main.py).
"""

from fastapi import APIRouter, HTTPException, Path, Query
from pydantic import BaseModel, Field

from app.routes.movies import MovieSummary, _call_tmdb
from app.services import recommender

router = APIRouter(prefix="/recommendations", tags=["recommendations"])


class RecommendationsResponse(BaseModel):
    """Personalised (or cold-start) movie recommendations."""

    based_on_genres: list[str] = Field(
        description="Genres used for discovery; empty on cold start"
    )
    results: list[MovieSummary]
    count: int = Field(description="Number of movies in results for this page")
    page: int = Field(description="TMDB page that was fetched")


class SimilarMoviesResponse(BaseModel):
    """Movies similar to a given TMDB title."""

    movie_id: int
    results: list[MovieSummary]
    count: int
    page: int


@router.get("/", response_model=RecommendationsResponse)
async def get_recommendations(
    n: int = Query(12, ge=1, le=40, description="Max movies to return from this page"),
    page: int = Query(1, ge=1, le=500, description="TMDB page to fetch"),
    genre: str | None = Query(
        None,
        min_length=1,
        description="Pin recommendations to this genre (overrides auto-detected top genres)",
    ),
    min_rating: float = Query(
        0.0,
        ge=0.0,
        le=10.0,
        description="Minimum TMDB vote_average (0–10) for results",
    ),
    refresh: bool = Query(
        False,
        description="When true, bypass the in-memory cache and fetch fresh data from TMDB",
    ),
) -> dict:
    """
    Return personalised movie recommendations.

    **Logic**
    - With ratings: discover movies in the user's top genres (or the pinned `genre`).
    - Cold start (no ratings): TMDB popular movies.
    - Already-rated titles are excluded.

    **Query params**
    - `n`: max items after filtering (1–40)
    - `page`: TMDB pagination (1–500)
    - `genre`: optional genre name override (case-insensitive, e.g. `Action`)
    - `min_rating`: filter by TMDB `vote_average` (discover uses API filter; popular filters locally)
    - `refresh`: force a new TMDB request instead of using the cache

    **Returns** `{ based_on_genres, results, count, page }`
    """
    if genre and not genre.strip():
        raise HTTPException(status_code=400, detail="genre cannot be empty")

    payload = await _call_tmdb(
        lambda: recommender.get_recommendations(
            n=n,
            page=page,
            genre=genre.strip() if genre else None,
            min_rating=min_rating,
            refresh=refresh,
        )
    )

    if genre and not payload["based_on_genres"] and payload["count"] == 0:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown genre: {genre.strip()}. Use a TMDB genre name such as Action or Drama.",
        )

    return payload


@router.get("/similar/{movie_id}", response_model=SimilarMoviesResponse)
async def get_similar(
    movie_id: int = Path(..., gt=0, description="TMDB movie id to find similar titles for"),
    n: int = Query(12, ge=1, le=40, description="Max similar movies to return"),
    page: int = Query(1, ge=1, le=500, description="TMDB similar-movies page"),
    min_rating: float = Query(
        0.0,
        ge=0.0,
        le=10.0,
        description="Minimum TMDB vote_average (0–10)",
    ),
    refresh: bool = Query(False, description="Bypass cache and refetch from TMDB"),
) -> dict:
    """
    Return movies similar to a given title (TMDB `/movie/{id}/similar`).

    **Path params**
    - `movie_id`: source TMDB id (positive integer)

    **Query params**
    - `n`, `page`, `min_rating`, `refresh`: same semantics as the main recommendations route

    **Returns** `{ movie_id, results, count, page }` — rated movies are excluded.
    """
    return await _call_tmdb(
        lambda: recommender.get_similar_recommendations(
            movie_id,
            n=n,
            page=page,
            min_rating=min_rating,
            refresh=refresh,
        )
    )
