"""
User preference routes: rate movies, list ratings, genre insights.

Mounted at /api/preferences/* (see main.py).
"""

from collections.abc import Callable
from typing import TypeVar

from fastapi import APIRouter, HTTPException, Path
from pydantic import BaseModel, ConfigDict, Field

from app.routes.movies import _call_tmdb
from app.services import recommender, tmdb
from app.services.recommender import DuplicateRatingError, RatingNotFoundError

router = APIRouter(prefix="/preferences", tags=["preferences"])

T = TypeVar("T")


# --- Request / response schemas ---


class RateRequest(BaseModel):
    """Body for creating a new rating via POST /rate."""

    movie_id: int = Field(..., gt=0, description="TMDB movie id")
    rating: int = Field(..., ge=1, le=5, description="User score from 1 to 5")


class RatingUpdateRequest(BaseModel):
    """Body for updating an existing rating."""

    rating: int = Field(..., ge=1, le=5, description="New score from 1 to 5")


class RateResponse(BaseModel):
    message: str
    movie_id: int
    movie_title: str
    rating: int


class DeleteRatingResponse(BaseModel):
    message: str
    movie_id: int


class RatedMovie(BaseModel):
    """One rated movie with display fields."""

    model_config = ConfigDict(extra="ignore")

    id: int
    title: str
    rating: int
    release_year: int | str | None = None
    poster_path: str | None = None
    poster_url: str | None = None
    genre_names: list[str] = Field(default_factory=list)
    created_at: str | None = None


class RatingsListResponse(BaseModel):
    ratings: list[RatedMovie]
    count: int


class TopGenresResponse(BaseModel):
    genres: list[str]


class PreferencesStatsResponse(BaseModel):
    total_movies_rated: int
    average_rating: float = Field(description="Mean of all user ratings (1–5 scale)")
    favourite_genre: str | None = Field(
        description="Genre with the highest average user rating, or null if none"
    )


async def _fetch_movie(movie_id: int) -> dict:
    return await _call_tmdb(lambda: tmdb.get_movie_details(movie_id))


def _handle_preference_errors(fn: Callable[[], T]) -> T:
    try:
        return fn()
    except DuplicateRatingError as exc:
        raise HTTPException(
            status_code=409,
            detail=(
                f"Movie {exc.movie_id} is already rated. "
                "Use PUT /api/preferences/ratings/{movie_id} to change it."
            ),
        ) from exc
    except RatingNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail=f"No rating found for movie {exc.movie_id}",
        ) from exc


@router.post("/rate", response_model=RateResponse, status_code=201)
async def rate_movie(body: RateRequest) -> RateResponse:
    """
    Create a new rating for a movie.

    Fetches movie metadata from TMDB, stores the movie row, and updates genre_scores.
    Returns **409 Conflict** if this movie was already rated (use PUT to update).
    """
    if recommender.get_rating_for_movie(body.movie_id) is not None:
        raise HTTPException(
            status_code=409,
            detail=(
                f"Movie {body.movie_id} is already rated. "
                "Use PUT /api/preferences/ratings/{movie_id} to change it."
            ),
        )
    movie = await _fetch_movie(body.movie_id)
    _handle_preference_errors(
        lambda: recommender.save_rating(body.movie_id, movie, body.rating)
    )
    return RateResponse(
        message="Rating saved",
        movie_id=body.movie_id,
        movie_title=movie["title"],
        rating=body.rating,
    )


@router.put("/ratings/{movie_id}", response_model=RateResponse)
async def update_rating(
    body: RatingUpdateRequest,
    movie_id: int = Path(..., gt=0, description="TMDB movie id"),
) -> RateResponse:
    """
    Update the rating for a movie that was rated before.

    Refreshes movie metadata from TMDB and adjusts genre_scores for the new score.
    Returns **404** if the movie has not been rated yet.
    """
    movie = await _fetch_movie(movie_id)
    _handle_preference_errors(
        lambda: recommender.update_rating(movie_id, body.rating, movie)
    )
    return RateResponse(
        message="Rating updated",
        movie_id=movie_id,
        movie_title=movie["title"],
        rating=body.rating,
    )


@router.delete("/ratings/{movie_id}", response_model=DeleteRatingResponse)
def remove_rating(
    movie_id: int = Path(..., gt=0, description="TMDB movie id"),
) -> DeleteRatingResponse:
    """
    Delete a rating and decrement genre_scores for that movie's genres.

    Returns **404** if the movie was not rated.
    """
    _handle_preference_errors(lambda: recommender.delete_rating(movie_id))
    return DeleteRatingResponse(message="Rating removed", movie_id=movie_id)


@router.get("/ratings", response_model=RatingsListResponse)
def get_ratings() -> RatingsListResponse:
    """
    List every movie the user has rated, newest first.

    **Returns** `{ ratings: RatedMovie[], count }` with poster URLs and genre names.
    """
    rows = recommender.get_all_ratings()
    return RatingsListResponse(ratings=rows, count=len(rows))


@router.get("/genres", response_model=TopGenresResponse)
def top_genres() -> TopGenresResponse:
    """
    Return the user's top five genres ranked by average rating given.
    """
    return TopGenresResponse(genres=recommender.get_top_genres(limit=5))


@router.get("/stats", response_model=PreferencesStatsResponse)
def get_stats() -> PreferencesStatsResponse:
    """
    Summary statistics for the user's rating history.

    **Returns**
    - `total_movies_rated`: distinct movies with a rating
    - `average_rating`: mean score on the 1–5 scale
    - `favourite_genre`: genre with highest average user rating, or null
    """
    stats = recommender.get_stats()
    return PreferencesStatsResponse(
        total_movies_rated=stats["total_rated"],
        average_rating=stats["average_rating"],
        favourite_genre=stats["favourite_genre"],
    )
