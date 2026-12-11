"""
Async client for The Movie Database (TMDB) API v3.

All public functions enrich movie payloads with `genre_names`, `poster_url`,
and `release_year` via `_enrich`. Call `startup()` from the app lifespan
before serving requests and `shutdown()` on exit.
"""

from __future__ import annotations

import os
import sys
from typing import Any

import certifi
import httpx
from dotenv import load_dotenv


load_dotenv()

TMDB_BASE = "https://api.themoviedb.org/3"
TMDB_IMAGE_BASE = "https://image.tmdb.org/t/p/w500"
API_KEY: str = os.getenv("TMDB_API_KEY", "")

# Shared client — one connection pool for the whole app (see startup / shutdown).
_TIMEOUT = httpx.Timeout(20.0, connect=10.0)
_client: httpx.AsyncClient | None = None

# Genre list cache (invalidated only on process restart).
_genre_map_cache: dict[int, str] | None = None

_API_KEY_HELP = """
TMDB_API_KEY is missing or invalid.

1. Create a free API key at https://www.themoviedb.org/settings/api
2. Add to your project .env file:  TMDB_API_KEY=your_key_here
3. Restart the server
""".strip()


class TMDBError(Exception):
    """Raised when TMDB returns a non-2xx response or the client cannot connect."""

    def __init__(self, status_code: int, message: str) -> None:
        self.status_code = status_code
        self.message = message
        super().__init__(message)


class TMDBAuthError(TMDBError):
    """Missing or rejected API key (HTTP 401)."""

    def __init__(self, message: str) -> None:
        super().__init__(401, message)


class TMDBNotFoundError(TMDBError):
    """Requested resource does not exist (HTTP 404)."""

    def __init__(self, message: str) -> None:
        super().__init__(404, message)


class TMDBNetworkError(TMDBError):
    """DNS, timeout, or connection failure before a response was received."""

    def __init__(self, message: str) -> None:
        super().__init__(0, message)


def _params(**kwargs: Any) -> dict[str, Any]:
    return {"api_key": API_KEY, **kwargs}


def _ssl_verify() -> "bool | str":
    """
    SSL verification for TMDB HTTPS calls.

    Set TMDB_SSL_VERIFY=false in .env only for local dev if Windows SSL fails
    (certificate verify failed). Do not disable in production.
    """
    if os.getenv("TMDB_SSL_VERIFY", "true").strip().lower() in ("0", "false", "no"):
        return False
    return certifi.where()  # pass CA bundle path directly — more reliable on Windows


def _client_instance() -> httpx.AsyncClient:
    """Return the module-level AsyncClient, creating it if needed."""
    global _client
    if _client is None or _client.is_closed:
        _client = httpx.AsyncClient(
            base_url=TMDB_BASE,
            timeout=_TIMEOUT,
            verify=_ssl_verify(),
        )
    return _client


def _enrich(movie: dict[str, Any], genre_map: dict[int, str] | None = None) -> dict[str, Any]:
    """
    Normalise a TMDB movie dict with display-friendly fields.

    Adds:
    - genre_names: resolved genre labels
    - poster_url: full w500 image URL
    - release_year: four-digit year from release_date
    """
    if genre_map is not None:
        movie["genre_names"] = [
            genre_map[gid] for gid in movie.get("genre_ids", []) if genre_map.get(gid)
        ]
    else:
        movie["genre_names"] = [g["name"] for g in movie.get("genres", [])]

    poster_path = movie.get("poster_path")
    movie["poster_url"] = f"{TMDB_IMAGE_BASE}{poster_path}" if poster_path else None
    movie["release_year"] = (movie.get("release_date") or "")[:4] or None
    return movie


def _enrich_results(data: dict[str, Any], genre_map: dict[int, str]) -> dict[str, Any]:
    """Enrich every item in a paginated `results` list."""
    for movie in data.get("results", []):
        _enrich(movie, genre_map)
    return data


async def _get(path: str, **params: Any) -> dict[str, Any]:
    """GET a TMDB JSON endpoint; raise TMDBError subclasses on failure."""
    if not API_KEY.strip():
        raise TMDBAuthError("TMDB_API_KEY is not configured")

    client = _client_instance()
    try:
        response = await client.get(path, params=_params(**params))
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        if status == 401:
            raise TMDBAuthError("TMDB rejected the API key") from exc
        if status == 404:
            raise TMDBNotFoundError(f"Not found: {path}") from exc
        raise TMDBError(status, f"TMDB returned HTTP {status} for {path}") from exc
    except httpx.RequestError as exc:
        msg = "Could not reach TMDB"
        if "CERTIFICATE_VERIFY_FAILED" in str(exc):
            msg += (
                " (SSL certificate verify failed — try: pip install certifi, "
                "or set TMDB_SSL_VERIFY=false in .env for local dev only)"
            )
        raise TMDBNetworkError(msg) from exc

    payload: dict[str, Any] = response.json()
    return payload


def _ensure_api_key_configured() -> None:
    if not API_KEY.strip():
        raise RuntimeError(_API_KEY_HELP)


async def startup() -> None:
    """
    Validate TMDB_API_KEY and warm the genre cache.

    Raises RuntimeError with setup instructions if the key is missing or invalid.
    """
    _ensure_api_key_configured()
    _client_instance()
    try:
        await get_genre_map()
    except TMDBAuthError as exc:
        raise RuntimeError(_API_KEY_HELP) from exc
    except TMDBNetworkError as exc:
        print(f"WARNING: {exc}", file=sys.stderr)


async def shutdown() -> None:
    """Close the shared HTTP client (call on app shutdown)."""
    global _client
    if _client is not None and not _client.is_closed:
        await _client.aclose()
    _client = None


async def search_movies(query: str, page: int = 1) -> dict[str, Any]:
    """
    Search movies by title.

    Returns TMDB paginated payload with enriched `results` items.
    """
    data = await _get(
        "/search/movie",
        query=query,
        page=page,
        include_adult=False,
    )
    genre_map = await get_genre_map()
    return _enrich_results(data, genre_map)


async def get_popular_movies(page: int = 1) -> dict[str, Any]:
    """
    Fetch TMDB's current popular movies (cold-start / browse).

    Returns paginated payload with enriched `results` items.
    """
    data = await _get("/movie/popular", page=page)
    genre_map = await get_genre_map()
    return _enrich_results(data, genre_map)


async def get_movie_details(movie_id: int) -> dict[str, Any]:
    """Fetch full metadata for one movie (enriched single-object response)."""
    movie = await _get(f"/movie/{movie_id}")
    return _enrich(movie)


async def get_similar_movies(movie_id: int, page: int = 1) -> dict[str, Any]:
    """
    Fetch movies similar to `movie_id` (TMDB `/movie/{id}/similar`).

    Returns paginated payload with enriched `results` items.
    """
    data = await _get(f"/movie/{movie_id}/similar", page=page)
    genre_map = await get_genre_map()
    return _enrich_results(data, genre_map)


async def get_movie_credits(movie_id: int) -> dict[str, Any]:
    """
    Fetch cast for a movie; returns the top 5 billed cast members.

    Returns `{ movie_id, cast: [{ id, name, character, profile_url }, ...] }`.
    """
    data = await _get(f"/movie/{movie_id}/credits")
    top_cast: list[dict[str, Any]] = []
    for member in data.get("cast", [])[:5]:
        profile = member.get("profile_path")
        top_cast.append(
            {
                "id": member["id"],
                "name": member["name"],
                "character": member.get("character"),
                "profile_url": f"{TMDB_IMAGE_BASE}{profile}" if profile else None,
            }
        )
    return {"movie_id": movie_id, "cast": top_cast}


async def get_genre_map() -> dict[int, str]:
    """
    Return `{genre_id: genre_name}` for all TMDB movie genres.

    Cached in memory after the first fetch for this process.
    """
    global _genre_map_cache
    if _genre_map_cache is not None:
        return _genre_map_cache

    payload = await _get("/genre/movie/list")
    _genre_map_cache = {g["id"]: g["name"] for g in payload.get("genres", [])}
    return _genre_map_cache


async def discover_by_genres(
    genre_names: list[str],
    page: int = 1,
    min_rating: float = 0.0,
) -> dict[str, Any]:
    """
    Discover movies matching any of the given genre names.

    Results are sorted by vote average (with a minimum vote count threshold).
    Optional `min_rating` maps to TMDB `vote_average.gte`.
    """
    genre_map = await get_genre_map()
    name_to_id = {name: gid for gid, name in genre_map.items()}
    genre_ids = [str(name_to_id[g]) for g in genre_names if g in name_to_id]

    if not genre_ids:
        return {"page": page, "results": [], "total_pages": 0, "total_results": 0}

    params: dict[str, Any] = {
        "with_genres": ",".join(genre_ids),
        "sort_by": "vote_average.desc",
        "vote_count.gte": 200,
        "page": page,
    }
    if min_rating > 0:
        params["vote_average.gte"] = min_rating

    data = await _get("/discover/movie", **params)
    return _enrich_results(data, genre_map)


