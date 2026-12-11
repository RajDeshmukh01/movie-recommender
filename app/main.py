"""
FastAPI application entry point.

Run locally:
    python run.py
    # or: uvicorn app.main:app --reload

What this file wires together:
  - SQLite tables on startup (init_db)
  - JSON API under /api/...
  - Frontend SPA at / and static assets at /static/...
"""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.database import init_db
from app.routes import movies, preferences, recommendations
from app.services import tmdb

# Folder that holds index.html, CSS, JS for the browser UI.
STATIC_DIR = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Runs once when the server starts (before accepting requests).
    yield separates startup from shutdown; we only need startup here.
    """
    init_db()
    await tmdb.startup()
    yield
    await tmdb.shutdown()


# `app` is the ASGI application object Uvicorn serves (see run.py).
app = FastAPI(
    title="Movie Recommender",
    description="Search movies, rate them, and get personalised recommendations.",
    version="1.0.0",
    lifespan=lifespan,
)

# --- API routers ---
# Each router defines paths relative to its own prefix (e.g. /movies/search).
# include_router(..., prefix="/api") mounts them under /api/movies/search, etc.
app.include_router(movies.router, prefix="/api")
app.include_router(preferences.router, prefix="/api")
app.include_router(recommendations.router, prefix="/api")

# --- Frontend ---
# StaticFiles serves CSS/JS/images; exclude from OpenAPI docs (not REST endpoints).
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
def serve_index():
    """Return the single-page UI; API calls from the browser go to /api/..."""
    return FileResponse(STATIC_DIR / "index.html")
