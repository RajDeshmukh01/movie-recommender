# 🎬 CineMatch — Movie Recommender

A full-stack Python project using **FastAPI**, **TMDB API**, and **SQLite** to
search movies, rate them, and receive personalised genre-based recommendations.

---

## Project Structure

```
movie-recommender/
├── app/
│   ├── main.py              # FastAPI app, route registration, startup
│   ├── database.py          # SQLite connection + schema init
│   ├── routes/
│   │   ├── movies.py        # GET /api/movies/search, /api/movies/{id}
│   │   ├── preferences.py   # POST /api/preferences/rate, GET /ratings, /genres
│   │   └── recommendations.py  # GET /api/recommendations/
│   ├── services/
│   │   ├── tmdb.py          # TMDB API client (search, details, discover)
│   │   └── recommender.py   # Recommendation logic + DB helpers
│   └── static/
│       └── index.html       # Single-page UI
├── data/                    # Auto-created; holds recommender.db
├── .env.example
├── requirements.txt
├── run.py
└── README.md
```

---

## Setup

### 1. Get a free TMDB API key
Sign up at https://www.themoviedb.org/settings/api

### 2. Configure environment
```bash
cp .env.example .env
# Edit .env and paste your TMDB_API_KEY
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the server
```bash
python run.py
```

Open http://localhost:8000 in your browser.

---

## How the Recommendation Engine Works

1. **User rates a movie** (1–5 stars) → saved to `ratings` table.
2. Each genre of that movie gets its score updated in `genre_scores`
   (running total + count → average).
3. **GET /api/recommendations/** reads the top 3 genres by average score,
   calls TMDB's Discover endpoint filtered to those genres,
   and excludes already-rated movies.
4. **Cold start**: if no ratings yet, falls back to TMDB Popular movies.

### SQLite Schema

| Table | Purpose |
|---|---|
| `movies` | Cached movie metadata (title, genres, poster) |
| `ratings` | One row per user rating (1–5) |
| `genre_scores` | Running average score per genre |

---

## API Endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/api/movies/search?q=<query>` | Search TMDB |
| GET | `/api/movies/{id}` | Movie details |
| POST | `/api/preferences/rate` | Rate a movie `{movie_id, rating}` |
| GET | `/api/preferences/ratings` | All user ratings |
| GET | `/api/preferences/genres` | Top genres by avg rating |
| GET | `/api/recommendations/?n=12` | Personalised recommendations |

Interactive docs: http://localhost:8000/docs

---

## Extension Ideas
- [ ] Add user accounts (multi-user support)
- [ ] Collaborative filtering (users with similar taste)
- [ ] "Not interested" / dislike button
- [ ] Filter recommendations by decade or language
- [ ] Export watchlist as CSV
