from dotenv import load_dotenv
import os
import httpx

load_dotenv()

api_key = os.getenv("TMDB_API_KEY")
print(f"API Key found: {bool(api_key)}")

r = httpx.get(
    "https://api.themoviedb.org/3/genre/movie/list",
    params={"api_key": api_key},
    verify=False
)
print(f"Status: {r.status_code}")
print(f"Response: {r.text[:200]}")
