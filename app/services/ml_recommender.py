"""
Machine Learning-based recommendation engine using content-based filtering.

How it works:
1. Builds user profile from ratings: weighted average of movie features based on rating
2. Uses TF-IDF on movie overviews and one-hot encoding for genres
3. Computes cosine similarity between user profile and unrated movies
4. Returns top N recommendations based on similarity scores
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.database import get_connection


class MLRecommender:
    """Content-based ML recommender using TF-IDF and cosine similarity."""

    def __init__(self):
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=1000,
            stop_words="english",
            ngram_range=(1, 2)
        )
        self.genre_vectorizer = None
        self._cached_movie_features = None
        self._cached_movie_ids = None
        self._is_fitted = False

    def _get_all_movies_with_features(self) -> tuple[list[int], list[dict[str, Any]]]:
        """Fetch all movies from database with their features."""
        with get_connection() as conn:
            rows = conn.execute(
                """
                SELECT id, title, overview, genres, release_year
                FROM movies
                WHERE overview IS NOT NULL AND overview != ''
                """
            ).fetchall()

        movie_ids = []
        movies = []
        for row in rows:
            movie_ids.append(int(row["id"]))
            movies.append({
                "id": int(row["id"]),
                "title": row["title"],
                "overview": row["overview"],
                "genres": json.loads(row["genres"] or "[]"),
                "release_year": row["release_year"]
            })

        return movie_ids, movies

    def _extract_features(self, movies: list[dict[str, Any]]) -> csr_matrix:
        """Extract TF-IDF and genre features from movies."""
        overviews = [m["overview"] for m in movies]
        
        # TF-IDF on overviews
        tfidf_matrix = self.tfidf_vectorizer.fit_transform(overviews)
        
        # One-hot encode genres
        all_genres = set()
        for movie in movies:
            all_genres.update(movie["genres"])
        all_genres = sorted(all_genres)
        
        genre_matrix = np.zeros((len(movies), len(all_genres)))
        for i, movie in enumerate(movies):
            for genre in movie["genres"]:
                if genre in all_genres:
                    genre_matrix[i, all_genres.index(genre)] = 1
        
        # Combine features
        combined = hstack([tfidf_matrix, csr_matrix(genre_matrix)])
        
        return combined

    def _build_user_profile(self, rated_movies: list[dict[str, Any]]) -> np.ndarray:
        """Build user profile from rated movies weighted by ratings."""
        if not rated_movies:
            return None

        # Get features for rated movies
        movie_ids = [m["id"] for m in rated_movies]
        ratings = np.array([m["rating"] for m in rated_movies])
        
        # Normalize ratings to 0-1 range
        normalized_ratings = (ratings - 1) / 4  # 1-5 -> 0-1
        
        # Get movie features
        movie_features = []
        for movie in rated_movies:
            movie_data = [m for m in self._cached_movie_features if m["id"] == movie["id"]]
            if movie_data:
                movie_features.append(movie_data[0])
        
        if not movie_features:
            return None

        # Extract features for these movies
        overviews = [m["overview"] for m in movie_features]
        tfidf = self.tfidf_vectorizer.transform(overviews)
        
        # Genre features
        all_genres = set()
        for m in self._cached_movie_features:
            all_genres.update(m["genres"])
        all_genres = sorted(all_genres)
        
        genre_matrix = np.zeros((len(movie_features), len(all_genres)))
        for i, movie in enumerate(movie_features):
            for genre in movie["genres"]:
                if genre in all_genres:
                    genre_matrix[i, all_genres.index(genre)] = 1
        
        combined = hstack([tfidf, csr_matrix(genre_matrix)])
        
        # Weight features by normalized ratings
        weighted_features = combined.multiply(normalized_ratings[:, np.newaxis])
        
        # Average to get user profile
        user_profile = np.array(weighted_features.mean(axis=0)).flatten()
        
        return user_profile

    def fit(self) -> None:
        """Fit the model on all movies in the database."""
        movie_ids, movies = self._get_all_movies_with_features()
        
        if not movies:
            return
        
        self._cached_movie_ids = movie_ids
        self._cached_movie_features = movies
        self._extract_features(movies)
        self._is_fitted = True

    def get_recommendations(
        self,
        rated_movies: list[dict[str, Any]],
        n: int = 12,
        exclude_ids: set[int] | None = None
    ) -> list[dict[str, Any]]:
        """
        Get ML-based recommendations for the user.

        Args:
            rated_movies: List of movies the user has rated with 'id' and 'rating' keys
            n: Number of recommendations to return
            exclude_ids: Movie IDs to exclude from recommendations

        Returns:
            List of recommended movies with similarity scores
        """
        if not self._is_fitted:
            self.fit()
        
        if not self._is_fitted or not self._cached_movie_features:
            return []

        exclude_ids = exclude_ids or set()
        
        # Build user profile
        user_profile = self._build_user_profile(rated_movies)
        
        if user_profile is None:
            # Cold start: return random popular movies
            candidates = [
                m for m in self._cached_movie_features
                if m["id"] not in exclude_ids
            ]
            return candidates[:n]
        
        # Get features for all movies
        overviews = [m["overview"] for m in self._cached_movie_features]
        tfidf = self.tfidf_vectorizer.transform(overviews)
        
        all_genres = set()
        for m in self._cached_movie_features:
            all_genres.update(m["genres"])
        all_genres = sorted(all_genres)
        
        genre_matrix = np.zeros((len(self._cached_movie_features), len(all_genres)))
        for i, movie in enumerate(self._cached_movie_features):
            for genre in movie["genres"]:
                if genre in all_genres:
                    genre_matrix[i, all_genres.index(genre)] = 1
        
        combined = hstack([tfidf, csr_matrix(genre_matrix)])
        
        # Compute similarity with user profile
        similarities = cosine_similarity(
            user_profile.reshape(1, -1),
            combined
        ).flatten()
        
        # Sort by similarity and exclude rated movies
        scored_movies = list(zip(self._cached_movie_features, similarities))
        scored_movies.sort(key=lambda x: x[1], reverse=True)
        
        recommendations = []
        for movie, score in scored_movies:
            if movie["id"] not in exclude_ids:
                recommendations.append({
                    **movie,
                    "similarity_score": float(score)
                })
                if len(recommendations) >= n:
                    break
        
        return recommendations

    def get_similar_movies(
        self,
        movie_id: int,
        n: int = 12,
        exclude_ids: set[int] | None = None
    ) -> list[dict[str, Any]]:
        """
        Get movies similar to a given movie using content-based similarity.

        Args:
            movie_id: TMDB movie ID
            n: Number of similar movies to return
            exclude_ids: Movie IDs to exclude from results

        Returns:
            List of similar movies with similarity scores
        """
        if not self._is_fitted:
            self.fit()
        
        if not self._is_fitted or not self._cached_movie_features:
            return []

        exclude_ids = exclude_ids or set()
        
        # Find the target movie
        target_movie = None
        for movie in self._cached_movie_features:
            if movie["id"] == movie_id:
                target_movie = movie
                break
        
        if not target_movie:
            return []
        
        # Get features for all movies
        overviews = [m["overview"] for m in self._cached_movie_features]
        tfidf = self.tfidf_vectorizer.transform(overviews)
        
        all_genres = set()
        for m in self._cached_movie_features:
            all_genres.update(m["genres"])
        all_genres = sorted(all_genres)
        
        genre_matrix = np.zeros((len(self._cached_movie_features), len(all_genres)))
        for i, movie in enumerate(self._cached_movie_features):
            for genre in movie["genres"]:
                if genre in all_genres:
                    genre_matrix[i, all_genres.index(genre)] = 1
        
        combined = hstack([tfidf, csr_matrix(genre_matrix)])
        
        # Get target movie features
        target_idx = self._cached_movie_features.index(target_movie)
        target_features = combined[target_idx]
        
        # Compute similarity with all movies
        similarities = cosine_similarity(target_features, combined).flatten()
        
        # Sort by similarity and exclude target and excluded IDs
        scored_movies = list(zip(self._cached_movie_features, similarities))
        scored_movies.sort(key=lambda x: x[1], reverse=True)
        
        similar_movies = []
        for movie, score in scored_movies:
            if movie["id"] != movie_id and movie["id"] not in exclude_ids:
                similar_movies.append({
                    **movie,
                    "similarity_score": float(score)
                })
                if len(similar_movies) >= n:
                    break
        
        return similar_movies


# Global instance
_ml_recommender = MLRecommender()


def get_ml_recommender() -> MLRecommender:
    """Get the global ML recommender instance."""
    return _ml_recommender
