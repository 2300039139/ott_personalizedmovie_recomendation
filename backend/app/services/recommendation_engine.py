from typing import List, Dict
from app.models.movie import Movie, RecommendationResponse, MovieResponse, AspectScores
from app.models.user import UserPreferences

# Certifications that require the user to have confirmed 18+
# India: A = Adults Only | S = Restricted/Special
# USA  : NC-17 = No one under 17 | R = Restricted 17+
_ADULT_CERTS = {"A", "S", "NC-17", "R"}


class RecommendationEngine:
    """Hybrid recommendation engine for personalized movie recommendations"""

    def __init__(self):
        pass

    # ── Age-restriction check ─────────────────────────────────────────────────

    def is_age_restricted(self, movie: Movie, user_preferences: UserPreferences) -> bool:
        """
        Return True when a movie should be BLOCKED for this user.

        A movie is blocked when:
          - the user has NOT confirmed they are 18+ (is_18_plus == False)
          - AND the movie has an adult-only certification (A, S, NC-17, R)
        """
        if user_preferences.is_18_plus:
            return False                        # 18+ user → allow everything
        cert = (movie.certification or "").strip().upper()
        return cert in _ADULT_CERTS

    # ── Genre match ───────────────────────────────────────────────────────────

    def _calculate_genre_match(self, movie_genres: List[str], user_genres: List[str]) -> float:
        """Calculate genre match score (0-1) using Jaccard similarity"""
        if not user_genres or not movie_genres:
            return 0.5  # Neutral score if no preferences

        movie_set = set(movie_genres)
        user_set  = set(user_genres)

        if not movie_set or not user_set:
            return 0.5

        intersection = len(movie_set.intersection(user_set))
        union        = len(movie_set.union(user_set))

        return intersection / union if union > 0 else 0.0

    # ── Aspect match ──────────────────────────────────────────────────────────

    def _calculate_aspect_match(
        self,
        aspect_scores: AspectScores,
        preferred_aspects: Dict[str, float],
    ) -> float:
        """Calculate aspect preference match score (0-1)"""
        if not preferred_aspects:
            return 0.5  # Neutral if no preferences

        total_score  = 0.0
        total_weight = 0.0

        for aspect, preferred_value in preferred_aspects.items():
            if hasattr(aspect_scores, aspect):
                movie_score   = getattr(aspect_scores, aspect)
                weight        = abs(preferred_value)
                total_score  += movie_score * weight
                total_weight += weight

        return total_score / total_weight if total_weight > 0 else 0.5

    # ── Sentiment score ───────────────────────────────────────────────────────

    def _calculate_sentiment_score(self, movie: Movie) -> float:
        """Calculate sentiment score (0-1) from sentiment distribution"""
        if not movie.analysis or not movie.analysis.sentiment_distribution:
            return 0.5

        dist  = movie.analysis.sentiment_distribution
        score = dist.positive - (dist.negative * 0.5)
        return max(0.0, min(1.0, score + 0.5))

    # ── Popularity ────────────────────────────────────────────────────────────

    def _normalize_popularity(self, popularity: float, max_popularity: float = 1000.0) -> float:
        """Normalize popularity score to 0-1"""
        return min(1.0, popularity / max_popularity)

    # ── Main scoring function ─────────────────────────────────────────────────

    def calculate_recommendation_score(
        self,
        movie: Movie,
        user_preferences: UserPreferences,
    ) -> float:
        """
        Calculate final recommendation score using hybrid formula:
          Final Score = 0.4 × Genre Match
                      + 0.3 × Aspect Match
                      + 0.2 × Sentiment
                      + 0.1 × Popularity

        Returns -1.0 (sentinel) if the movie is age-restricted for this user.
        The calling route must skip movies with score == -1.0.
        """
        # ── Age-certification gate ────────────────────────────────────────────
        if self.is_age_restricted(movie, user_preferences):
            return -1.0   # Sentinel: this movie must be excluded

        # ── Component scores ──────────────────────────────────────────────────
        genre_score = self._calculate_genre_match(movie.genres, user_preferences.genres)

        aspect_score = 0.5
        if movie.analysis and movie.analysis.aspect_scores:
            aspect_score = self._calculate_aspect_match(
                movie.analysis.aspect_scores,
                user_preferences.preferred_aspects,
            )

        sentiment_score  = self._calculate_sentiment_score(movie)
        popularity_score = self._normalize_popularity(movie.popularity)

        final_score = (
            0.4 * genre_score
            + 0.3 * aspect_score
            + 0.2 * sentiment_score
            + 0.1 * popularity_score
        )

        return round(final_score, 3)

    def get_recommendations(
        self, 
        movies: List[Movie], 
        user_preferences: UserPreferences,
        watched_movies: List[int] = None,
        limit: int = 10
    ) -> List[RecommendationResponse]:
        """Get personalized movie recommendations"""
        if watched_movies is None:
            watched_movies = []
        
        # Filter out watched movies
        unwatched_movies = [m for m in movies if m.tmdb_id not in watched_movies]
        
        # Calculate scores for all movies
        recommendations = []
        for movie in unwatched_movies:
            score = self.calculate_recommendation_score(movie, user_preferences)

            # Skip blocked movies (sentinel -1.0)
            if score < 0:
                continue
            
            # Filter by minimum sentiment if specified
            if hasattr(user_preferences, 'min_sentiment_score'):
                sentiment_score = self._calculate_sentiment_score(movie)
                if sentiment_score < user_preferences.min_sentiment_score:
                    continue
            
            # Create response
            movie_response = MovieResponse(
                tmdb_id=movie.tmdb_id,
                title=movie.title,
                overview=movie.overview,
                genres=movie.genres,
                popularity=movie.popularity,
                vote_average=movie.vote_average,
                certification=movie.certification,
                poster_path=movie.poster_path,
                aspect_scores=movie.analysis.aspect_scores if movie.analysis else None,
                summary=movie.analysis.summary if movie.analysis else None,
                sentiment_distribution=movie.analysis.sentiment_distribution if movie.analysis else None
            )
            
            recommendations.append(
                RecommendationResponse(
                    movie=movie_response,
                    recommendation_score=score
                )
            )
        
        # Sort by score (descending) and limit
        recommendations.sort(key=lambda x: x.recommendation_score, reverse=True)
        return recommendations[:limit]

# Singleton instance
recommendation_engine = RecommendationEngine()
