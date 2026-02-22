# API Reference - OTT Review Intelligence

Base URL: `http://localhost:8000`

## Authentication Endpoints

### Signup
```http
POST /api/auth/signup
Content-Type: application/json

{
  "username": "string",
  "password": "string",
  "preferences": {
    "genres": ["Action", "Drama"],
    "language": "en",
    "preferred_aspects": {
      "story": 0.7,
      "acting": 0.6,
      "direction": 0.5,
      "music": 0.5,
      "technical_aspects": 0.5
    }
  }
}

Response: {
  "access_token": "string",
  "token_type": "bearer"
}
```

### Login
```http
POST /api/auth/login
Content-Type: application/x-www-form-urlencoded

username=your_username&password=your_password

Response: {
  "access_token": "string",
  "token_type": "bearer"
}
```

### Get Current User
```http
GET /api/auth/me
Authorization: Bearer <token>

Response: {
  "username": "string",
  "preferences": {...},
  "watched_movies": [123, 456],
  "is_admin": false
}
```

### Update Preferences
```http
PUT /api/auth/preferences
Authorization: Bearer <token>
Content-Type: application/json

{
  "genres": ["Thriller", "Sci-Fi"],
  "language": "en",
  "preferred_aspects": {
    "story": 0.8,
    "acting": 0.7,
    "direction": 0.5,
    "music": 0.4,
    "technical_aspects": 0.6
  }
}
```

## Movie Endpoints

### Get All Movies
```http
GET /api/movies?skip=0&limit=20
Authorization: Bearer <token>

Response: [
  {
    "tmdb_id": 550,
    "title": "Fight Club",
    "genres": ["Drama"],
    "popularity": 123.45,
    "vote_average": 8.4,
    "poster_path": "/path/to/poster.jpg",
    "aspect_scores": {
      "story": 0.85,
      "acting": 0.92,
      "direction": 0.80,
      "music": 0.78,
      "technical_aspects": 0.88
    },
    "aspect_counts": {
      "story": 15,
      "acting": 23,
      "direction": 5,
      "music": 12,
      "technical_aspects": 4
    },
    "summary": "Review summary...",
    "sentiment_distribution": {
      "positive": 0.75,
      "neutral": 0.15,
      "negative": 0.10
    }
  }
]
```

### Get Movie by ID
```http
GET /api/movies/{tmdb_id}
Authorization: Bearer <token>
```

### Mark as Watched
```http
POST /api/movies/watched/{tmdb_id}
Authorization: Bearer <token>

Response: {
  "message": "Movie marked as watched"
}
```

### Search Movies
```http
GET /api/movies/search/query?q=inception
Authorization: Bearer <token>
```

## Recommendation Endpoints

### Get Personalized Recommendations
```http
GET /api/recommendations?limit=10
Authorization: Bearer <token>

Response: [
  {
    "movie": {...},
    "recommendation_score": 0.875
  }
]
```

### Get Recommendations by Genre
```http
GET /api/recommendations/by-genre/{genre}?limit=10
Authorization: Bearer <token>
```

### Get Trending Recommendations
```http
GET /api/recommendations/trending?limit=10
Authorization: Bearer <token>
```

## Admin Endpoints

### Fetch Movie from TMDB
```http
POST /api/admin/movies/fetch/{tmdb_id}
Authorization: Bearer <admin_token>

Response: {
  "message": "Movie fetched successfully",
  "tmdb_id": 550,
  "title": "Fight Club",
  "reviews_count": 5
}
```

### Fetch Popular Movies
```http
POST /api/admin/movies/fetch-popular?page=1
Authorization: Bearer <admin_token>

Response: {
  "message": "Popular movies fetched",
  "fetched": 8,
  "skipped": 2
}
```

### Process Movie Reviews
```http
POST /api/admin/movies/process/{tmdb_id}
Authorization: Bearer <admin_token>

Response: {
  "message": "Review processing started",
  "tmdb_id": 550
}
```

### Process All Movies
```http
POST /api/admin/movies/process-all
Authorization: Bearer <admin_token>

Response: {
  "message": "Processing started for 15 movies"
}
```

### Get Analytics Overview
```http
GET /api/admin/analytics/overview
Authorization: Bearer <admin_token>

Response: {
  "total_movies": 50,
  "processed_movies": 35,
  "unprocessed_movies": 15,
  "total_reviews": 175
}
```

### Get Top Movies by Aspect
```http
GET /api/admin/analytics/top-aspects?aspect=story&limit=10
Authorization: Bearer <admin_token>

Response: [
  {
    "tmdb_id": 550,
    "title": "Fight Club",
    "score": 0.92
  }
]
```

### Make User Admin
```http
POST /api/admin/users/make-admin/{username}
Authorization: Bearer <admin_token>

Response: {
  "message": "User john is now an admin"
}
```

## Common TMDB IDs for Testing

- 550: Fight Club
- 13: Forrest Gump
- 278: The Shawshank Redemption
- 680: Pulp Fiction
- 155: The Dark Knight
- 27205: Inception
- 299536: Avengers: Infinity War
- 19404: Dilwale Dulhania Le Jayenge
- 447404: Pokémon Detective Pikachu

## Error Responses

### 401 Unauthorized
```json
{
  "detail": "Could not validate credentials"
}
```

### 403 Forbidden
```json
{
  "detail": "Admin access required"
}
```

### 404 Not Found
```json
{
  "detail": "Movie not found"
}
```

### 500 Internal Server Error
```json
{
  "detail": "Error processing request"
}
```

## Rate Limits

- TMDB API: 40 requests per 10 seconds
- Backend API: No rate limits (local deployment)

## Interactive Documentation

Visit http://localhost:8000/docs for interactive Swagger UI documentation where you can test all endpoints directly.
