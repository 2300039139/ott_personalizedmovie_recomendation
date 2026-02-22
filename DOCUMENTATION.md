# OTT Review Intelligence - Project Documentation

## Project Overview

The **OTT Review Intelligence System** is a comprehensive web application that analyzes multilingual (Hindi-English) movie reviews to provide:
- **Aspect-level sentiment analysis** (story, acting, music, pacing)
- **Personalized movie recommendations**
- **Review summarization and insights**
- **Admin analytics dashboard**

## Architecture

### System Design

```
┌─────────────────────────────────────────────────────────────┐
│                      FRONTEND (Streamlit)                    │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐      │
│  │ Login/Signup │  │User Dashboard│  │Admin Dashboard│      │
│  └──────────────┘  └──────────────┘  └──────────────┘      │
└───────────────────────────┬─────────────────────────────────┘
                            │ HTTP/REST API
┌───────────────────────────┴─────────────────────────────────┐
│                    BACKEND (FastAPI)                         │
│  ┌──────────────────────────────────────────────────────┐   │
│  │ API Routes                                            │   │
│  │  • Auth  • Movies  • Recommendations  • Admin        │   │
│  └──────────────────────────────────────────────────────┘   │
│  ┌──────────────────────────────────────────────────────┐   │
│  │ Services                                              │   │
│  │  • NLP Processor  • Recommendation Engine  • TMDB    │   │
│  └──────────────────────────────────────────────────────┘   │
└───────────────────────────┬─────────────────────────────────┘
                            │
        ┌──────────────────┴──────────────────┐
        │                                     │
┌───────┴────────┐                  ┌────────┴────────┐
│ MongoDB (Local)│                  │  TMDB API       │
│ • Users        │                  │  (External)     │
│ • Movies       │                  └─────────────────┘
│ • Reviews      │
│ • Analysis     │
└────────────────┘
```

### Technology Stack

#### Frontend
- **Framework**: Streamlit 1.41.1
- **Visualization**: Plotly 5.24.1
- **HTTP Client**: Requests
- **Data Handling**: Pandas

#### Backend
- **Framework**: FastAPI 0.115.6
- **Server**: Uvicorn
- **Database**: MongoDB (PyMongo 4.10.1)
- **Authentication**: Python-JOSE (JWT), Passlib (Bcrypt)
- **Configuration**: Pydantic Settings, Python-dotenv

#### NLP & ML
- **Framework**: Transformers (HuggingFace) 4.47.1
- **Deep Learning**: PyTorch 2.5.1
- **Models Used**:
  - `cardiffnlp/twitter-xlm-roberta-base-sentiment` - Multilingual sentiment
  - `facebook/bart-large-cnn` - Summarization
- **Acceleration**: CUDA support (optional, 4GB+ GPU)

#### External APIs
- **TMDB API**: Movie data and reviews

## Features

### User Features

#### 1. Authentication & Preferences
- **Signup/Login**: Secure authentication with JWT tokens
- **Preference Setup**: Set favorite genres, aspect weights, language
- **Profile Management**: Update preferences anytime

#### 2. Personalized Recommendations
- **Hybrid Algorithm**: 
  - 40% Genre Match
  - 30% Aspect Preference Match
  - 20% Sentiment Score
  - 10% Popularity
- **Multiple Views**:
  - Personalized (based on preferences)
  - Trending (popular movies)
  - By Genre (filtered recommendations)

#### 3. Movie Information
- **Detailed Cards**: Poster, overview, genres, ratings
- **Aspect Scores**: Individual scores for story, acting, music, pacing
- **Sentiment Analysis**: Positive/neutral/negative distribution
- **Review Summary**: AI-generated summary from reviews
- **Watch Tracking**: Mark movies as watched

### Admin Features

#### 1. Movie Management
- **Fetch from TMDB**: Import individual movies by ID
- **Bulk Import**: Fetch popular movies (10 at a time)
- **Movie Browser**: View all imported movies

#### 2. NLP Processing
- **Single Processing**: Process one movie's reviews
- **Batch Processing**: Process all unprocessed movies
- **Background Jobs**: Non-blocking processing
- **Progress Tracking**: Monitor processing status

#### 3. Analytics Dashboard
- **Overview Metrics**:
  - Total movies
  - Processed/unprocessed count
  - Total reviews analyzed
- **Aspect Analysis**:
  - Top movies by each aspect (story, acting, music, pacing)
  - Visual charts and rankings
- **Insights**: Data-driven movie insights

#### 4. User Management
- **Grant Admin**: Promote users to admin status
- **User Overview**: View system users

## NLP Pipeline

### 1. Sentiment Analysis
- **Model**: XLM-RoBERTa (multilingual)
- **Languages**: English, Hindi, Code-mixed
- **Output**: Positive/Neutral/Negative probabilities

### 2. Aspect-Level Sentiment
- **Aspects**: Story, Acting, Music, Pacing
- **Method**: Keyword-based extraction + sentiment scoring
- **Keywords**: Multilingual (English + Hindi)
- **Scoring**: Normalized to 0-1 scale

### 3. Review Summarization
- **Model**: BART-Large-CNN
- **Input**: Combined reviews (up to 5)
- **Output**: Concise 30-100 word summary

### 4. Named Entity Recognition
- **Entities**: Actors, Titles
- **Method**: Regex + frequency analysis
- **Output**: Top 10 most mentioned entities

## Database Schema

### Users Collection
```javascript
{
  _id: ObjectId,
  username: String (unique),
  password_hash: String,
  preferences: {
    genres: [String],
    language: String,
    preferred_aspects: {
      story: Number (0-1),
      acting: Number (0-1),
      music: Number (0-1),
      pacing: Number (0-1)
    }
  },
  watched_movies: [Number], // TMDB IDs
  is_admin: Boolean,
  created_at: DateTime
}
```

### Movies Collection
```javascript
{
  _id: ObjectId,
  tmdb_id: Number (unique),
  title: String,
  original_title: String,
  overview: String,
  genres: [String],
  popularity: Number,
  vote_average: Number,
  vote_count: Number,
  release_date: String,
  poster_path: String,
  backdrop_path: String,
  reviews: [
    {
      author: String,
      content: String,
      rating: Number,
      created_at: String
    }
  ],
  analysis: {
    aspect_scores: {
      story: Number (0-1),
      acting: Number (0-1),
      music: Number (0-1),
      pacing: Number (0-1)
    },
    summary: String,
    sentiment_distribution: {
      positive: Number (0-1),
      neutral: Number (0-1),
      negative: Number (0-1)
    },
    ner_entities: {
      actors: [String],
      titles: [String]
    },
    processed_at: DateTime
  },
  created_at: DateTime,
  updated_at: DateTime
}
```

## Recommendation Algorithm

### Formula
```
Score = 0.4 × GenreMatch + 0.3 × AspectMatch + 0.2 × SentimentScore + 0.1 × Popularity
```

### Components

1. **Genre Match** (40%)
   - Jaccard similarity between user's preferred genres and movie genres
   - Range: 0-1

2. **Aspect Match** (30%)
   - Weighted average of aspect scores based on user preferences
   - Higher weight for aspects user cares about more
   - Range: 0-1

3. **Sentiment Score** (20%)
   - Derived from positive-negative balance
   - Formula: `(positive - 0.5 × negative) + 0.5`
   - Range: 0-1

4. **Popularity** (10%)
   - Normalized TMDB popularity score
   - Range: 0-1

### Filtering
- Excludes watched movies
- Applies minimum sentiment threshold if set

## Development Workflow

### Phase 1: Setup ✅
- Project structure
- Database configuration
- Environment setup

### Phase 2: Backend Development ✅
- FastAPI application
- Data models
- Authentication system
- Database integration

### Phase 3: TMDB Integration ✅
- API wrapper
- Movie fetching
- Review retrieval

### Phase 4: NLP Pipeline ✅
- Sentiment analysis
- Aspect extraction
- Summarization
- Named entity recognition

### Phase 5: Recommendation Engine ✅
- Hybrid algorithm
- Scoring logic
- Filtering and ranking

### Phase 6: Frontend Development ✅
- Authentication UI
- User dashboard
- Admin dashboard
- Movie cards and visualizations

### Phase 7: Testing & Integration ✅
- End-to-end testing
- Documentation
- Setup scripts

## Performance Considerations

### GPU Acceleration
- **Recommended**: NVIDIA GPU with 4GB+ VRAM
- **Fallback**: CPU mode (slower but functional)
- **Model Loading**: First-time download ~1-2GB
- **Processing Speed**: 
  - GPU: ~1-2 seconds per movie
  - CPU: ~10-20 seconds per movie

### Optimization
- Background task processing for NLP
- Batch processing support
- Model caching (singleton pattern)
- Database indexing on frequent queries

## Security

### Authentication
- **Password Hashing**: Bcrypt with salt
- **Token-based Auth**: JWT with expiration
- **Secret Key**: Configurable via environment

### API Security
- **CORS**: Configured for local development
- **Authorization**: Bearer token required
- **Admin Routes**: Additional admin check
- **Input Validation**: Pydantic models

## Deployment Notes

### Local Deployment
- MongoDB running locally
- Backend on port 8000
- Frontend on port 8501
- No external hosting required

### Production Considerations (Future)
- Cloud MongoDB (Atlas)
- HTTPS/SSL certificates
- Rate limiting
- Model optimization
- CDN for static assets
- Load balancing

## Limitations & Future Enhancements

### Current Limitations
- No real-time collaborative filtering
- Limited to TMDB reviews
- Simplified NER (regex-based)
- No user-to-user recommendations
- Local deployment only

### Future Enhancements
- Advanced NER with spaCy models
- Multi-language UI
- User review submission
- Social features (sharing, likes)
- Mobile app
- Real-time notifications
- Advanced analytics
- A/B testing for recommendations
- Fine-tuned models for domain-specific sentiment

## Contributing

To extend this project:
1. Follow existing code structure
2. Add tests for new features
3. Update documentation
4. Follow PEP 8 style guide
5. Use type hints

## License

MIT License - Open source for educational purposes

## Contact & Support

For issues or questions:
- Check API documentation at `/docs`
- Review SETUP_GUIDE.md
- Run verify_setup.py for diagnostics
