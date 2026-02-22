# OTT Review Intelligence System

A multilingual review intelligence system for OTT platforms that analyzes Hindi-English code-mixed reviews to provide aspect-level sentiment analysis, personalized recommendations, and analytics dashboards.

## Features

- **Multilingual NLP Pipeline**: Sentiment analysis, aspect-level sentiment, NER, and summarization
- **Personalized Recommendations**: Hybrid recommendation system based on user preferences
- **Admin Analytics**: Dashboard for viewing trends, aspect scores, and review insights
- **TMDB Integration**: Fetch and store movie data from TMDB API

## Tech Stack

- **Frontend**: Streamlit
- **Backend**: FastAPI
- **Database**: MongoDB (Local)
- **NLP**: Transformers (HuggingFace), spaCy
- **External API**: TMDB API

## Project Structure

```
ott-review-intelligence/
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py
│   │   ├── config.py
│   │   ├── database.py
│   │   ├── models/
│   │   │   ├── __init__.py
│   │   │   ├── user.py
│   │   │   └── movie.py
│   │   ├── routes/
│   │   │   ├── __init__.py
│   │   │   ├── auth.py
│   │   │   ├── movies.py
│   │   │   ├── admin.py
│   │   │   └── recommendations.py
│   │   ├── services/
│   │   │   ├── __init__.py
│   │   │   ├── tmdb_service.py
│   │   │   ├── nlp_processor.py
│   │   │   └── recommendation_engine.py
│   │   └── utils/
│   │       ├── __init__.py
│   │       └── security.py
│   └── requirements.txt
├── frontend/
│   ├── app.py
│   ├── pages/
│   │   ├── 1_user_dashboard.py
│   │   └── 2_admin_dashboard.py
│   └── requirements.txt
├── .env.example
└── README.md
```

## Setup Instructions

### Prerequisites

- Python 3.8+
- MongoDB installed and running locally
- NVIDIA GPU with 4GB+ VRAM (for NLP models)
- TMDB API Key

### Installation

1. **Clone or navigate to the project directory**

2. **Install MongoDB** (if not already installed)
   - Download from: https://www.mongodb.com/try/download/community
   - Start MongoDB service

3. **Set up environment variables**
   ```bash
   cp .env.example .env
   # Edit .env and add your TMDB API key
   ```

4. **Install Backend Dependencies**
   ```bash
   cd backend
   pip install -r requirements.txt
   ```

5. **Install Frontend Dependencies**
   ```bash
   cd ../frontend
   pip install -r requirements.txt
   ```

### Running the Application

1. **Start MongoDB** (if not running)
   ```bash
   mongod
   ```

2. **Start Backend Server**
   ```bash
   cd backend
   uvicorn app.main:app --reload --port 8000
   ```

3. **Start Frontend (in a new terminal)**
   ```bash
   cd frontend
   streamlit run app.py
   ```

4. **Access the Application**
   - Frontend: http://localhost:8501
   - Backend API Docs: http://localhost:8000/docs

## User Guide

### Normal User

1. **Signup**: Create account with preferences (genres, aspects, language)
2. **Login**: Access personalized recommendations
3. **Browse**: View recommended movies with summaries and sentiment scores
4. **Mark Watched**: Track watched movies for better recommendations

### Admin User

1. **Fetch Movies**: Import movies from TMDB API
2. **Process Reviews**: Trigger NLP analysis on reviews
3. **View Analytics**: Access dashboards showing:
   - Aspect-level sentiment scores
   - Review summaries
   - Named entities (actors, titles)
   - Sentiment distribution trends

## Recommendation Formula

```
Final Score = 0.4 × Genre Match + 0.3 × Preferred Aspect Score + 0.2 × Sentiment Score + 0.1 × Popularity
```

## Development Phases

- [x] Phase 1: Backend + Database setup
- [x] Phase 2: TMDB Integration
- [x] Phase 3: NLP Pipeline Implementation
- [x] Phase 4: Recommendation Engine
- [x] Phase 5: Streamlit Frontend Development
- [x] Phase 6: Testing and Final Integration

## License

MIT License
