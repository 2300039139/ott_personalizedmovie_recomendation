# OTT Review Intelligence - Setup Guide

## Quick Start Guide

### Step 1: Install MongoDB

1. Download MongoDB Community Server from: https://www.mongodb.com/try/download/community
2. Install MongoDB
3. Start MongoDB service:
   - **Windows**: MongoDB should start automatically as a service
   - **Linux/Mac**: Run `mongod` in terminal

### Step 2: Get TMDB API Key

1. Go to https://www.themoviedb.org/
2. Create a free account
3. Navigate to Settings > API
4. Request an API key (choose "Developer" option)
5. Copy your API key

### Step 3: Configure Environment

1. Open the `.env` file in the project root
2. Replace `YOUR_TMDB_API_KEY_HERE` with your actual TMDB API key
3. (Optional) Change the `SECRET_KEY` to a random string for production

### Step 4: Install Dependencies

#### Backend
```bash
cd backend
pip install -r requirements.txt
```

**Note**: The first time you run the NLP processor, it will download transformer models (~1-2GB). This is normal.

#### Frontend
```bash
cd frontend
pip install -r requirements.txt
```

### Step 5: Run the Application

#### Terminal 1 - Start Backend
```bash
cd backend
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

The backend API will be available at: http://localhost:8000
API documentation: http://localhost:8000/docs

#### Terminal 2 - Start Frontend
```bash
cd frontend
streamlit run app.py
```

The frontend will be available at: http://localhost:8501

### Step 6: Initial Setup

1. **Create an account** on the frontend (Sign Up tab)
2. **Create an admin user** by running this in Python/MongoDB:
   ```python
   from pymongo import MongoClient
   client = MongoClient("mongodb://localhost:27017")
   db = client["ott_review_intelligence"]
   db.users.update_one(
       {"username": "YOUR_USERNAME"},
       {"$set": {"is_admin": True}}
   )
   ```
   Replace `YOUR_USERNAME` with your actual username.

3. **Login as admin** and go to Admin Dashboard
4. **Fetch movies** from TMDB (start with "Fetch Popular Movies")
5. **Process reviews** to generate NLP analysis
6. **Get recommendations** on the User Dashboard!

## Usage Tips

### For Users:
- Update your preferences to get better recommendations
- Mark movies as watched to exclude them from recommendations
- Browse by different views: Personalized, Trending, By Genre

### For Admins:
- Fetch movies regularly to keep the database updated
- Process reviews in batches (Process All) for efficiency
- Check analytics to see which aspects users prefer

## Troubleshooting

### MongoDB Connection Error
- Make sure MongoDB is running: `mongod` (Linux/Mac) or check Windows Services
- Verify the connection string in `.env` file

### TMDB API Error
- Verify your API key is correct in `.env`
- Check if you've exceeded the API rate limit (wait a few minutes)

### NLP Models Download
- First run will download models automatically
- Ensure you have ~2GB free disk space
- May take 5-10 minutes depending on internet speed

### GPU Not Detected
- Install PyTorch with CUDA support if you have NVIDIA GPU
- Visit: https://pytorch.org/get-started/locally/
- CPU mode will work but be slower

## System Requirements

- Python 3.8 or higher
- MongoDB 4.4 or higher
- 4GB RAM minimum (8GB recommended)
- 5GB free disk space (for models and data)
- (Optional) NVIDIA GPU with 4GB+ VRAM for faster processing

## Features

✅ Multilingual sentiment analysis (Hindi-English)
✅ Aspect-level scoring (Story, Acting, Music, Pacing)
✅ Review summarization
✅ Named entity recognition
✅ Personalized recommendations
✅ Admin analytics dashboard
✅ TMDB integration

## Tech Stack

- **Frontend**: Streamlit
- **Backend**: FastAPI
- **Database**: MongoDB
- **NLP**: Transformers (HuggingFace), PyTorch
- **API**: TMDB

## Need Help?

Check the API documentation at http://localhost:8000/docs for detailed endpoint information.
