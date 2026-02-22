from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.config import settings
from app.database import initialize_database
from app.routes import auth, movies, admin, recommendations

# Create FastAPI app
app = FastAPI(
    title="OTT Review Intelligence API",
    description="API for multilingual review intelligence and personalized recommendations",
    version="1.0.0",
    debug=settings.debug
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify exact origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(auth.router)
app.include_router(movies.router)
app.include_router(admin.router)
app.include_router(recommendations.router)

@app.on_event("startup")
async def startup_event():
    """Initialize database on startup"""
    print("Starting OTT Review Intelligence API...")
    initialize_database()
    print("Database initialized")

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "OTT Review Intelligence API",
        "version": "1.0.0",
        "docs": "/docs",
        "status": "running"
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
