#!/usr/bin/env python3
"""
Verification script to check if the OTT Review Intelligence system is properly set up
"""
import sys
import os

def check_python_version():
    """Check Python version"""
    print("Checking Python version...", end=" ")
    if sys.version_info >= (3, 8):
        print(f"[OK] Python {sys.version_info.major}.{sys.version_info.minor}")
        return True
    else:
        print(f"[FAIL] Python {sys.version_info.major}.{sys.version_info.minor} (Need 3.8+)")
        return False

def check_env_file():
    """Check if .env file exists and has TMDB API key"""
    print("Checking .env file...", end=" ")
    if os.path.exists(".env"):
        with open(".env", "r") as f:
            content = f.read()
            if "YOUR_TMDB_API_KEY_HERE" in content:
                print("[WARN] .env exists but needs TMDB API key")
                return False
            else:
                print("[OK] .env configured")
                return True
    else:
        print("[FAIL] .env file not found")
        return False

def check_mongodb():
    """Check MongoDB connection"""
    print("Checking MongoDB connection...", end=" ")
    try:
        from pymongo import MongoClient
        client = MongoClient("mongodb://localhost:27017", serverSelectionTimeoutMS=2000)
        client.server_info()
        print("[OK] MongoDB is running")
        return True
    except Exception as e:
        print(f"[FAIL] MongoDB not accessible ({str(e)[:50]}...)")
        return False

def check_backend_dependencies():
    """Check backend dependencies"""
    print("Checking backend dependencies...", end=" ")
    required = ["fastapi", "pymongo", "transformers", "torch", "pydantic", "passlib"]
    missing = []
    
    for package in required:
        try:
            __import__(package)
        except ImportError:
            missing.append(package)
    
    if missing:
        print(f"[FAIL] Missing: {', '.join(missing)}")
        return False
    else:
        print("[OK] All backend packages installed")
        return True

def check_frontend_dependencies():
    """Check frontend dependencies"""
    print("Checking frontend dependencies...", end=" ")
    required = ["streamlit", "requests", "plotly", "pandas"]
    missing = []
    
    for package in required:
        try:
            __import__(package)
        except ImportError:
            missing.append(package)
    
    if missing:
        print(f"[FAIL] Missing: {', '.join(missing)}")
        return False
    else:
        print("[OK] All frontend packages installed")
        return True

def check_directory_structure():
    """Check if all required directories and files exist"""
    print("Checking directory structure...", end=" ")
    required_paths = [
        "backend/app/main.py",
        "backend/requirements.txt",
        "frontend/app.py",
        "frontend/requirements.txt",
        "README.md"
    ]
    
    missing = []
    for path in required_paths:
        if not os.path.exists(path):
            missing.append(path)
    
    if missing:
        print(f"[FAIL] Missing: {', '.join(missing)}")
        return False
    else:
        print("[OK] All files present")
        return True

def main():
    print("=" * 60)
    print("OTT Review Intelligence - System Verification")
    print("=" * 60)
    print()
    
    checks = [
        check_python_version(),
        check_directory_structure(),
        check_env_file(),
        check_backend_dependencies(),
        check_frontend_dependencies(),
        check_mongodb()
    ]
    
    print()
    print("=" * 60)
    
    if all(checks):
        print("[SUCCESS] All checks passed! System is ready to run.")
        print()
        print("Next steps:")
        print("1. Run: cd backend && uvicorn app.main:app --reload")
        print("2. Run: cd frontend && streamlit run app.py")
        print("3. Or use: python start.bat (Windows)")
    else:
        print("[ERROR] Some checks failed. Please review the errors above.")
        print()
        print("Common fixes:")
        print("- Install dependencies: pip install -r backend/requirements.txt")
        print("- Install dependencies: pip install -r frontend/requirements.txt")
        print("- Start MongoDB: mongod")
        print("- Configure .env file with your TMDB API key")
    
    print("=" * 60)

if __name__ == "__main__":
    main()
