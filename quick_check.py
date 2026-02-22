"""
Quick check script - verifies basic setup without importing heavy packages
"""
import os
import sys

print("=" * 60)
print("OTT Review Intelligence - Quick Setup Check")
print("=" * 60)
print()

# Check Python version
print(f"Python version: {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")
if sys.version_info >= (3, 8):
    print("[OK] Python version is compatible")
else:
    print("[FAIL] Python 3.8+ required")

print()

# Check files
print("Checking project files...")
required_files = [
    "backend/app/main.py",
    "backend/requirements.txt",
    "frontend/app.py",
    "frontend/requirements.txt",
    ".env",
    "README.md"
]

all_good = True
for file in required_files:
    if os.path.exists(file):
        print(f"  [OK] {file}")
    else:
        print(f"  [MISSING] {file}")
        all_good = False

print()

# Check .env configuration
print("Checking .env configuration...")
if os.path.exists(".env"):
    with open(".env", "r") as f:
        content = f.read()
        if "YOUR_TMDB_API_KEY_HERE" in content:
            print("  [WARN] TMDB API key not set")
            print("  -> Edit .env and add your TMDB API key")
        else:
            print("  [OK] .env appears configured")
else:
    print("  [FAIL] .env file not found")
    all_good = False

print()
print("=" * 60)
if all_good and "YOUR_TMDB_API_KEY_HERE" not in open(".env").read():
    print("[SUCCESS] Basic setup looks good!")
    print()
    print("Next steps:")
    print("1. Install backend: cd backend && pip install -r requirements.txt")
    print("2. Install frontend: cd frontend && pip install -r requirements.txt")
    print("3. Start MongoDB (if not running)")
    print("4. Create admin: python create_admin.py")
    print("5. Start backend: cd backend && uvicorn app.main:app --reload")
    print("6. Start frontend: cd frontend && streamlit run app.py")
else:
    print("[ACTION REQUIRED] Please fix the issues above")
print("=" * 60)
