"""
Script to create an admin user for OTT Review Intelligence system
"""
import sys
from pymongo import MongoClient
from passlib.context import CryptContext

# Password hashing
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

def create_admin_user():
    """Create an admin user"""
    print("=== OTT Review Intelligence - Admin User Setup ===\n")
    
    # Get MongoDB connection
    mongodb_url = input("MongoDB URL [mongodb://localhost:27017]: ").strip() or "mongodb://localhost:27017"
    database_name = input("Database name [ott_review_intelligence]: ").strip() or "ott_review_intelligence"
    
    try:
        client = MongoClient(mongodb_url)
        db = client[database_name]
        users_collection = db["users"]
        
        print("\nConnected to MongoDB successfully!")
        
        # Get admin credentials
        print("\n--- Admin User Details ---")
        username = input("Admin username: ").strip()
        
        if not username:
            print("Error: Username cannot be empty!")
            return
        
        # Check if user already exists
        existing_user = users_collection.find_one({"username": username})
        
        if existing_user:
            print(f"\nUser '{username}' already exists.")
            make_admin = input("Make this user an admin? (y/n): ").strip().lower()
            
            if make_admin == 'y':
                users_collection.update_one(
                    {"username": username},
                    {"$set": {"is_admin": True}}
                )
                print(f"\n✅ User '{username}' is now an admin!")
            else:
                print("Operation cancelled.")
        else:
            # Create new admin user
            from getpass import getpass
            password = getpass("Admin password: ")
            password_confirm = getpass("Confirm password: ")
            
            if password != password_confirm:
                print("\nError: Passwords don't match!")
                return
            
            if len(password) < 6:
                print("\nError: Password must be at least 6 characters!")
                return
            
            # Get preferences
            print("\n--- Admin Preferences (Optional) ---")
            genres_input = input("Favorite genres (comma-separated) [Action,Drama]: ").strip()
            genres = [g.strip() for g in genres_input.split(",")] if genres_input else ["Action", "Drama"]
            
            # Create user document
            user_doc = {
                "username": username,
                "password_hash": pwd_context.hash(password),
                "preferences": {
                    "genres": genres,
                    "language": "en",
                    "preferred_aspects": {
                        "story": 0.7,
                        "acting": 0.6,
                        "direction": 0.5,
                        "music": 0.5,
                        "technical_aspects": 0.5
                    }
                },
                "watched_movies": [],
                "is_admin": True
            }
            
            # Insert user
            users_collection.insert_one(user_doc)
            print(f"\n✅ Admin user '{username}' created successfully!")
        
        print("\n=== Setup Complete ===")
        print("\nYou can now:")
        print("1. Start the backend: cd backend && uvicorn app.main:app --reload")
        print("2. Start the frontend: cd frontend && streamlit run app.py")
        print(f"3. Login as '{username}' with admin privileges")
        
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        print("\nMake sure:")
        print("- MongoDB is running")
        print("- Connection details are correct")
        print("- You have installed dependencies: pip install pymongo passlib bcrypt")
        sys.exit(1)

if __name__ == "__main__":
    try:
        create_admin_user()
    except KeyboardInterrupt:
        print("\n\nOperation cancelled by user.")
        sys.exit(0)
