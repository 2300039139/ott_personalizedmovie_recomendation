from pymongo import MongoClient

# Connect to MongoDB
client = MongoClient("mongodb://localhost:27017")
db = client["ott_review_intelligence"]

# Get username to promote
username = input("Enter username to make admin: ")

# Update user to admin
result = db.users.update_one(
    {"username": username},
    {"$set": {"is_admin": True}}
)

if result.matched_count > 0:
    print(f"✓ User '{username}' is now an admin!")
else:
    print(f"✗ User '{username}' not found. Please sign up first.")
