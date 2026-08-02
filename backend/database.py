from pymongo import MongoClient
from pymongo.errors import ConnectionFailure

# MongoDB Connection URL
MONGO_URI = "mongodb://localhost:27017"

# Create MongoDB Client
client = MongoClient(MONGO_URI)

# Database Name
db = client["masked_face_recognition"]

# Collection Name
users_collection = db["users"]
logs_collection = db["recognition_logs"]


def test_connection():
    try:
        client.admin.command("ping")
        print("✅ MongoDB Connected Successfully!")
    except ConnectionFailure:
        print("❌ Failed to connect to MongoDB.")