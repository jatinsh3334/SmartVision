import os
from pathlib import Path

from dotenv import load_dotenv
from pymongo import MongoClient


# ============================================================
# Locate project root
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

ENV_FILE = BASE_DIR / ".env"


# ============================================================
# Load environment variables
# ============================================================

load_dotenv(ENV_FILE)


# ============================================================
# MongoDB configuration
# ============================================================

# MongoDB Atlas generated this variable as MONGODB_URI
MONGO_URI = os.getenv("MONGODB_URI")

MONGO_DATABASE = os.getenv(
    "MONGO_DATABASE",
    "yolo_vision"
)


# ============================================================
# Validate URI
# ============================================================

if not MONGO_URI:
    raise RuntimeError(
        f"MONGODB_URI not found.\n"
        f"Expected .env at:\n{ENV_FILE}"
    )


# ============================================================
# MongoDB client
# ============================================================

client = MongoClient(
    MONGO_URI,
    serverSelectionTimeoutMS=5000
)


# ============================================================
# Database
# ============================================================

db = client[MONGO_DATABASE]


# ============================================================
# Collections
# ============================================================

detections_collection = db["detections"]

videos_collection = db["videos"]


# ============================================================
# Test MongoDB connection
# ============================================================

def test_connection():

    try:

        client.admin.command("ping")

        print(
            "======================================"
        )

        print(
            "MongoDB connection successful!"
        )

        print(
            f"Database: {MONGO_DATABASE}"
        )

        print(
            "======================================"
        )

        return True

    except Exception as e:

        print(
            "MongoDB connection failed:"
        )

        print(e)

        return False