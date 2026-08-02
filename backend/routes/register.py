import os
import shutil
import subprocess
import sys

from fastapi import APIRouter, UploadFile, File, Form, HTTPException

from backend.schemas import RegisterResponse
from backend.database import users_collection

router = APIRouter()


@router.post("/", response_model=RegisterResponse)
async def register_user(
    name: str = Form(...),
    image: UploadFile = File(...)
):

    name = name.strip()

    # Check if user already exists
    existing_user = users_collection.find_one({"name": name})

    if existing_user:
        raise HTTPException(
            status_code=400,
            detail="User already exists"
        )

    # Create folder
    user_folder = os.path.join("images", "registered", name)
    os.makedirs(user_folder, exist_ok=True)

    # Save image
    image_path = os.path.join(user_folder, image.filename)

    with open(image_path, "wb") as buffer:
        shutil.copyfileobj(image.file, buffer)

    # Store in MongoDB
    users_collection.insert_one({
        "name": name,
        "folder": user_folder
    })

    # Generate embeddings
    subprocess.run([sys.executable, "register.py"])

    return RegisterResponse(
        message="User Registered Successfully",
        user_id=name
    )