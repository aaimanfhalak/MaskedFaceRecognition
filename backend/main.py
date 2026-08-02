from fastapi import FastAPI
from backend.database import test_connection
from fastapi.middleware.cors import CORSMiddleware

from backend.routes.register import router as register_router
from backend.routes.recognize import router as recognize_router

app = FastAPI(
    title="Masked Face Recognition API",
    description="Backend API for Masked Face Recognition System",
    version="1.0.0"
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
@app.on_event("startup")
def startup():
    test_connection()

@app.get("/")
def home():
    return {
        "status": "success",
        "message": "Masked Face Recognition Backend Running"
    }

app.include_router(
    register_router,
    prefix="/register",
    tags=["Register"]
)

app.include_router(
    recognize_router,
    prefix="/recognize",
    tags=["Recognize"]
)