from pydantic import BaseModel


# -----------------------------
# Register API Response
# -----------------------------
class RegisterResponse(BaseModel):
    message: str
    user_id: str


# -----------------------------
# Recognize API Response
# -----------------------------
class RecognizeResponse(BaseModel):
    name: str
    confidence: float
    mask: str


# -----------------------------
# Error Response
# -----------------------------
class ErrorResponse(BaseModel):
    error: str