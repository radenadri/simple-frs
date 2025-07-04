from pydantic import BaseModel, Field
from typing import Optional
from datetime import datetime


class FaceRegisterRequest(BaseModel):
    person_id: str = Field(..., description="Unique identifier for the person")
    tenant_id: int = Field(..., description="Unique identifier for the tenants")
    image: str = Field(..., description="Base64 encoded image")
    name: Optional[str] = Field(None, description="Optional display name")


class FaceRecognizeRequest(BaseModel):
    image: str = Field(..., description="Base64 encoded image to recognize")
    threshold: Optional[float] = Field(
        0.6, description="Recognition confidence threshold"
    )


class FaceVerifyRequest(BaseModel):
    image1: str = Field(..., description="Base64 encoded first image")
    image2: str = Field(..., description="Base64 encoded second image")


class FaceRecognitionResponse(BaseModel):
    person_id: str
    tenant_id: int
    name: Optional[str]
    confidence: float
    distance: float


class UnrecognizedFaceResponse(BaseModel):
    recognized: bool = False
    message: str
    threshold_used: float
    registered_faces_count: int
    suggestion: str
    best_confidence: Optional[float] = None
    best_distance: Optional[float] = None


class FaceVerificationResponse(BaseModel):
    verified: bool
    confidence: float
    distance: float
    threshold: float


class RegisteredFace(BaseModel):
    person_id: str
    tenant_id: int
    name: Optional[str]
    created_at: datetime
    updated_at: datetime


class ErrorResponse(BaseModel):
    error: str
    detail: str
    status_code: int


class SuccessResponse(BaseModel):
    message: str
    data: Optional[dict] = None
