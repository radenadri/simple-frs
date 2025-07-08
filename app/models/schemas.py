from pydantic import BaseModel
from typing import List, Optional
from datetime import datetime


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
    file_path: str
    file_metadata: Optional[dict] = None
    created_at: datetime
    updated_at: datetime


class ErrorResponse(BaseModel):
    error: str
    detail: str
    status_code: int


class SuccessResponse(BaseModel):
    message: str
    data: Optional[dict] = None


class PaginatedResponse(BaseModel):
    page: int
    per_page: int
    total: int
    total_pages: int
    data: List[dict] = []
