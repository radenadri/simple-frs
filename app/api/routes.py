import json
from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    UploadFile,
    status,
)
from sqlalchemy.ext.asyncio import AsyncSession
from typing import Optional
from typing import Union

from app.config import settings
from app.database.connection import get_db
from app.services.face_service import FaceService
from app.models.schemas import (
    FaceRecognitionResponse,
    FaceVerificationResponse,
    PaginatedResponse,
    SuccessResponse,
)

router = APIRouter()
face_service = FaceService()


@router.get("/faces", response_model=PaginatedResponse)
async def list_registered_faces(
    db: AsyncSession = Depends(get_db),
    page: int = Query(1),
    per_page: int = Query(10),
    tenant_id: int = Query(None),
):
    """Get list of all registered faces"""
    try:
        faces = await face_service.get_registered_faces(db, page, per_page, tenant_id)
        return faces

    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal server error: {str(e)}",
        )


@router.get("/faces/{person_id}", response_model=dict)
async def list_registered_faces_by_person_id(
    person_id: str, db: AsyncSession = Depends(get_db)
):
    """Get list of all registered faces"""
    try:
        faces = await face_service.get_registered_faces_by_person_id(db, person_id)
        return {
            "message": f"Faces found for person: {person_id}",
            "data": faces,
        }

    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal server error: {str(e)}",
        )


@router.post("/faces/register", response_model=SuccessResponse)
async def register_face(
    db: AsyncSession = Depends(get_db),
    person_id: str = Form(..., description="Unique identifier for the person"),
    tenant_id: int = Form(..., description="Unique identifier for the tenants"),
    name: Optional[str] = Form(None, description="Optional display name"),
    image: UploadFile = File(
        ..., description="Image file to upload", media_type="image/*"
    ),
):
    """Register a new face for recognition"""
    try:
        face_record = await face_service.register_face(
            db=db,
            person_id=person_id,
            tenant_id=tenant_id,
            image=image,
            name=name,
        )

        if face_record:
            return SuccessResponse(
                message=f"Face registered successfully for person: {person_id}",
                data={
                    "id": face_record.id,
                    "person_id": face_record.person_id,
                    "tenant_id": face_record.tenant_id,
                    "name": face_record.name,
                    "file_path": f"{settings.base_url}/static/images/{face_record.tenant_id}/{face_record.file_path}",
                    "file_metadata": json.loads(face_record.file_metadata),
                },
            )
        else:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to register face",
            )

    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal server error: {str(e)}",
        )


@router.post("/faces/recognize")
async def recognize_face(
    db: AsyncSession = Depends(get_db),
    image: UploadFile = File(
        ..., description="Image file to upload", media_type="image/*"
    ),
    threshold: Optional[float] = Form(
        0.6, description="Recognition confidence threshold"
    ),
) -> Union[FaceRecognitionResponse, dict]:
    """Recognize a face from registered faces"""
    try:
        result = await face_service.recognize_face(
            db=db, image=image, threshold=threshold
        )

        if result:
            return result
        else:
            # Return a structured response for unrecognized faces
            return {
                "recognized": False,
                "message": "No matching face found in the registered database",
                "threshold_used": threshold or 0.6,
                "suggestion": "Try lowering the threshold or register this face first",
            }

    except ValueError as e:
        error_msg = str(e)
        if "No face detected" in error_msg:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "error": "No face detected in the image",
                    "message": "Please ensure the image contains a clear, visible face",
                    "suggestions": [
                        "Use a well-lit image",
                        "Ensure the face is clearly visible",
                        "Try a different image format",
                        "Check if the image is not corrupted",
                    ],
                },
            )
        else:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "error": "Image processing error",
                    "message": error_msg,
                    "suggestions": [
                        "Check image format (jpg, png, etc.)",
                        "Ensure image is not corrupted",
                        "Try a smaller image size",
                    ],
                },
            )
    except Exception as e:
        # Log the full error for debugging
        import logging

        logger = logging.getLogger(__name__)
        logger.error(f"Unexpected error in recognize_face: {str(e)}", exc_info=True)

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "error": "Internal server error",
                "message": "An unexpected error occurred while processing the request",
                "suggestions": [
                    "Try again with a different image",
                    "Check if the service is properly configured",
                    "Contact support if the issue persists",
                ],
            },
        )


@router.post("/faces/verify", response_model=FaceVerificationResponse)
async def verify_faces(
    image1: UploadFile = File(
        ..., description="Image file to upload", media_type="image/*"
    ),
    image2: UploadFile = File(
        ..., description="Image file to upload", media_type="image/*"
    ),
):
    """Verify if two faces belong to the same person"""
    try:
        result = await face_service.verify_faces(image1=image1, image2=image2)
        return result

    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal server error: {str(e)}",
        )


@router.delete("/faces/{id}", response_model=SuccessResponse)
async def delete_face(id: int, db: AsyncSession = Depends(get_db)):
    """Delete a registered face"""
    try:
        deleted = await face_service.delete_face(db, id)

        if deleted:
            return SuccessResponse(
                message=f"Face deleted successfully for id: {id}",
                data={"id": id},
            )
        else:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"No face found for id: {id}",
            )

    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal server error: {str(e)}",
        )
