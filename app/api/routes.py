from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession
from typing import List

from app.database.connection import get_db
from app.services.face_service import FaceService
from app.models.schemas import (
    FaceRegisterRequest,
    FaceRecognizeRequest,
    FaceVerifyRequest,
    FaceRecognitionResponse,
    FaceVerificationResponse,
    RegisteredFace,
    SuccessResponse,
    ErrorResponse,
)

router = APIRouter()
face_service = FaceService()


@router.post("/faces/register", response_model=SuccessResponse)
async def register_face(
    request: FaceRegisterRequest, db: AsyncSession = Depends(get_db)
):
    """Register a new face for recognition"""
    try:
        success = await face_service.register_face(
            db=db,
            person_id=request.person_id,
            image_base64=request.image,
            name=request.name,
        )

        if success:
            return SuccessResponse(
                message=f"Face registered successfully for person: {request.person_id}",
                data={"person_id": request.person_id, "name": request.name},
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


@router.post("/faces/recognize", response_model=FaceRecognitionResponse)
async def recognize_face(
    request: FaceRecognizeRequest, db: AsyncSession = Depends(get_db)
):
    """Recognize a face from registered faces"""
    try:
        result = await face_service.recognize_face(
            db=db, image_base64=request.image, threshold=request.threshold
        )

        if result:
            return result
        else:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="No matching face found or confidence below threshold",
            )

    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal server error: {str(e)}",
        )


@router.post("/faces/verify", response_model=FaceVerificationResponse)
async def verify_faces(request: FaceVerifyRequest):
    """Verify if two faces belong to the same person"""
    try:
        result = await face_service.verify_faces(
            image1_base64=request.image1, image2_base64=request.image2
        )
        return result

    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal server error: {str(e)}",
        )


@router.get("/faces", response_model=List[RegisteredFace])
async def list_registered_faces(db: AsyncSession = Depends(get_db)):
    """Get list of all registered faces"""
    try:
        faces = await face_service.get_registered_faces(db)
        return faces

    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal server error: {str(e)}",
        )


@router.delete("/faces/{person_id}", response_model=SuccessResponse)
async def delete_face(person_id: str, db: AsyncSession = Depends(get_db)):
    """Delete a registered face"""
    try:
        deleted = await face_service.delete_face(db, person_id)

        if deleted:
            return SuccessResponse(
                message=f"Face deleted successfully for person: {person_id}",
                data={"person_id": person_id},
            )
        else:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"No face found for person: {person_id}",
            )

    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal server error: {str(e)}",
        )
