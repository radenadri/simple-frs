import base64
import io
import numpy as np
from PIL import Image
import cv2
from deepface import DeepFace
from typing import List, Optional
import logging
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, delete
from app.database.models import FaceEmbedding, Tenant
from app.models.schemas import FaceRecognitionResponse, FaceVerificationResponse
from app.config import settings

logger = logging.getLogger(__name__)


class FaceService:
    def __init__(self):
        self.model_name = settings.deepface_model  # Lightweight model for CPU
        self.detector_backend = settings.deepface_detector  # Fast detector
        self.distance_metric = settings.deepface_distance_metric
        self.enforce_detection = settings.deepface_enforce_detection
        self.threshold = settings.default_threshold

    async def initialize(self):
        """Initialize the service by pre-loading models"""
        try:
            # Pre-load models by running a dummy recognition
            dummy_img = np.ones((224, 224, 3), dtype=np.uint8) * 128
            DeepFace.represent(
                img_path=dummy_img,
                model_name=self.model_name,
                detector_backend=self.detector_backend,
                enforce_detection=self.enforce_detection,
            )
            logger.info("Face recognition models loaded successfully")
        except Exception as e:
            logger.error(f"Failed to initialize face service: {e}")
            raise

    def decode_base64_image(self, base64_string: str) -> np.ndarray:
        """Decode base64 string to numpy array"""
        try:
            # Remove data URL prefix if present
            if base64_string.startswith("data:image"):
                base64_string = base64_string.split(",")[1]

            # Decode base64
            image_data = base64.b64decode(base64_string)
            image = Image.open(io.BytesIO(image_data))

            # Convert to RGB if necessary
            if image.mode != "RGB":
                image = image.convert("RGB")

            # Convert to numpy array
            img_array = np.array(image)
            return img_array
        except Exception as e:
            raise ValueError(f"Invalid image data: {e}")

    def preprocess_image(self, img_array: np.ndarray) -> np.ndarray:
        """Preprocess image for face recognition"""
        # Resize image if too large (for performance)
        height, width = img_array.shape[:2]
        max_size = 800

        if max(height, width) > max_size:
            if height > width:
                new_height = max_size
                new_width = int(width * (max_size / height))
            else:
                new_width = max_size
                new_height = int(height * (max_size / width))

            img_array = cv2.resize(img_array, (new_width, new_height))

        return img_array

    def extract_face_embedding(self, img_array: np.ndarray) -> np.ndarray:
        """Extract face embedding from image"""
        try:
            img_array = self.preprocess_image(img_array)

            # Extract face embedding
            embeddings = DeepFace.represent(
                img_path=img_array,
                model_name=self.model_name,
                detector_backend=self.detector_backend,
                enforce_detection=self.enforce_detection,
            )

            if not embeddings:
                raise ValueError("No face detected in the image")

            # Return first face embedding
            return np.array(embeddings[0]["embedding"])

        except Exception as e:
            if "Face could not be detected" in str(e):
                raise ValueError("No face detected in the image")
            raise ValueError(f"Failed to extract face embedding: {e}")

    def calculate_distance(
        self, embedding1: np.ndarray, embedding2: np.ndarray
    ) -> float:
        """Calculate cosine distance between two embeddings"""
        if self.distance_metric == "cosine":
            # Cosine distance
            dot_product = np.dot(embedding1, embedding2)
            norm1 = np.linalg.norm(embedding1)
            norm2 = np.linalg.norm(embedding2)

            if norm1 == 0 or norm2 == 0:
                return 1.0

            cosine_similarity = dot_product / (norm1 * norm2)
            return 1 - cosine_similarity
        else:
            # Euclidean distance
            return np.linalg.norm(embedding1 - embedding2)

    async def register_face(
        self,
        db: AsyncSession,
        person_id: str,
        tenant_id: int,
        image_base64: str,
        name: Optional[str] = None,
    ) -> bool:
        """Register a new face in the database"""
        try:
            # Check if tenant exists
            tenant = await db.execute(select(Tenant).where(Tenant.id == tenant_id))
            tenant = tenant.scalar_one_or_none()

            if not tenant:
                raise ValueError("Tenant not found")

            # Decode and process image
            img_array = self.decode_base64_image(image_base64)
            embedding = self.extract_face_embedding(img_array)

            # Check if person already exists
            result = await db.execute(
                select(FaceEmbedding).where(FaceEmbedding.person_id == person_id)
            )
            existing_face = result.scalar_one_or_none()

            if existing_face:
                # Update existing face
                existing_face.set_embedding(embedding)
                if name:
                    existing_face.name = name
            else:
                # Create new face record
                face_record = FaceEmbedding(
                    person_id=person_id, tenant_id=tenant_id, name=name
                )
                face_record.set_embedding(embedding)
                db.add(face_record)

            await db.commit()
            return True

        except Exception as e:
            await db.rollback()
            raise ValueError(f"Failed to register face: {e}")

    async def recognize_face(
        self, db: AsyncSession, image_base64: str, threshold: Optional[float] = None
    ) -> Optional[FaceRecognitionResponse]:
        """Recognize a face from registered faces"""
        try:
            if threshold is None:
                threshold = self.threshold

            # Extract embedding from input image
            img_array = self.decode_base64_image(image_base64)
            input_embedding = self.extract_face_embedding(img_array)

            # Get all registered faces
            result = await db.execute(select(FaceEmbedding))
            registered_faces = result.scalars().all()

            if not registered_faces:
                logger.info("No registered faces found in database")
                return None

            best_match = None
            best_distance = float("inf")
            best_confidence = 0.0

            # Compare with all registered faces
            for face_record in registered_faces:
                try:
                    stored_embedding = np.array(face_record.get_embedding())
                    distance = self.calculate_distance(
                        input_embedding, stored_embedding
                    )
                    confidence = max(0, 1 - distance)

                    logger.debug(
                        f"Comparing with {face_record.person_id}: distance={distance:.3f}, confidence={confidence:.3f}"
                    )

                    if distance < best_distance:
                        best_distance = distance
                        best_confidence = confidence
                        if confidence >= threshold:
                            best_match = face_record

                except Exception as e:
                    logger.warning(
                        f"Error comparing with face {face_record.person_id}: {e}"
                    )
                    continue

            logger.info(
                f"Best match: distance={best_distance:.3f}, confidence={best_confidence:.3f}, threshold={threshold}"
            )

            if best_match and best_confidence >= threshold:
                return FaceRecognitionResponse(
                    person_id=best_match.person_id,
                    tenant_id=best_match.tenant_id,
                    name=best_match.name,
                    confidence=best_confidence,
                    distance=best_distance,
                )

            # Log detailed information for debugging
            logger.info(
                f"No match found above threshold. Best confidence: {best_confidence:.3f}, Required: {threshold}"
            )
            return None

        except Exception as e:
            logger.error(f"Error in recognize_face: {str(e)}", exc_info=True)
            raise ValueError(f"Failed to recognize face: {e}")

    async def get_registered_faces_count(self, db: AsyncSession) -> int:
        """Get count of registered faces"""
        try:
            result = await db.execute(select(FaceEmbedding))
            faces = result.scalars().all()
            return len(faces)
        except Exception as e:
            logger.error(f"Error getting registered faces count: {e}")
            return 0

    async def verify_faces(
        self, image1_base64: str, image2_base64: str
    ) -> FaceVerificationResponse:
        """Verify if two faces belong to the same person"""
        try:
            # Extract embeddings from both images
            img1_array = self.decode_base64_image(image1_base64)
            img2_array = self.decode_base64_image(image2_base64)

            embedding1 = self.extract_face_embedding(img1_array)
            embedding2 = self.extract_face_embedding(img2_array)

            # Calculate distance and confidence
            distance = self.calculate_distance(embedding1, embedding2)
            confidence = max(0, 1 - distance)
            verified = confidence >= self.threshold

            return FaceVerificationResponse(
                verified=verified,
                confidence=confidence,
                distance=distance,
                threshold=self.threshold,
            )

        except Exception as e:
            raise ValueError(f"Failed to verify faces: {e}")

    async def get_registered_faces(self, db: AsyncSession) -> List[dict]:
        """Get list of all registered faces"""
        result = await db.execute(select(FaceEmbedding))
        faces = result.scalars().all()

        return [
            {
                "person_id": face.person_id,
                "name": face.name,
                "created_at": face.created_at,
                "updated_at": face.updated_at,
            }
            for face in faces
        ]

    async def delete_face(self, db: AsyncSession, person_id: str) -> bool:
        """Delete a registered face"""
        try:
            result = await db.execute(
                delete(FaceEmbedding).where(FaceEmbedding.person_id == person_id)
            )
            await db.commit()
            return result.rowcount > 0
        except Exception as e:
            await db.rollback()
            raise ValueError(f"Failed to delete face: {e}")
