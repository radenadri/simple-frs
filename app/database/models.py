from sqlalchemy import Column, String, LargeBinary, DateTime, Float
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.sql import func
import json

Base = declarative_base()


class FaceEmbedding(Base):
    __tablename__ = "face_embeddings"

    person_id = Column(String, primary_key=True)
    name = Column(String, nullable=True)
    embedding = Column(LargeBinary, nullable=False)  # Store as JSON bytes
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    def set_embedding(self, embedding_array):
        """Convert numpy array to JSON bytes for storage"""
        self.embedding = json.dumps(embedding_array.tolist()).encode("utf-8")

    def get_embedding(self):
        """Convert JSON bytes back to list"""
        return json.loads(self.embedding.decode("utf-8"))
