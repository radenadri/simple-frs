from sqlalchemy import Column, ForeignKey, String, Text, DateTime, Integer, Index
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.sql import func
import json

Base = declarative_base()


class Tenant(Base):
    __tablename__ = "tenants"

    id = Column(Integer, primary_key=True)
    name = Column(String(255), nullable=False)
    domain = Column(String(255), nullable=True)
    created_at = Column(
        DateTime(timezone=True), server_default=func.now(), nullable=True
    )
    updated_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=True,
    )

    __table_args__ = (
        Index("idx_name", "name"),
        Index("idx_created_at", "created_at"),
        Index("idx_updated_at", "updated_at"),
    )

    def __repr__(self):
        return f"<Tenant(id={self.id}, name='{self.name}')>"


class FaceEmbedding(Base):
    __tablename__ = "face_embeddings"

    id = Column(Integer, primary_key=True, autoincrement=True)
    person_id = Column(String(255), unique=True, nullable=False, index=True)
    tenant_id = Column(Integer, ForeignKey("tenants.id"), nullable=False)
    name = Column(String(500), nullable=True)
    embedding = Column(Text, nullable=False)
    created_at = Column(
        DateTime(timezone=True), server_default=func.now(), nullable=True
    )
    updated_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=True,
    )

    __table_args__ = (
        Index("idx_person_id", "person_id"),
        Index("idx_created_at", "created_at"),
        Index("idx_updated_at", "updated_at"),
    )

    def set_embedding(self, embedding_array):
        """Convert numpy array to JSON string for storage"""
        self.embedding = json.dumps(embedding_array.tolist())

    def get_embedding(self):
        """Convert JSON string back to list"""
        return json.loads(self.embedding)

    def __repr__(self):
        return f"<FaceEmbedding(id={self.id}, person_id='{self.person_id}', name='{self.name}')>"
