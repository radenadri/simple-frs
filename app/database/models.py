from sqlalchemy import (
    Boolean,
    Column,
    ForeignKey,
    Index,
    String,
    Text,
    DateTime,
    Integer,
)
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
import json

Base = declarative_base()


class Tenant(Base):
    __tablename__ = "tenants"

    id = Column(Integer, primary_key=True)
    name = Column(String(255), nullable=False)
    code = Column(String(255), nullable=False, unique=True)
    description = Column(String(255), nullable=True)
    domain = Column(String(255), nullable=True)
    is_active = Column(Boolean, nullable=False, default=1)
    settings = Column(Text, nullable=True)
    created_at = Column(
        DateTime(timezone=True), server_default=func.now(), nullable=True
    )
    updated_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=True,
    )

    __table_args__ = (Index("ix_tenant_code", "code"),)

    face_embeddings = relationship(
        "FaceEmbedding", back_populates="tenant", cascade="all, delete-orphan"
    )

    def set_settings(self, settings_dict):
        """Convert settings dict to JSON string"""
        self.settings = json.dumps(settings_dict) if settings_dict else None

    def get_settings(self):
        """Convert JSON string back to dict"""
        return json.loads(self.settings) if self.settings else {}

    @property
    def active(self):
        """Get boolean active status"""
        return self.is_active == "true"

    @active.setter
    def active(self, value):
        """Set boolean active status"""
        self.is_active = "true" if value else "false"

    def __repr__(self):
        return f"<Tenant(id={self.id}, code='{self.code}', name='{self.name}')>"


class FaceEmbedding(Base):
    __tablename__ = "face_embeddings"

    id = Column(Integer, primary_key=True, autoincrement=True)
    person_id = Column(String(255), nullable=False, index=True)
    tenant_id = Column(Integer, ForeignKey("tenants.id"), nullable=False)
    name = Column(String(500), nullable=True)
    embedding = Column(Text, nullable=False)
    file_path = Column(String(255), nullable=True)
    file_metadata = Column(Text, nullable=True)
    person_metadata = Column(Text, nullable=True)
    created_at = Column(
        DateTime(timezone=True), server_default=func.now(), nullable=True
    )
    updated_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=True,
    )

    tenant = relationship("Tenant", back_populates="face_embeddings")

    def set_embedding(self, embedding_array):
        """Convert numpy array to JSON string for storage"""
        self.embedding = json.dumps(embedding_array.tolist())

    def get_embedding(self):
        """Convert JSON string back to list"""
        return json.loads(self.embedding)

    def __repr__(self):
        return f"<FaceEmbedding(id={self.id}, person_id='{self.person_id}', name='{self.name}')>"
