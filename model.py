from sqlalchemy import Boolean, Column, Integer, String, Text
from database import Base,engine
from sqlalchemy.orm import declarative_base


class Document(Base):
    __tablename__ = "documents"

    id = Column(Integer, primary_key=True, index=True)
    title = Column(String(255))
    content = Column(Text)
    sync_content = Column(Boolean, default=False, nullable=False)

from pydantic import BaseModel

class DocumentCreate(BaseModel):
    title: str
    content: str


Base.metadata.create_all(engine)