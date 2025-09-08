from fastapi import FastAPI, Request, HTTPException, Depends, Header, Response
from pydantic import BaseModel
from typing import Optional, List
from datetime import datetime
import os
from sqlalchemy import create_engine, Column, Integer, String, DateTime, Text, JSON
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
import pandas as pd

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./harmwatch.db")
API_KEY = os.getenv("HARMWATCH_API_KEY", "demo-api-key")

engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False} if "sqlite" in DATABASE_URL else {})
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
Base = declarative_base()

class PostRecord(Base):
    __tablename__ = "posts"
    id = Column(Integer, primary_key=True, index=True)
    post_id = Column(String, index=True)
    user_id = Column(String, index=True)
    timestamp = Column(DateTime)
    post_text = Column(Text)
    hashtags = Column(String)
    category = Column(String)
    sentiment = Column(String)
    likes = Column(String)
    comments = Column(String)
    shares = Column(String)
    source_url = Column(String)
    raw = Column(JSON, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

Base.metadata.create_all(bind=engine)

app = FastAPI(title="HarmWatch Backend")

class IngestPayload(BaseModel):
    post_id: Optional[str]
    user_id: Optional[str]
    timestamp: Optional[str]
    post_text: Optional[str]
    hashtags: Optional[List[str]] = []
    likes: Optional[str] = ""
    comments: Optional[str] = ""
    shares: Optional[str] = ""
    source_url: Optional[str] = ""
    class Config:
        extra = "allow"

def check_api_key(x_api_key: Optional[str] = Header(None)):
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Unauthorized")
    return True

def predict_category_and_sentiment(text: str, meta: dict):
    if not text:
        return "Unknown", "Neutral"
    t = text.lower()
    if "scam" in t or "bit.ly" in t:
        return "Scam/Phishing", "Negative"
    if "kill yourself" in t or "die" in t:
        return "Mental Health", "Negative"
    if "love" in t or "congrats" in t:
        return "Positive", "Positive"
    return "Other", "Neutral"

@app.post("/ingest")
async def ingest(payload: IngestPayload, authorized: bool = Depends(check_api_key)):
    s = SessionLocal()
    try:
        ts = None
        if payload.timestamp:
            try:
                ts = datetime.fromisoformat(payload.timestamp)
            except:
                try:
                    ts = datetime.utcfromtimestamp(float(payload.timestamp))
                except:
                    ts = datetime.utcnow()
        category, sentiment = predict_category_and_sentiment(payload.post_text or "", payload.dict())
        rec = PostRecord(
            post_id = payload.post_id or "",
            user_id = payload.user_id or "",
            timestamp = ts or datetime.utcnow(),
            post_text = payload.post_text or "",
            hashtags = ",".join(payload.hashtags or []),
            category = category,
            sentiment = sentiment,
            likes = payload.likes or "",
            comments = payload.comments or "",
            shares = payload.shares or "",
            source_url = payload.source_url or "",
            raw = payload.dict()
        )
        s.add(rec)
        s.commit()
        s.refresh(rec)
        return {"status":"ok","id":rec.id,"category":category,"sentiment":sentiment}
    except Exception as e:
        s.rollback()
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        s.close()

@app.get("/export_csv")
def export_csv(api_key: Optional[str] = Header(None)):
    if api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Unauthorized")
    s = SessionLocal()
    try:
        qs = s.query(PostRecord).all()
        rows = []
        for r in qs:
            rows.append({
                "post_id": r.post_id,
                "user_id": r.user_id,
                "timestamp": r.timestamp.isoformat() if r.timestamp else "",
                "post_text": r.post_text,
                "hashtags": r.hashtags,
                "category": r.category,
                "sentiment": r.sentiment,
                "likes": r.likes,
                "comments": r.comments,
                "shares": r.shares,
                "source_url": r.source_url
            })
        df = pd.DataFrame(rows)
        csv_bytes = df.to_csv(index=False).encode("utf-8")
        return Response(content=csv_bytes, media_type="text/csv",
                        headers={"Content-Disposition": f"attachment; filename=harmwatch_export.csv"})
    finally:
        s.close()

@app.get("/health")
def health():
    return {"status":"ok"}
