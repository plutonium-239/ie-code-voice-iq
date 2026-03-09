import sys
from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
import orjson
from sqlalchemy import create_engine, Column, Integer, String, Float, Boolean, JSON
from sqlalchemy.orm import declarative_base, sessionmaker, Session
from pydantic import BaseModel
from typing import List, Optional, Tuple
import os
import json
from dotenv import load_dotenv
from autolabel import S3, Gem
from text_iq.client import GeminiClient, TokenUsage, b64_encode
import boto3
import asyncio

from text_iq.defs import TranscribedSegment

from loguru import logger

logger.remove()
logger.add(
	sys.stderr,
	format="<dim>{time:YYYY-MM-DD HH:mm:ss zz} [{name}:{function}]</> <level>{level.name:.4} {message}</>",
)

load_dotenv()

# --- Configuration & DB Setup ---
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://user:password@localhost/dbname")

engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

app = FastAPI()
app.add_middleware(
	CORSMiddleware,
	allow_origins=["*"], # In production, restrict this to your frontend domain
	allow_credentials=True,
	allow_methods=["*"],
	allow_headers=["*"],
)

model_name = 'gemini-3.1-pro-preview'

# --- Database Models ---
class CallRecord(Base):
	__tablename__ = "calls"
	call_id = Column(String, primary_key=True, index=True)
	process_id = Column(String, index=True)
	status = Column(String, default="pending") # pending, completed

class LabelState(Base):
	__tablename__ = "labels"
	id = Column(Integer, primary_key=True, index=True, autoincrement=True)
	call_id = Column(String, index=True)
	start_time = Column(Float)
	end_time = Column(Float)
	emotion = Column(Integer)
	speaker = Column(String)
	source = Column(String) # 'gemini', 'manual'
	status = Column(String) # 'suggested', 'accepted', 'rejected'
	version = Column(Integer, default=2)


Base.metadata.create_all(bind=engine)

def get_db():
	db = SessionLocal()
	try:
		yield db
	finally:
		db.close()

# --- Pydantic Schemas ---
class EmotionLabel(BaseModel):
	id: Optional[int] = None
	start_time: float
	end_time: float
	emotion: int
	speaker: str
	source: str
	status: str

class SyncStateRequest(BaseModel):
	labels: List[EmotionLabel]

s3 = S3()

gem = Gem()

# --- Endpoints ---

@app.get("/api/calls")
def list_calls(db: Session = Depends(get_db)):
	calls = db.query(CallRecord).all()
	return [{"call_id": c.call_id, "process_id": c.process_id, "status": c.status} for c in calls]

@app.post("/api/calls/{call_id}/init")
async def init_call(call_id: str, process_id: str, db: Session = Depends(get_db)):
	call = db.query(CallRecord).filter(CallRecord.call_id == call_id).first()
	labels = db.query(LabelState).filter(LabelState.call_id == call_id).all()
	
	# 1. Fetch from S3
	audio, t = await s3.fetch_from_s3(process_id, call_id)
	transcript = [TranscribedSegment(**x) for x in orjson.loads(t)]

	logger.success(f'call_id: {call_id}, call: {call}, labels: {len(labels)}')

	if call is None:
		# 2. Get Gemini Suggestions
		if len(labels) == 0:
			gemini_preds = await gem.get_gemini_suggestions(model_name, audio, transcript)
			assert gemini_preds is not None
			
			
			for pred in gemini_preds.labels:
				db.add(LabelState(
					call_id=call_id,
					start_time=pred.start_time,
					end_time=pred.end_time,
					emotion=pred.emotion,
					speaker=pred.speaker,
					source="gemini",
					status="suggested"
				))
			db.commit()
			labels = gemini_preds

		# 3. Save Call & Initial Suggestions to DB
		new_call = CallRecord(call_id=call_id, process_id=process_id)
		db.add(new_call)
		db.commit()
		call = new_call
	
	return {
		"call_id": call.call_id,
		"status": call.status,
		"transcript": transcript,
		"labels": labels,
		"audio": b64_encode(audio),
	}

@app.post("/api/calls/{call_id}/sync")
def sync_labels(call_id: str, req: SyncStateRequest, db: Session = Depends(get_db)):
	old_labels = db.query(LabelState).filter(LabelState.call_id == call_id).all()
	
	# Create a dictionary keyed by the label ID for fast O(1) lookups
	old_labels_dict = {label.id: label for label in old_labels}
	
	new_labels_to_add = []
	
	logger.info(f"Received {len(req.labels)} labels")
	for lbl in req.labels:
		logger.warning(lbl)
		# If the incoming label has an ID and it matches an existing DB record -> UPDATE
		if getattr(lbl, 'id', None) and lbl.id in old_labels_dict:
			# pop() removes it from the dict so we know it's been processed
			existing_label = old_labels_dict.pop(lbl.id)
			
			# Update the fields
			existing_label.emotion = lbl.emotion
			existing_label.speaker = lbl.speaker
			existing_label.status = lbl.status
			
		# If there's no ID or it doesn't match an existing record -> INSERT
		else:
			new_label = LabelState(
				call_id=call_id,
				start_time=lbl.start_time,
				end_time=lbl.end_time,
				emotion=lbl.emotion,
				speaker=lbl.speaker,
				source=lbl.source,
				status=lbl.status,
			)
			new_labels_to_add.append(new_label)
	
	# 1. Add new records to the database session
	if new_labels_to_add:
		db.add_all(new_labels_to_add)
	
	# 2. Handle orphaned records (in DB, but missing from the new request)
	for orphan_label in old_labels_dict.values():
		orphan_label.status = 'rejected' 
	
	# Commit the transaction to save all updates, inserts, and deletions
	db.commit()

	return {"status": "synced"}

@app.post("/api/calls/{call_id}/submit")
def submit_call(call_id: str, db: Session = Depends(get_db)):
	call = db.query(CallRecord).filter(CallRecord.call_id == call_id).first()
	if call:
		call.status = "completed"
		db.commit()
		return {"status": "success"}
	raise HTTPException(status_code=404, detail="Call not found")

print(gem.session_usage)