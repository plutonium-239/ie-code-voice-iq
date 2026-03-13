import os
import sys
import uuid
from typing import Any, Dict, List

import orjson
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger
from pydantic import BaseModel
from sqlalchemy import Column, Float, Integer, String, create_engine
from sqlalchemy.orm import Session, declarative_base, sessionmaker

from autolabel import S3, Gem
from text_iq.client import b64_encode
from text_iq.defs import TranscribedSegment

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
	allow_origins=["http://localhost:8090", "http://127.0.0.1:8090"],
	allow_credentials=False,
	allow_methods=["*"],
	allow_headers=["*"],
)

model_name = "gemini-3.1-pro-preview"


# --- Database Models ---
class CallRecord(Base):
	__tablename__ = "calls"
	call_id = Column(String, primary_key=True, index=True)
	process_id = Column(String, index=True)
	status = Column(String, default="pending")  # pending, completed, purged


class LabelState(Base):
	__tablename__ = "labels"
	id = Column(Integer, primary_key=True, index=True, autoincrement=True)
	call_id = Column(String, index=True)
	start_time = Column(Float)
	end_time = Column(Float)
	emotion = Column(Integer)
	speaker = Column(String)
	source = Column(String)  # 'gemini', 'manual'
	status = Column(String)  # 'suggested', 'accepted', 'rejected'
	version = Column(Integer, default=2)

	def __repr__(self) -> str:
		return f"{self.start_time}-{self.end_time}: [{self.speaker}] - {self.emotion} ({self.source}, {self.status})"

	def to_dict(self) -> Dict[str, Any]:
		return {
			'start_time': self.start_time, 
			'end_time': self.end_time, 
			'emotion': self.emotion, 
			'speaker': self.speaker, 
			'source': self.source, 
			'status': self.status, 
			'id': self.id
		}


Base.metadata.create_all(bind=engine)


def get_db():
	db = SessionLocal()
	try:
		yield db
	finally:
		db.close()


# --- Pydantic Schemas ---
class EmotionLabel(BaseModel):
	id: int | str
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
	calls = db.query(CallRecord).where(CallRecord.status != "purged").all()
	return [{"call_id": c.call_id, "process_id": c.process_id, "status": c.status} for c in calls]


@app.get("/api/suggest_calls")
def suggest_calls(db: Session = Depends(get_db)):
	pending = db.query(CallRecord).filter(CallRecord.status == "pending").all()
	# all calls with a gemini label source but that dont have an entry in the calls table (i.e. not started)
	suggested = (
		db.query(LabelState.call_id)
		.where(LabelState.source == "gemini")
		.except_(db.query(CallRecord.call_id))
		.distinct()
		.all()
	)

	return {
		"pending": [
			{"call_id": c.call_id, "process_id": c.process_id, "status": c.status} for c in pending
		],
		"suggested": [
			{"call_id": c.call_id, "process_id": "MGMO", "status": ""} for c in suggested
		],
	}


@app.post("/api/calls/{call_id}/init")
async def init_call(call_id: str, process_id: str, db: Session = Depends(get_db)):
	call = db.query(CallRecord).filter(CallRecord.call_id == call_id).first()
	labels = db.query(LabelState).filter(LabelState.call_id == call_id).all()

	# 1. Fetch from S3
	try:
		audio, t = await s3.fetch_from_s3(process_id, call_id)
	except Exception as e:
		logger.error(
			f"Call not found in S3 (probably deletion because of size) {process_id}/{call_id}.\n{e}"
		)
		if call is None:
			call = CallRecord(call_id=call_id, process_id=process_id)
			db.add(call)
		call.status = "purged"
		db.commit()
		raise HTTPException(
			status_code=404,
			detail="The requested call was not found in S3 (purged because size < 1MB). Try another call.",
		)
	transcript = [TranscribedSegment(**x) for x in orjson.loads(t)]

	logger.success(f"call_id: {call_id}, call: {call}, labels: {[f'{l}' for l in labels]}")

	if call is None:
		logger.info("initing new call")
		# 2. Get Gemini Suggestions
		if len(labels) == 0 and call:
			gemini_preds = await gem.get_gemini_suggestions(model_name, audio, transcript)
			assert gemini_preds is not None

			for pred in gemini_preds.labels:
				lbl = LabelState(
						call_id=call_id,
						start_time=pred.start_time,
						end_time=pred.end_time,
						emotion=pred.emotion,
						speaker=pred.speaker,
						source="gemini",
						status="suggested",
					)
				db.add(lbl)
				labels.append(lbl)
			db.commit()

		# 3. Save Call & Initial Suggestions to DB
		new_call = CallRecord(call_id=call_id, process_id=process_id)
		db.add(new_call)
		db.commit()
		call = new_call

	return {
		"call_id": call.call_id,
		"status": call.status,
		"transcript": transcript,
		"labels": [lbl.to_dict() for lbl in labels],
		"audio": b64_encode(audio),
	}


@app.post("/api/calls/{call_id}/sync")
def sync_labels(call_id: str, req: SyncStateRequest, db: Session = Depends(get_db)):
	old_labels = db.query(LabelState).filter(LabelState.call_id == call_id).all()

	# Create a dictionary keyed by the label ID for fast O(1) lookups
	old_labels_dict: Dict[int, LabelState] = {str(label.id): label for label in old_labels}
	logger.debug(f"{old_labels_dict=}")

	new_labels_map: Dict[str, LabelState] = {}

	logger.info(f"Received {len(req.labels)} labels")
	for lbl in req.labels:
		logger.debug(lbl)
		# If there is a temp ID -> INSERT
		if isinstance(lbl.id, str):
			if lbl.id.startswith("temp_"):
				new_label = LabelState(
					call_id=call_id,
					start_time=lbl.start_time,
					end_time=lbl.end_time,
					emotion=lbl.emotion,
					speaker=lbl.speaker,
					source=lbl.source,
					status=lbl.status,
				)
				new_labels_map[lbl.id] = new_label
			# If the incoming label has an ID and it matches an existing DB record -> UPDATE
			elif lbl.id in old_labels_dict:
				# pop() removes it from the dict so we know it's been processed
				existing_label = old_labels_dict.pop(lbl.id)

				# Update the fields
				existing_label.emotion = lbl.emotion
				existing_label.speaker = lbl.speaker
				existing_label.status = lbl.status
			else:
				logger.error(f"Unknown label {lbl} is not temp and not in known labels.")
		else:
			logger.critical(f"Received label should not be int!!! {lbl=}")

	# 1. Add new records to the database session
	if len(new_labels_map) > 0:
		db.add_all(list(new_labels_map.values()))

	# 2. Handle orphaned records (in DB, but missing from the new request)
	for oid, orphan_label in old_labels_dict.items():
		logger.warning(f"Deleted label (in old_labels and not in new): (id={oid}) {orphan_label}")
		if orphan_label.source == "manual":
			db.delete(orphan_label)
		else:
			logger.critical("This should never happen")

	# Commit the transaction to save all updates, inserts, and deletions
	db.commit()
	mapping = {tempid: l.id for tempid, l in new_labels_map.items()}
	logger.info(f"added new labels map[{mapping}] {[f'{l}' for l in new_labels_map.values()]}")

	return {"status": "synced", "mapping": mapping}


@app.post("/api/calls/{call_id}/submit")
def submit_call(call_id: str, db: Session = Depends(get_db)):
	call = db.query(CallRecord).filter(CallRecord.call_id == call_id).first()
	logger.success(f"Submitting call {call}")
	if call:
		call.status = "completed"
		db.commit()
		return {"status": "success"}
	raise HTTPException(status_code=404, detail="Call not found")


@app.get("/api/")
def health_check(response: Response):
	session_id = str(uuid.uuid7())
	# secure cookies need https
	# response.set_cookie('session_id', session_id, httponly=True, samesite="none", secure=True)
	return {"session_id": session_id}


print(gem.session_usage)
