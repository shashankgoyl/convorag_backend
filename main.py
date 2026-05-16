"""
main.py  –  ConvoRAG FastAPI Backend  (all 4 parts)
"""
from __future__ import annotations
import json, os, threading
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from rag_system import RAGSystem

load_dotenv()

_rag: Optional[RAGSystem] = None
_drift_timeline: Optional[List[Dict]] = None
_intent_clf = None
_status: Dict[str, Any] = {
    "state": "idle", "step": "", "message": "",
    "progress_log": [], "stats": {},
}
_lock = threading.Lock()

def _get_rag() -> RAGSystem:
    global _rag
    if _rag is None:
        _rag = RAGSystem(groq_api_key=os.getenv("GROQ_API_KEY", ""))
    return _rag

def _get_intent_clf():
    global _intent_clf
    if _intent_clf is None:
        from intent_classifier import IntentClassifier
        clf = IntentClassifier()
        if not clf.load():
            clf.train_and_save()
        _intent_clf = clf
    return _intent_clf

@asynccontextmanager
async def lifespan(app: FastAPI):
    rag = _get_rag()
    if rag.load():
        _status["state"] = "done"
        _status["message"] = "Loaded from disk"
        _status["stats"] = rag.get_stats()
        print("[Startup] RAG data loaded ✓")
    else:
        print("[Startup] No pre-built data.")
    try:
        _get_intent_clf()
        print("[Startup] Intent classifier ready ✓")
    except Exception as e:
        print(f"[Startup] Intent classifier: {e}")
    yield

app = FastAPI(title="ConvoRAG API", version="2.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True,
                   allow_methods=["*"], allow_headers=["*"])

# ── Models ────────────────────────────────────────────────────────────────────
class ProcessRequest(BaseModel):
    groq_api_key: Optional[str] = None

class ChatRequest(BaseModel):
    question: str
    include_sources: bool = True

class IntentRequest(BaseModel):
    text: str

class IntentBatchRequest(BaseModel):
    texts: List[str]

class ResolveRequest(BaseModel):
    query: str
    top_k: int = 8

# ── Processing ────────────────────────────────────────────────────────────────
def _build_drift():
    global _drift_timeline
    csv_path = os.path.join(os.path.dirname(__file__), "data", "conversations.csv")
    if not os.path.exists(csv_path):
        return
    try:
        from persona_drift import build_drift_timeline
        snaps = build_drift_timeline(csv_path, max_days=50, msgs_per_day=2)
        _drift_timeline = [s.to_dict() for s in snaps]
        cache = os.path.join(os.path.dirname(__file__), "data", "drift_timeline.json")
        with open(cache, "w") as f:
            json.dump(_drift_timeline, f, indent=2)
    except Exception as e:
        print(f"[Drift] {e}")

def _load_drift():
    global _drift_timeline
    if _drift_timeline:
        return
    cache = os.path.join(os.path.dirname(__file__), "data", "drift_timeline.json")
    if os.path.exists(cache):
        with open(cache) as f:
            _drift_timeline = json.load(f)
    else:
        _build_drift()

def _run_processing(api_key: str):
    global _rag
    from process_csv import process
    def cb(step, msg):
        _status["step"] = step
        _status["message"] = msg
        _status["progress_log"].append(f"[{step}] {msg}")
        if len(_status["progress_log"]) > 300:
            _status["progress_log"] = _status["progress_log"][-300:]
    _status["state"] = "running"
    _status["progress_log"] = []
    _status["stats"] = {}
    try:
        stats = process(api_key, status_callback=cb)
        _rag = RAGSystem(groq_api_key=api_key)
        _rag.load()
        cb("DRIFT", "Building drift timeline…")
        _build_drift()
        cb("INTENT", "Training intent classifier…")
        _get_intent_clf()
        _status["state"] = "done"
        _status["message"] = "Processing complete ✅"
        _status["stats"] = stats
    except Exception as e:
        import traceback
        _status["state"] = "error"
        _status["message"] = str(e)
        _status["progress_log"].append(traceback.format_exc())

# ── Core endpoints ─────────────────────────────────────────────────────────────
@app.get("/api/health")
def health():
    return {"status": "ok", "version": "2.0.0"}

@app.get("/api/status")
def get_status():
    return dict(_status)

@app.post("/api/process")
def start_processing(req: ProcessRequest):
    with _lock:
        if _status["state"] == "running":
            return {"message": "Already running", "state": "running"}
    api_key = req.groq_api_key or os.getenv("GROQ_API_KEY", "")
    if not api_key:
        raise HTTPException(400, "GROQ_API_KEY not provided")
    threading.Thread(target=_run_processing, args=(api_key,), daemon=True).start()
    return {"message": "Processing started", "state": "running"}

@app.post("/api/chat")
def chat(req: ChatRequest):
    rag = _get_rag()
    if not rag.is_processed():
        raise HTTPException(503, "Data not processed. POST /api/process first.")
    if not rag._is_indexed and not rag.load():
        raise HTTPException(503, "Failed to load RAG index.")
    result = rag.answer_question(req.question)
    return {"answer": result["answer"], "sources": result["sources"] if req.include_sources else []}

@app.get("/api/persona")
def get_persona():
    rag = _get_rag()
    if not rag.is_processed():
        raise HTTPException(503, "Data not processed.")
    if not rag.persona:
        rag.load()
    return rag.persona

@app.get("/api/checkpoints")
def list_checkpoints(cp_type: Optional[str]=Query(None),
                     page: int=Query(1, ge=1), page_size: int=Query(20, ge=1, le=100)):
    rag = _get_rag()
    if not rag._is_indexed and not rag.load():
        raise HTTPException(503, "Data not loaded.")
    cps = rag.checkpoints
    if cp_type:
        cps = [c for c in cps if c.checkpoint_type == cp_type]
    total = len(cps)
    paged = cps[(page-1)*page_size: page*page_size]
    return {"total": total, "page": page, "page_size": page_size,
            "checkpoints": [{"id": c.checkpoint_id, "type": c.checkpoint_type,
                              "range": f"{c.start_msg_idx}–{c.end_msg_idx}",
                              "message_count": c.message_count, "summary": c.summary[:300],
                              "key_themes": c.key_themes, "topic_number": c.topic_number,
                              "window_number": c.window_number} for c in paged]}

@app.get("/api/checkpoints/{checkpoint_id}")
def get_checkpoint(checkpoint_id: str):
    rag = _get_rag()
    if not rag._is_indexed and not rag.load():
        raise HTTPException(503, "Data not loaded.")
    for cp in rag.checkpoints:
        if cp.checkpoint_id == checkpoint_id:
            msgs = rag.all_messages[cp.start_msg_idx: cp.end_msg_idx]
            return {**cp.to_dict(), "messages": msgs[:30]}
    raise HTTPException(404, "Checkpoint not found.")

@app.get("/api/messages")
def get_messages(start: int=Query(0, ge=0), count: int=Query(20, ge=1, le=100)):
    rag = _get_rag()
    if not rag._is_indexed and not rag.load():
        raise HTTPException(503, "Data not loaded.")
    msgs = rag.all_messages[start: start+count]
    return {"start": start, "count": len(msgs), "total": len(rag.all_messages), "messages": msgs}

# ── Part 1: Drift ─────────────────────────────────────────────────────────────
@app.get("/api/drift/timeline")
def drift_timeline(limit: int=Query(50, ge=1, le=200)):
    _load_drift()
    if not _drift_timeline:
        raise HTTPException(503, "Drift data not available. Run /api/process first.")
    return {"total": len(_drift_timeline), "timeline": _drift_timeline[:limit]}

@app.get("/api/drift/summary")
def drift_summary():
    _load_drift()
    if not _drift_timeline:
        raise HTTPException(503, "Drift data not available.")
    drifts = [d for d in _drift_timeline if d.get("drifted")]
    triggers = {}
    for d in drifts:
        t = d.get("trigger") or {}
        ttype = t.get("type", "none")
        triggers[ttype] = triggers.get(ttype, 0) + 1
    moods = [d["tone"]["mood"] for d in _drift_timeline]
    return {"total_days": len(_drift_timeline), "drift_count": len(drifts),
            "drift_rate": round(len(drifts)/max(len(_drift_timeline),1), 2),
            "avg_mood": round(sum(moods)/max(len(moods),1), 3),
            "trigger_counts": triggers,
            "drift_days": [{"day": d["day"], "label": d["label"],
                            "magnitude": d["drift_magnitude"], "trigger": d.get("trigger")}
                           for d in drifts]}

# ── Part 2: Intent ────────────────────────────────────────────────────────────
@app.post("/api/intent/classify")
def classify_intent(req: IntentRequest):
    clf = _get_intent_clf()
    if not clf.is_ready():
        raise HTTPException(503, "Intent classifier not ready.")
    return clf.predict(req.text)

@app.post("/api/intent/batch")
def classify_batch(req: IntentBatchRequest):
    if not req.texts:
        raise HTTPException(400, "texts list is empty.")
    if len(req.texts) > 100:
        raise HTTPException(400, "Max 100 texts per batch.")
    clf = _get_intent_clf()
    return {"results": clf.predict_batch(req.texts)}

@app.get("/api/intent/train")
def train_intent():
    global _intent_clf
    from intent_classifier import IntentClassifier
    clf = IntentClassifier()
    stats = clf.train_and_save()
    _intent_clf = clf
    return stats

# ── Part 3: Conflict resolver ─────────────────────────────────────────────────
@app.post("/api/resolve")
def resolve_conflict(req: ResolveRequest):
    rag = _get_rag()
    if not rag._is_indexed and not rag.load():
        raise HTTPException(503, "Data not loaded.")
    from conflict_resolver import ConflictResolver
    resolver = ConflictResolver([cp.to_dict() for cp in rag.checkpoints], rag.all_messages)
    result = resolver.resolve(req.query, top_k=req.top_k)
    return result.to_dict()
