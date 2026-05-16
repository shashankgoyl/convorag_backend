# ConvoRAG v2 — 4-Part Conversation Intelligence System

## Parts
1. **Persona Drift Engine** — day-by-day mood/tone timeline with trigger detection
2. **Offline Intent Classifier** — LinearSVC, <1MB, <5ms CPU, no API calls
3. **Conflict-Aware RAG** — recency+emotion ranked, contradiction flagging
4. **System Design** — interactive architecture doc in the frontend

## Local Run (3 steps)

### Backend
\`\`\`bash
cd backend
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
echo "GROQ_API_KEY=gsk_xxx" > .env
mkdir -p data && cp /your/conversations.csv data/
uvicorn main:app --reload --port 8000
\`\`\`

### Frontend
\`\`\`bash
cd frontend
npm install
echo "VITE_API_URL=http://localhost:8000" > .env
npm run dev
# open http://localhost:5173
\`\`\`

### Process data
Browser → Setup tab → Start Processing  (or: `cd backend && python process_csv.py`)

---

## Deploy

### Backend → Render
- Root: `backend` | Build: `pip install -r requirements.txt` | Start: `uvicorn main:app --host 0.0.0.0 --port \$PORT`
- Add env var: `GROQ_API_KEY`
- Commit `backend/data/*.json` + `backend/models/*.pkl` before pushing (free-tier has no persistent disk)

### Frontend → Netlify  
- Edit `netlify.toml` → set your Render URL
- Connect GitHub repo — Netlify auto-reads `netlify.toml`

---

## API Endpoints

| Endpoint | Description |
|---|---|
| `POST /api/process` | Start processing (pass `groq_api_key` in body) |
| `POST /api/chat` | RAG Q&A |
| `GET  /api/persona` | User persona JSON |
| `GET  /api/drift/timeline` | Day-by-day drift |
| `GET  /api/drift/summary` | Drift stats |
| `POST /api/intent/classify` | Classify one message (offline) |
| `POST /api/intent/batch` | Classify up to 100 messages |
| `POST /api/resolve` | Conflict-aware retrieval |
| `GET  /api/checkpoints` | Browse checkpoints |

Full docs: `http://localhost:8000/docs`
