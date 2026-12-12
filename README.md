# Accord — Voice-First Agentic Change Workflow (Sharma Interiors)

Accord turns spoken or typed business change requests into agreement-checked, deterministically priced, specialist-reviewed, client-approved, and transactionally executed job updates.

## Architecture

```text
Browser UI (/static/index.html: Worker Voice | Review Desk | Dashboard | Text)
   │
   ├── WebSocket (/ws/voice, /chat) ──► FastAPI + ToolDispatcher
   │                                       │
   │                                       ├──► Vertex AI Gemini Live (gemini-3.8-live, us-central1, ADC)
   │                                       │      (Read / Draft / Request-Review tools ONLY)
   │                                       └──► Python Rules & State Machine (app/rules.py, app/state_machine.py)
   │
   └── REST (/api/change_requests/*, /api/audit, /api/metrics, /api/jobs/JOB-101)
                                           │
                                           └──► Firestore / MemoryStore (jobs, agreements, change_requests, audit_events, metrics)
```

## Golden Rules
1. **Model proposes, backend decides:** Gemini tools may only read data, create/revise drafts, and request review. No tool can approve or execute changes.
2. **Deterministic math:** All prices and dates are computed in Python (`app/rules.py`).
3. **Append-only audit trail:** Every state change and blocked write writes an immutable event to `audit_events`.
4. **Backend-held credentials:** Vertex AI Application Default Credentials (ADC) stay on the backend (`genai.Client(vertexai=True, project=..., location=...)`); browsers connect only to FastAPI.
5. **Transactional execution:** `execute_change()` re-checks `status == "approved"` inside a transaction with both specialist and client approvals and an `idempotency_key`.

## Local Setup (Vertex AI ADC)

1. Authenticate locally with Google Cloud ADC:
   ```powershell
   gcloud auth application-default login
   ```
2. Configure `.env`:
   ```env
   GOOGLE_CLOUD_PROJECT=your_gcp_project_id
   VERTEX_LOCATION=us-central1
   GEMINI_LIVE_MODEL=gemini-3.8-live
   DATA_BACKEND=firestore
   ```
   *(Set `DATA_BACKEND=memory` for local testing without Firestore.)*

3. Install dependencies:
   ```powershell
   .venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

## Run Tests
```powershell
.venv\Scripts\python.exe -m pytest -v
```

## Run Locally
```powershell
.venv\Scripts\uvicorn.exe app.main:app --reload --port 8000
```
- **Unified UI (all views via top buttons + Side-by-Side):** `http://127.0.0.1:8000/` (`http://127.0.0.1:8000/static/index.html`)
- **Standalone views:** `/static/worker.html`, `/static/review.html`, `/static/dashboard.html`, `/static/text.html`

## Deploy to Google Cloud Run (Vertex AI ADC)

1. Enable required APIs (once per project):
   ```bash
   gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com aiplatform.googleapis.com firestore.googleapis.com --project=accord-516916 --quiet
   ```
2. Grant the Cloud Run runtime service account Vertex AI + Firestore permissions:
   ```bash
   gcloud projects add-iam-policy-binding accord-516916 --member="serviceAccount:967975364122-compute@developer.gserviceaccount.com" --role="roles/aiplatform.user" --quiet
   gcloud projects add-iam-policy-binding accord-516916 --member="serviceAccount:967975364122-compute@developer.gserviceaccount.com" --role="roles/datastore.user" --quiet
   ```
3. Deploy from source (`Dockerfile` supports `uvicorn` WebSockets and `$PORT`):
   ```bash
   gcloud run deploy accord --source . --project=accord-516916 --region=us-central1 --allow-unauthenticated --timeout=3600 --min-instances=1 --set-env-vars="GOOGLE_CLOUD_PROJECT=accord-516916,VERTEX_LOCATION=us-central1,GEMINI_LIVE_MODEL=gemini-3.8-live,DATA_BACKEND=firestore" --quiet
   ```
