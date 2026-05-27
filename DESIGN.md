# Software Design Document: Pitch-Contour Lyric Visualizer

## Context

Most listeners have intuitive relative-pitch perception even without musical training. This project leverages that intuition to render a song's lead vocal melody as an accessible **pitch-time line graph** — each node is a lyric syllable placed vertically by detected pitch, connected by lines that trace the melodic contour. Users upload an `.mp3` and a `.txt` lyric transcript; the system isolates the lead vocal, detects fundamental frequency over time, force-aligns the lyrics to audio, splits words into syllables, and emits a downloadable visualization. The whole stack is designed for AWS deployment with appropriate handling of heavy ML compute (vocal source separation is GPU-bound and roughly 0.5–5× real-time depending on model and hardware).

---

## 1. Architectural Overview

The system follows a **decoupled, asynchronous, three-tier architecture** because audio source separation and pitch tracking can take minutes per song — a synchronous request/response model would time out and degrade UX.

**End-to-end flow:**

1. **Browser (SPA)** — User loads the static frontend from CloudFront. They select an `.mp3` and `.txt`, click **Submit**.
2. **Direct-to-S3 Upload** — Frontend requests **pre-signed S3 PUT URLs** from the API and uploads the two files directly to S3, bypassing the API for large binaries.
3. **Job Submission** — Frontend POSTs `{audio_key, lyrics_key}` to the API; the API writes a `Job` record to DynamoDB (`status=QUEUED`) and enqueues a message in SQS.
4. **Async Worker** — A GPU-backed worker (AWS Batch job or ECS GPU task) consumes the SQS message, pulls files from S3, runs the audio pipeline:
   - Vocal isolation → mono vocal stem
   - Forced alignment → per-word timestamps
   - Syllable splitting → per-syllable time windows
   - Pitch tracking → f0 per frame
   - Aggregation → median pitch per syllable
   - Render → SVG (downloadable) + JSON (for interactive UI)
5. **Result Persistence** — Worker writes outputs to S3 under the job prefix and updates DynamoDB (`status=COMPLETE`, output keys).
6. **Status Polling / Download** — Frontend polls `GET /jobs/{id}` until complete, then renders the interactive view from JSON and offers an SVG **Download** link (a pre-signed GET URL).

**Diagram (textual):**

```
[Browser SPA] ──upload──▶ [S3: uploads/]
      │                          ▲
      ├─POST /jobs──▶ [API GW + Lambda] ──▶ [DynamoDB: jobs]
      │                          │
      │                          └──▶ [SQS: process-queue]
      │                                       │
      │                                       ▼
      │                            [AWS Batch GPU Worker]
      │                                       │
      │                          ┌────────────┴────────────┐
      │                          ▼                         ▼
      │                  [S3: outputs/]            [DynamoDB update]
      │                          │
      └─GET /jobs/{id}──▶ [Lambda] ──poll──▶ status + pre-signed download
```

---

## 2. Technology Stack & Reasoning

### Frontend

- **Framework: React 18 + TypeScript (via Vite)**
  - Mature ecosystem for file uploads, async state, and SVG/Canvas rendering.
  - TypeScript catches contract drift between the API and UI early.
- **Upload UX: `react-dropzone`** — handles drag/drop, validation, progress.
- **Server state: TanStack Query (React Query)** — handles polling, retries, cache invalidation cleanly for the `status` endpoint.
- **Styling: Tailwind CSS** — fast iteration on a simple two-button UI.
- **Interactive chart (optional in-page render): Plotly.js or D3** — Plotly is faster to build; D3 gives more design control. Default to **Plotly.js** for the MVP since the chart is a straightforward scatter-with-lines.

### Backend (API)

- **Language: Python 3.11**
  - Co-locating the API and ML stack in Python avoids a polyglot boundary; all leading audio/ML libraries are Python-native.
- **Framework: FastAPI**
  - Async-friendly, automatic OpenAPI schema, Pydantic validation, low boilerplate.
- **Hosting model: AWS Lambda (via Mangum adapter) behind API Gateway**
  - The API is thin — its only jobs are issuing pre-signed URLs, writing to DynamoDB, and enqueuing to SQS. Lambda scales to zero and is essentially free at low volumes.
- **Job queue: Amazon SQS** — standard queue; SQS dead-letter queue for poison messages.
- **Metadata store: Amazon DynamoDB** — schemaless, single-digit ms reads, perfect for job state.

### Audio Processing Pipeline (Worker)

- **Vocal isolation (source separation): Demucs v4 (`htdemucs` model) from Meta**
  - State-of-the-art quality for isolating vocals from mixed audio.
  - Outputs four stems (vocals/drums/bass/other); we only keep `vocals`.
  - GPU strongly recommended; **CPU fallback** is viable for short clips.
  - Alternatives considered: Spleeter (older, less accurate), Open-Unmix (lighter but lower quality). Demucs wins on fidelity, which directly impacts pitch-detection accuracy.
- **Pitch extraction: `torchcrepe`** (PyTorch port of Google's CREPE)
  - Deep-learning f0 estimator with strong robustness to noise — well suited to vocal stems that still contain breath/reverb artifacts.
  - Returns per-frame f0 in Hz + a confidence/periodicity score (we filter low-confidence frames to suppress unvoiced segments).
  - Alternative: `librosa.pyin` (classical, no GPU). Keep as a CPU-only fallback.
- **Forced alignment (text ↔ audio): WhisperX**
  - Uses OpenAI Whisper for transcription + wav2vec2 for phoneme-level forced alignment, producing **word-level timestamps**.
  - Compared to Montreal Forced Aligner (MFA), WhisperX requires no separate dictionary/G2P setup and is far easier to containerize.
  - The user-provided lyric `.txt` is supplied as a constraint so WhisperX aligns rather than re-transcribes — this is critical because Whisper alone hallucinates on sung audio.
- **Syllable splitting: `pyphen`** (Hyphenation library, Hunspell-based)
  - Splits each word into orthographic syllables; we then distribute each word's time interval proportionally across its syllables (weighted by character count is a reasonable first-pass; vowel-onset detection can refine later).
- **Per-syllable pitch aggregation:** Take the **median f0** within each syllable's window over high-confidence frames (confidence > 0.5). Median > mean for robustness to octave errors. Convert Hz → MIDI cents for vertical axis (`12 * log2(f / 440) + 69`).

### Visualization (server-rendered, downloadable)

- **Static SVG: Matplotlib with the SVG backend**
  - SVG is vector, scales cleanly, small filesize, embeddable.
  - Renders the scatter + connecting line, with syllable text as labels.
- **Interactive JSON payload:** Same data emitted as a compact JSON blob (`[{syllable, t_start, t_end, midi}]`) for the frontend Plotly chart.

### Infrastructure-as-Code & CI

- **Terraform** (preferred) or **AWS CDK (Python)** — pick CDK if the team prefers staying in Python; Terraform if cross-cloud portability or broader hiring pool matters.
- **GitHub Actions** for CI: lint, unit tests, Docker image build, push to ECR, Terraform plan/apply on protected branches.

---

## 3. AWS Deployment Architecture

| Concern | Service | Notes |
|---|---|---|
| **Static frontend** | **S3 + CloudFront** | SPA bundle in S3; CloudFront for HTTPS, caching, edge delivery. ACM cert on the distribution. |
| **API endpoints** | **API Gateway (HTTP API) + AWS Lambda** | Thin endpoints: presign URLs, submit job, get status. Lambda scales to zero. |
| **Job queue** | **Amazon SQS** | Standard queue; visibility timeout > worst-case worker runtime; **DLQ** after 3 failed receives. |
| **Heavy compute** | **AWS Batch on EC2 GPU (g5.xlarge)** | **Primary recommendation.** Batch auto-scales GPU instances **down to zero**, pulls jobs from a Batch queue (fed by an SQS-trigger Lambda or directly via job submissions). Pay only while processing. Each job runs a Docker image (from ECR) containing Demucs + WhisperX + torchcrepe + the orchestration script. |
| **Compute alternatives** | ECS-on-EC2 GPU, SageMaker Async Inference | ECS Fargate **does not support GPU** as of writing, so it's not viable for the heavy worker. SageMaker Async Inference is a good alternative if the team prefers a managed ML endpoint pattern. |
| **Object storage** | **Amazon S3** | One bucket with prefixes: `uploads/{job_id}/`, `outputs/{job_id}/`. Lifecycle policy: expire uploads after 7 days, outputs after 30 days. Block public access; serve everything via pre-signed URLs. |
| **Job metadata** | **Amazon DynamoDB** | Single table `jobs` (PK=`job_id`). Stores status, timestamps, S3 keys, errors. TTL attribute for auto-cleanup. |
| **Container registry** | **Amazon ECR** | Hosts the worker image (~6–10 GB with model weights baked in to avoid cold-start downloads). |
| **Secrets / config** | **AWS Systems Manager Parameter Store** | Free tier; sufficient for non-secret config and lightweight secrets. Upgrade to Secrets Manager if rotation is needed. |
| **Observability** | **CloudWatch Logs + Metrics**, optional **X-Ray** | Structured JSON logs from Lambda and Batch jobs; custom metrics for per-stage latency (separation, alignment, pitch). |
| **Networking** | **VPC** with private subnets for Batch compute, NAT GW for outbound, S3 Gateway Endpoint (free, avoids NAT egress charges for S3 traffic) | Important: routing Batch ↔ S3 through a Gateway Endpoint saves significant NAT cost on large model and audio transfers. |
| **Identity** | **IAM roles per service** | Least-privilege. Batch job role: read uploads/, write outputs/, update one DynamoDB item. Lambda role: presign + SQS send + DynamoDB CRUD. |
| **Optional auth** | **Amazon Cognito** | Skip for MVP; wire in if user accounts / history become a requirement. |

**Cost shape:** At low volume, the dominant cost is the GPU instance (~$1/hr for g5.xlarge spot, scaled to zero between jobs). Lambda + API GW + DynamoDB + S3 are pennies. The CloudFront/S3 frontend is essentially free at hobby scale.

---

## 4. Phased Implementation Plan

### Phase 1 — Core Processing & Proof of Concept

Goal: validate the audio pipeline works end-to-end on a local machine with a real song. **No web stack yet.**

1. Set up a Python project (`poetry` or `uv`) with Demucs, torchcrepe, WhisperX, pyphen, matplotlib. Verify CUDA/PyTorch on a GPU box (or accept CPU fallback for short clips).
2. Build `pipeline/separate.py` — wrap Demucs to take an `.mp3` and write `vocals.wav`.
3. Build `pipeline/align.py` — run WhisperX on `vocals.wav` constrained by the provided lyric `.txt`; emit word-level timestamps. Validate against 2–3 reference songs.
4. Build `pipeline/pitch.py` — run torchcrepe over `vocals.wav`; emit `(t, f0, confidence)` arrays. Filter `confidence < 0.5`. Convert Hz → MIDI.
5. Build `pipeline/syllables.py` and `pipeline/render.py` — split words with pyphen, distribute time windows, take median per-syllable pitch, plot via matplotlib and save SVG. **Manually sanity-check** the output on a song you know well.

### Phase 2 — Backend API & Visualization Generation

Goal: wrap the pipeline as a containerized async service callable over HTTP.

1. **Containerize the worker:** Dockerfile with CUDA base image, pre-downloaded model weights, and an entrypoint `worker.py` that takes `--job-id` and reads/writes S3 + DynamoDB.
2. **Build the FastAPI service** with three endpoints: `POST /uploads/presign`, `POST /jobs`, `GET /jobs/{id}`. Use Pydantic models for request/response contracts.
3. **Wire up SQS locally** (LocalStack or `moto`) — API enqueues, worker consumes, DynamoDB tracks state. Confirm full async round-trip on a dev machine.
4. **Output contract:** Worker writes `outputs/{job_id}/visualization.svg` and `outputs/{job_id}/data.json`. API's `GET /jobs/{id}` returns status plus pre-signed download URLs when complete.
5. **Unit + integration tests:** mock pipeline calls in API tests; one slow integration test runs a real ~10-second clip end-to-end.

### Phase 3 — Frontend Development & Integration

Goal: a clean two-button UI that submits, polls, and renders.

1. **Scaffold** Vite + React + TS + Tailwind. Set up env-based API base URL.
2. **Upload flow:** `react-dropzone` for both files, client-side validation (`.mp3` and `.txt`, max sizes), two-step submit: request presigned URLs → PUT to S3 → POST `/jobs`.
3. **Status polling:** TanStack Query with a 2s interval on `GET /jobs/{id}` until `status ∈ {COMPLETE, FAILED}`. Show a progress UI keyed off the worker's stage updates.
4. **Result view:** Render the JSON payload with Plotly.js (scatter + lines + hover labels). Provide a prominent **Download SVG** button hitting the pre-signed URL.
5. **Error UX:** surface alignment failures (lyrics don't match audio) and processing errors with actionable messages, not stack traces.

### Phase 4 — AWS Infrastructure Setup & Deployment

Goal: reproducible, IaC-managed production environment.

1. **Terraform skeleton:** modules for `frontend` (S3 + CloudFront + ACM), `api` (API GW + Lambda + IAM), `data` (S3 buckets + DynamoDB table + SQS), `compute` (VPC + Batch compute env + job queue + job definition pointing at the ECR image).
2. **CI pipeline (GitHub Actions):** on PR → lint + tests + Terraform plan. On merge to `main` → build & push worker image to ECR, deploy Lambda from zip artifact, sync frontend bundle to S3 + CloudFront invalidation, `terraform apply` to the staging env. Manual promotion to prod.
3. **Wire SQS → Batch:** small Lambda triggered by SQS that submits a Batch job per message (or use Batch's direct job submission from the API and skip SQS entirely — decide based on whether back-pressure matters).
4. **Observability:** CloudWatch dashboard for queue depth, Batch job duration, Lambda errors, DynamoDB throttles. Alarms on DLQ depth > 0 and Batch failure rate > 10%.
5. **Hardening:** S3 block-public-access on, presigned URLs scoped per-job and time-limited (≤ 15 min), IAM least-privilege audited, CloudFront enforces HTTPS, request size limits on API GW.

---

## 5. Verification Plan

Because this SDD describes a system to be built, end-to-end verification happens incrementally with each phase:

- **Phase 1:** Run pipeline on 3 reference songs of varying difficulty (clean solo vocal, vocal with reverb, vocal with backing harmonies). Visually inspect the SVG against the known melody; spot-check syllable alignment by ear at start/middle/end of the song.
- **Phase 2:** Hit the local FastAPI with a scripted client, verify `status` transitions `QUEUED → RUNNING → COMPLETE`, confirm the SVG download matches what the bare pipeline produced.
- **Phase 3:** Manual browser test — drag-and-drop both files, watch progress UI, confirm chart renders interactively and SVG download works. Test failure paths (mismatched lyrics, corrupt MP3).
- **Phase 4:** Deploy to a staging AWS account, run the same browser test against the CloudFront URL. Smoke-test cold-start path (queue empty, Batch scaled to zero — confirm first job triggers instance launch and completes within expected SLA). Verify CloudWatch logs/metrics populate.

---

## 6. Risks & Open Questions

- **Vocal isolation imperfection on dense mixes** — Demucs sometimes leaves bleed from backing vocals/instruments, which can confuse pitch tracking. Mitigation: high-pass + median filtering on the f0 sequence; reject low-confidence frames aggressively.
- **Forced alignment failure on heavily stylized vocals** (melisma, rapid lyrics, non-English) — WhisperX accuracy varies. Mitigation: expose an "alignment confidence" score and warn the user; consider MFA as a fallback for non-English.
- **Syllable splitting is orthographic, not phonetic** — pyphen splits by spelling rules, which can disagree with how a syllable is *sung* (e.g., melisma stretches one syllable across many notes). Phase-2+ improvement: detect vowel-onset peaks in the vocal envelope to refine syllable boundaries.
- **GPU cost at scale** — if usage grows, consider Spot capacity in Batch (already common practice, ~70% savings) and/or batching multiple short jobs into one GPU session to amortize model load time.
- **Copyright** — users uploading commercial recordings is legally sensitive. Mitigation for a hobby/learning project: keep uploads private to the uploader, 30-day TTL, no public sharing. Re-evaluate before any public launch.
