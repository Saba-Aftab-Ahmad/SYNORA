<div align="center">

# Synora

### Browser-Based Federated Learning Toolkit for Low-Resource Language Text Classification

*Different devices. Different languages. Not a single sentence shared.*

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.1-000000?logo=flask&logoColor=white)
![Next.js](https://img.shields.io/badge/Next.js-16-000000?logo=nextdotjs&logoColor=white)
![TensorFlow.js](https://img.shields.io/badge/TensorFlow.js-4.22-FF6F00?logo=tensorflow&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-Supabase-4169E1?logo=postgresql&logoColor=white)
![Tests](https://img.shields.io/badge/tests-67%20passing-brightgreen)

**BSCS Final Year Project · Group S26CS061 · University of Central Punjab, Lahore**

[GitHub](https://github.com/kashafkamran/Synora) · [Live website](https://frontend-synora-umber.vercel.app) · [Backend health check](https://synora-coordination-server.onrender.com/api/health)

</div>

---

## Table of contents

1. [Overview](#overview)
2. [Key features](#key-features)
3. [How it works](#how-it-works)
4. [Results](#results)
5. [Tech stack](#tech-stack)
6. [Repository structure](#repository-structure)
7. [Getting started](#getting-started)
8. [Configuration](#configuration)
9. [API overview](#api-overview)
10. [Testing](#testing)
11. [Deployment](#deployment)
12. [Dataset](#dataset)
13. [Privacy by design](#privacy-by-design)
14. [Limitations and future work](#limitations-and-future-work)
15. [Sustainable Development Goals](#sustainable-development-goals)
16. [Team](#team)
17. [Acknowledgements](#acknowledgements)

---

## Overview

Training language tools for low-resource languages usually means collecting people's text on one server. For small language communities this is a privacy risk, and much of that text sits privately on phones.

**Synora** takes the opposite approach. It is a browser-based **federated learning** toolkit: each participant's browser trains a small TensorFlow.js model on its own data partition and sends **only model weights** to a Flask coordination server. The server combines the weights with **Federated Averaging (FedAvg)** and tests the shared model on held-out data. No raw sentence ever leaves a device, and nothing needs to be installed: opening a web page is enough to join a training.

The task is **language identification**, a text classification problem, for three Kenyan languages: **Dholuo, Kalenjin and Kidawida**.

## Key features

- **Runs in an ordinary browser.** No installation; training uses TensorFlow.js with automatic backend selection (WebGPU, then WebGL, then CPU).
- **Raw text never leaves the device.** Only the 0.64 MB set of model weights is uploaded, and a client-side privacy guard blocks anything else.
- **Many devices, one model.** Any number of browsers can join a training, even while it is running. Clients are selected automatically when more than 10 are online.
- **Three data scenarios.** Each device can receive an IID split, one language per device, or a Dirichlet-skewed split.
- **Server-side evaluation.** After every aggregation the server tests the global model on the same held-out validation set and records accuracy, loss, macro precision, recall and F1, and per-language results.
- **Live dashboard.** Convergence curves, per-language performance, per-device metrics and client selection history, with CSV and JSON export.
- **Database-backed coordination.** Sessions, rounds, updates and model checkpoints live in PostgreSQL, so several server workers, several browsers and server restarts are all safe.

## How it works

```mermaid
sequenceDiagram
    participant B as Browser clients
    participant S as Flask server (FedAvg)
    participant D as PostgreSQL
    B->>S: join a session
    S-->>B: model architecture, global weights, data shard description
    Note over B: train locally for 2 epochs<br/>on up to 2,000 own sentences
    B->>S: upload model weights only
    S->>S: privacy and shape validation
    S->>S: FedAvg, weighted by number of samples
    S->>S: evaluate on held-out validation set
    S->>D: save round, metrics, checkpoint
    S-->>B: new global model, next round
```

1. **Local training.** Each browser trains on up to 2,000 of its own sentences for 2 epochs (learning rate 0.01, batch size 64). These settings are fixed by the server so every client of a session trains identically.
2. **Share weights only.** Only the model weights are sent. A privacy guard rejects anything else.
3. **FedAvg and repeat.** The server averages the updates, weighted by data size, then starts the next round.
4. **Evaluation.** The shared model is tested on 900 held-out sentences (300 per language): accuracy, macro F1 and per-language scores.

### The model

A deliberately small network so that it trains quickly in a browser and stays far below the 5 MB size limit in the requirements.

```
Embedding(5000 × 32) → Global Average Pooling → Dense(16, ReLU) → Dropout(0.3) → Dense(3, Softmax)
```

160,579 parameters, about 0.64 MB as float32. The architecture is defined once in `server/model_spec.py`, and the browser builds the same model from the description the server sends.

## Results

Result of a real run on the deployed system: **5 devices** in different browsers, using a **mix of data partitions** (IID, Dirichlet and single-language), in total **67 client training rounds**, which the server combined into **20 global aggregations**.

| Metric (global model, server-side validation on 900 unseen sentences) | Value |
|---|---|
| Global accuracy | **96.8 %** |
| Macro F1 | **0.968** |
| Client training rounds | **67** |
| Global aggregations | **20** |
| Raw sentences shared with the server | **0** |

The validation set has 300 sentences per language, so accuracy and macro F1 are close to each other.

Data distribution still matters: clients on skewed (non-IID) partitions pull the shared model in different directions, so accuracy can fluctuate between aggregations. Balancing client updates is the main direction for future work.

## Tech stack

| Layer | Technology |
|---|---|
| Frontend | Next.js 16 (App Router), React 19, TypeScript, Tailwind CSS 4, Recharts |
| In-browser ML | TensorFlow.js 4.22 (WebGPU, WebGL and CPU backends) |
| Backend | Python 3.11, Flask 3.1, Flask-CORS, Flask-SQLAlchemy, NumPy, Gunicorn |
| Database | PostgreSQL on Supabase (SQLite for local testing) |
| Hosting | Vercel (frontend), Render (backend) |
| Testing | pytest, pytest-flask |

## Repository structure

The project is split into two repositories. Backend:

```
SYNORA/
├── server/
│   ├── coordination_server.py   # Flask app and all HTTP routes
│   ├── fl_service.py            # sessions, rounds, client selection, aggregation flow
│   ├── fedavg.py                # Federated Averaging
│   ├── model_spec.py            # single source of truth for the model
│   ├── model_eval.py            # server-side evaluation (accuracy, F1, per-language)
│   ├── data_service.py          # builds each client's data shard
│   ├── weight_codec.py          # weight encoding and validation
│   ├── training_settings.py     # server-controlled training settings
│   ├── models.py, database.py   # SQLAlchemy models and schema setup
│   └── api_errors.py            # consistent API error responses
├── preprocessing/               # dataset loading, tokenisation, vocabulary, partitioning
├── data/datasets/               # Dholuo, Kalenjin and Kidawida sentence pairs (CSV)
├── db/                          # SQL schema reference
├── tests/                       # pytest suite
├── gunicorn.conf.py, Procfile, render.yaml, runtime.txt, requirements.txt
└── .env.example
```

Frontend:

```
frontend-synora/
├── app/
│   ├── page.tsx                 # landing page
│   ├── training/page.tsx        # join and run a training
│   └── dashboard/page.tsx       # live metrics and charts
├── components/                  # landing sections, shared navbar, UI primitives
├── lib/
│   ├── fl_client.ts             # federated client loop
│   ├── fl_model.ts              # TensorFlow.js model
│   ├── backend_detector.ts      # WebGPU / WebGL / CPU selection
│   ├── privacy_guard.ts         # blocks anything except weights and metrics
│   ├── weight_codec.ts          # weight serialisation
│   ├── api.ts, config.ts        # backend client and settings
└── public/                      # icons
```

## Getting started

### Prerequisites

- Python 3.11 or newer
- Node.js 20 or newer and npm
- Git

### 1. Backend

Windows (PowerShell):

```powershell
cd SYNORA
py -m venv venv
venv\Scripts\Activate.ps1
(Get-Content requirements.txt) | Where-Object { $_ -notmatch 'psycopg2' } | Set-Content req_local.txt
pip install -r req_local.txt
copy .env.example .env
python server/coordination_server.py
```

macOS / Linux:

```bash
cd SYNORA
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python server/coordination_server.py
```

The server runs at `http://127.0.0.1:5000`. Make sure `.env` contains `DATABASE_URL=sqlite:///local_test.db`, so a local run never touches a real database. The `psycopg2` driver is only needed for PostgreSQL, which is why the Windows commands skip it.

### 2. Frontend

```bash
cd frontend-synora
npm install
cp .env.local.example .env.local      # Windows: copy .env.local.example .env.local
npm run dev
```

Open `http://localhost:3000`. `.env.local` points the app at your local backend (`NEXT_PUBLIC_BACKEND_URL=http://localhost:5000`).

### 3. Try it

1. Open the **Training** page and start a training (choose the number of rounds and the data split).
2. Open the same page in one or more other browsers or devices and join the running session.
3. Watch the **Dashboard** for convergence curves, per-language scores and per-device metrics. Results can be exported as CSV or JSON.

## Configuration

Backend environment variables (see `.env.example`):

| Variable | Purpose |
|---|---|
| `DATABASE_URL` | Database connection. `sqlite:///local_test.db` locally, PostgreSQL (Supabase) in production. |
| `SECRET_KEY` | Secret key for the Flask app. Use a long random value in production. |
| `ALLOWED_ORIGINS` | Comma-separated list of allowed browser origins (CORS). `*` allows all. |
| `ADMIN_KEY` | Optional. Enables the maintenance `DELETE` endpoints (sent in the `X-Admin-Key` header). |
| `PORT`, `FLASK_ENV` | Server port and environment. |

Frontend: `NEXT_PUBLIC_BACKEND_URL` is the backend address. Remote backends must use HTTPS; plain `http://` is accepted only for `localhost`.

> Never commit `.env`. It holds secrets and is already listed in `.gitignore`.

## API overview

All routes are under `/api`. The most important ones:

| Method | Route | Description |
|---|---|---|
| GET | `/api/health` | Server health check |
| POST | `/api/clients/join` | A browser joins a session |
| POST | `/api/clients/leave` | A browser leaves |
| GET | `/api/sessions/current` | Current training session |
| GET | `/api/rounds/current` | Current round |
| POST | `/api/rounds/submit` | Submit local model weights for a round |
| GET | `/api/model/architecture` | Model description |
| GET | `/api/model/global` | Current global model weights |
| GET | `/api/dataset/shard` | The client's data shard |
| GET | `/api/metrics/rounds` | Per-round metrics for the charts |
| GET | `/api/export/csv` · `/api/export/json` | Export experiment results |

Older routes (`/register`, `/submit-update`, `/global-model` and others) remain as wrappers for backwards compatibility.

## Testing

```bash
cd SYNORA
python -m pytest tests -q
```

The suite has 67 tests (FedAvg, dataset loading, partitioning, and the full server flow). It always runs against a temporary SQLite database, never the production database.

## Deployment

- **Backend (Render).** `render.yaml` and `Procfile` start Gunicorn with `gunicorn.conf.py`. Set `DATABASE_URL`, `SECRET_KEY` and `ALLOWED_ORIGINS` in the Render dashboard.
- **Database (Supabase).** PostgreSQL. On every start, `ensure_schema()` creates missing tables and adds missing columns, so no manual migration is needed.
- **Frontend (Vercel).** Import the frontend repository and set `NEXT_PUBLIC_BACKEND_URL` to the Render service URL.

## Dataset

Sentence pairs (each with its Swahili translation) for three Kenyan languages, 72,876 in total:

| Language | Sentence pairs | Share |
|---|---|---|
| Dholuo | 23,446 | 32.2 % |
| Kalenjin | 28,101 | 38.6 % |
| Kidawida | 21,329 | 29.3 % |

Source: [thinkKenya/kenyan-low-resource-language-data](https://huggingface.co/datasets/thinkKenya/kenyan-low-resource-language-data) on Hugging Face. Synora uses the data for **language identification**; the Swahili column is not used and no translation takes place. Each simulated client trains on at most 2,000 samples, and the server validates on 300 held-out sentences per language.

## Privacy by design

- Raw text never reaches the browser: the server tokenises the data and sends only integer token ids. A browser uploads only model weights and two numeric values (accuracy and loss).
- A client-side privacy guard and a server-side check both reject payloads that contain anything else.
- Training settings are decided by the server, so a client cannot change how it trains.
- All traffic between the browser and a remote server uses HTTPS.

## Limitations and future work

- The browser clients are simulated on shards of one public dataset, not real users' private text.
- With clients on very different (non-IID) data partitions, accuracy can fluctuate between aggregations. Balancing client updates (for example FedProx) is future work.
- The free hosting tier limits the number of live clients (a cap of 30) and the number of clients per round (10).
- Planned: more languages, further tasks such as translation, and open-sourcing the toolkit.

## Sustainable Development Goals

| SDG | Contribution |
|---|---|
| **9** Industry, Innovation and Infrastructure | A research tool for low-resource languages that runs in any browser (target 9.5) |
| **10** Reduced Inequalities | Language technology for minority-language communities (target 10.2) |

## Team

**Group S26CS061**, Faculty of Information Technology and Computer Science, University of Central Punjab.

| Name | Registration no. |
|---|---|
| Kashaf Kamran | L1S23BSCS0187 |
| Saba Aftab | L1S23BSCS0197 |
| Amna Abdul Salam | L1S23BSCS0224 |

**Advisor / Product Owner:** Zulkifl Hasan

## Acknowledgements

- Dataset: ThinkKenya, *Kenyan low-resource language data* (Hugging Face).
- Federated Averaging: McMahan et al., *Communication-Efficient Learning of Deep Networks from Decentralized Data*, 2017.
- [TensorFlow.js](https://www.tensorflow.org/js), [Flask](https://flask.palletsprojects.com), [Next.js](https://nextjs.org), [Supabase](https://supabase.com).

---

<div align="center">

Built as a Final Year Project at the University of Central Punjab.

</div>
