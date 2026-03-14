# Real-Time Attendance System

A high-performance, real-time attendance system powered by **Face Recognition** (InsightFace). Employees are automatically identified via live camera frames streamed over WebSockets, and their attendance is recorded with precise business logic for **Late detection**, **Half-day classification**, and **Overtime (OT) point calculation** — all operating in **Western Indonesian Time (WIB, UTC+7)**.

## Key Features

- **Real-Time Face Recognition** — Live frames processed via WebSocket; no manual input required.
- **Automated Attendance Logic** — Late status, half-day classification, and OT points calculated automatically.
- **Role-Based Access Control** — Admin and Team Leader roles with enforced permissions on every endpoint.
- **Vector-Based Matching** — 512-dimensional face embeddings stored in PostgreSQL via `pgvector` for fast cosine similarity lookups.
- **In-Memory Embedding Cache** — Embeddings loaded at startup for sub-millisecond matching; no per-frame disk I/O.
- **Async-First Architecture** — Built entirely with `async/await` for non-blocking database and network operations.

---

## Tech Stack

| Layer | Technology |
|-------|------------|
| **Framework** | FastAPI |
| **Communication** | WebSockets |
| **CV Engine** | InsightFace (`buffalo_l` model, ONNX Runtime) |
| **Image Processing** | OpenCV |
| **Database** | PostgreSQL + pgvector |
| **ORM** | SQLAlchemy 2.0 (async) |
| **Migrations** | Alembic |
| **Auth** | JWT (python-jose) + bcrypt (passlib) |
| **Server** | Uvicorn |

---

## Business Rules (WIB Timezone)

All attendance operations are evaluated in **Western Indonesian Time (Asia/Jakarta, UTC+7)**.

### Schedule

| Event | Time |
|-------|------|
| **Check-In (IN)** | 07:30 WIB |
| **Check-Out (OUT)** | 16:30 WIB |

### Status Classification

| Status | Condition | Day Value |
|--------|-----------|-----------|
| **PRESENT** | IN ≤ 08:00 | 1.0 |
| **LATE** | IN > 08:00 | 1.0 |
| **HALF-DAY** | IN > 08:00 **AND** OUT < 15:00 | 0.5 |

### Overtime (OT) Points

| Rule | Detail |
|------|--------|
| **Early IN** | Each minute before 07:30 accumulates toward OT |
| **Late OUT** | Each minute after 16:30 accumulates toward OT |
| **Calculation** | `+0.5 points` per **30-minute block** (floor-based) |
| **Half-day Exception** | Employees with `HALF_DAY` status receive **0.0 OT points** |

**Example:** Employee arrives at `07:00` (+30 min early) and leaves at `17:30` (+60 min late) → 90 min total → **3 intervals × 0.5 = 1.5 OT points**.

---

## Getting Started

### Prerequisites

- **Python** 3.10+
- **PostgreSQL** 14+ with the [`pgvector`](https://github.com/pgvector/pgvector) extension installed
- **Git**

### 1. Clone & Setup Environment

```bash
git clone <https://github.com/Zaikhul/BE-Attendance-System.git>
cd Backend

python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure Environment Variables

```bash
cp .env.example .env
```

Edit `.env` with your values:

```env
# Application
APP_NAME="Real-Time Attendance System"
DEBUG=false

# Database
DATABASE_URL=postgresql+asyncpg://postgres:yourpassword@localhost:5432/attendance_db

# JWT
SECRET_KEY=your-secret-key-here
ALGORITHM=HS256
ACCESS_TOKEN_EXPIRE_MINUTES=480
```

### 3. Prepare the Database

```bash
# Enable pgvector extension
psql -U postgres -d attendance_db -c "CREATE EXTENSION IF NOT EXISTS vector;"

# Generate and apply migrations
alembic revision --autogenerate -m "initial"
alembic upgrade head
```

### 4. Prepare Face Dataset

Organize employee photos under `data/dataset/`. **Folder names are used as the employee's display name**:

```
data/dataset/
├── Zaikhul Sulthon S/
│   ├── photo1.jpg
│   ├── photo2.jpg
│   └── photo3.jpg
├── John Doe/
│   ├── photo1.jpg
│   └── photo2.jpg
```

> **Tip:** Use 3–5 clear, front-facing photos per employee for best accuracy. The folder name will appear as the recognised identity in the WebSocket response.

---

## How to Run

### Start the Server

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

The API documentation is available at:
- **Swagger UI**: `http://localhost:8000/docs`
- **ReDoc**: `http://localhost:8000/redoc`

### Train Face Embeddings

After adding photos to `data/dataset/`, trigger training via the API:

```bash
# Train a single employee
curl -X POST http://localhost:8000/api/v1/training/train/emp_001 \
  -H "Authorization: Bearer <ADMIN_TOKEN>"

# Train all employees
curl -X POST http://localhost:8000/api/v1/training/train-all \
  -H "Authorization: Bearer <ADMIN_TOKEN>"
```

Embeddings are saved to `data/embeddings/` as `.npy` files and are automatically loaded into the in-memory cache.

---

## API & WebSocket Documentation

### REST API Endpoints

All endpoints are prefixed with `/api/v1`.

| Method | Endpoint | Auth | Description |
|--------|----------|------|-------------|
| `POST` | `/auth/login` | Public | Authenticate (Admin/Leader) and receive JWT |
| `GET` | `/employees/` | Leader, Admin | List all employees |
| `GET` | `/employees/{id}` | Leader, Admin | Get employee by ID |
| `POST` | `/employees/` | Admin | Create new employee |
| `PATCH` | `/employees/{id}` | Admin | Update employee |
| `DELETE` | `/employees/{id}` | Admin | Soft-delete employee |
| `GET` | `/attendance/` | Leader, Admin | Query attendance logs (filterable) |
| `GET` | `/attendance/{id}` | Leader, Admin | Get single attendance record |
| `POST` | `/training/train/{emp_id}` | Admin | Train embeddings for one employee |
| `POST` | `/training/train-all` | Admin | Batch-train all employees |

### WebSocket — Real-Time Stream (Hybrid Approach)

**Endpoint:** `ws://localhost:8000/ws/stream?token=<JWT>`

Authentication is performed during the handshake via the `token` query parameter. Only **Admin** and **Team Leader** roles are authorized.

The backend uses a **hybrid rendering** approach: it performs face detection and recognition, then returns **JSON coordinates and identity data only**. No image drawing is done server-side — the frontend renders bounding boxes using the returned data.

**Client sends** (JSON):

```json
{
  "frame": "<base64-encoded-JPEG>"
}
```

**Server responds** (JSON):

```json
{
  "status": "success",
  "name": "Zaikhul Sulthon S",
  "box": {
    "x": 120,
    "y": 45,
    "w": 180,
    "h": 210
  },
  "attendance_status": "ON_TIME"
}
```

**Response Fields:**

| Field | Type | Description |
|-------|------|-------------|
| `status` | `string` | `"success"` \| `"unknown"` \| `"no_face"` \| `"error"` |
| `name` | `string \| null` | Employee display name (from dataset folder) or `"Unknown"` |
| `box` | `object \| null` | Bounding box with `x`, `y`, `w`, `h` (relative to 640×480) |
| `attendance_status` | `string \| null` | `"ON_TIME"` \| `"LATE"` \| `"HALF_DAY"` \| `null` |

**Attendance Cycle:**

| Scan | Action |
|------|--------|
| 1st recognition of the day | Records **Check-IN** |
| 2nd recognition of the day | Records **Check-OUT** + computes status & OT |
| 3rd+ recognition | Returns `already_recorded` |

---

## Project Structure

```
Backend/
├── alembic/                    # Database migrations
│   ├── env.py                  # Async migration runner
│   ├── script.py.mako          # Migration template
│   └── versions/               # Generated migration files
├── app/
│   ├── main.py                 # FastAPI entry point + lifespan
│   ├── api/                    # HTTP route handlers
│   │   ├── auth.py             # POST /auth/login
│   │   ├── employee.py         # Employee CRUD (RBAC-protected)
│   │   ├── attendance.py       # Attendance log queries
│   │   └── training.py         # Embedding generation triggers
│   ├── core/                   # Configuration & security
│   │   ├── config.py           # Env vars + business-rule constants
│   │   ├── security.py         # JWT creation/verification, bcrypt
│   │   └── dependencies.py     # Auth dependencies & RBAC guards
│   ├── db/                     # Database layer
│   │   ├── session.py          # Async engine & session factory
│   │   └── base.py             # Model imports for Alembic
│   ├── models/                 # SQLAlchemy ORM models
│   │   ├── user.py             # User (Admin/Leader/Employee + pgvector)
│   │   └── attendance.py       # Daily IN/OUT records
│   ├── schemas/                # Pydantic validation models
│   │   └── schemas.py          # Request/response schemas
│   ├── services/               # Business logic layer
│   │   ├── attendance_logic.py # Late/Half-day/OT calculations
│   │   ├── face_service.py     # Detection, recognition & cache
│   │   └── trainer_service.py  # Dataset → embedding pipeline
│   └── websocket/              # Real-time handlers
│       └── stream.py           # Frame processing + attendance recording
├── data/
│   ├── dataset/                # Employee photos (folder name = display name)
│   └── embeddings/             # Generated .npy embedding files
├── tests/
│   └── test_attendance_logic.py # Unit tests (21 tests)
├── .env.example                # Environment variable template
├── alembic.ini                 # Alembic configuration
├── requirements.txt            # Python dependencies
├── Memory.md                   # Project specification
└── README.md                   # This file
```

---

## License

This project is for internal use. All rights reserved.
