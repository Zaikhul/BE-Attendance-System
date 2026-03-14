# Project Memory: Real-Time Attendance System (Face Recognition)

## 1. Project Overview
A real-time attendance system utilizing Computer Vision (Face Recognition) to automate employee check-in/out. The system focuses on high-speed processing via WebSockets and precise business logic for payroll/performance tracking. All datetime operations are strictly enforced in **Asia/Jakarta (WIB, UTC+7)**.

## 2. System Roles & Permissions
### Admin
- **User Management**: Create and manage access for Team Leaders and Employees.
- **Subordinate Mapping**: Assign employees to specific Team Leaders.
- **Embedding Training**: Trigger face embedding generation for the dataset.
- **Full System Access**: All API endpoints and WebSocket connections.

### Team Leader
- **Self-Attendance**: Perform face recognition check-in/out for themselves.
- **Subordinate Attendance**: Perform face recognition check-in/out for their assigned team members.
- **Read Access**: View employee lists and attendance logs.

### Employee
- **Passive Role**: Attendance is recorded for them by a Leader via face recognition. No direct system login.

## 3. Business Logic & Attendance Rules (WIB - Asia/Jakarta, UTC+7)
All rules below are evaluated **strictly in WIB timezone**. Naive datetimes are assumed UTC and converted automatically.

- **Check-In (IN)**: 07:30 WIB | **Check-Out (OUT)**: 16:30 WIB.
- **PRESENT**: If `IN ≤ 08:00 WIB` (Day Value = 1.0).
- **LATE**: If `IN > 08:00 WIB` (Day Value = 1.0).
- **HALF-DAY**: If `IN > 08:00 WIB` AND `OUT < 15:00 WIB` (Day Value = 0.5).
- **Overtime (OT) Points**: `+0.5 points` for every **30 minutes** of accumulated overtime (Early IN < 07:30 or Late OUT > 16:30). Calculated using **floor** (partial intervals are discarded).
- **HALF-DAY & OT Rule**: Employees classified as `HALF_DAY` are **ineligible** for Overtime points. OT is always `0.0` for half-day records.
- **Same-Day Validation**: Check-Out must occur on the **same WIB calendar date** as Check-In. Cross-midnight check-outs are rejected.
- **Daily Cycle**: Each employee receives exactly one IN and one OUT per calendar day. A third scan returns `already_recorded`.

## 4. Technical Stack
- **Backend**: Python 3.10+ (FastAPI), fully async (`async/await`).
- **Communication**: WebSockets (authenticated via JWT query parameter).
- **CV Engine**: InsightFace (`buffalo_l` model, 512-d embeddings).
- **Database**: PostgreSQL 14+ with `pgvector` extension.
- **ORM**: SQLAlchemy 2.0 (async) with asyncpg driver.
- **Migrations**: Alembic (async runner).
- **Auth**: JWT (python-jose) + bcrypt (passlib), RBAC via FastAPI Depends.
- **Server**: Uvicorn.

## 5. Workflow Constraints
1. **Real-Time**: Process frames via WebSocket. Only authenticated Admin/Leader connections are accepted.
2. **Hybrid Rendering**: The backend performs detection/recognition and returns only **JSON data** (face coordinates + identity). No image encoding or bounding-box drawing is done server-side — the frontend renders overlays using the returned coordinates. This saves CPU and bandwidth.
3. **Dataset Identity**: The **folder name** in `data/dataset/` is the primary identity source. For example, `data/dataset/Zaikhul Sulthon S/` means the employee's display name is `"Zaikhul Sulthon S"`. The `.npy` embedding file uses the same folder name as its filename.
4. **Efficiency**: Face embeddings (512-d vectors) are cached **in-memory** at startup. Disk `.npy` files serve as persistence/backup only. Cache is auto-refreshed after training.
5. **Frame Pre-processing**: Incoming video frames are downscaled to a maximum of **640×480** before being passed to the recognition engine.
6. **Concurrency Control**: Attendance recording uses `SELECT ... FOR UPDATE` to prevent race conditions from concurrent WebSocket frames creating duplicate records.
7. **Cycle**: Daily one "IN" and one "OUT" logic per employee.
8. **Dependency Injection**: All new API routes and services **must** follow the established FastAPI `Depends()` pattern for database sessions and authentication.
9. **Schema Changes**: All database schema modifications **must** be handled through Alembic migrations. Direct DDL changes are prohibited.

## 6. Project Structure
All development must follow this directory structure to maintain modularity:

```text
root/
├── alembic/                    # Database migrations (Alembic)
│   ├── env.py                  # Async migration runner
│   ├── script.py.mako          # Migration file template
│   └── versions/               # Auto-generated migration files
├── app/
│   ├── main.py                 # Entry point (FastAPI + lifespan startup)
│   ├── api/                    # API Routes (v1, RBAC-protected)
│   │   ├── auth.py             # Login for Admin & Leader
│   │   ├── employee.py         # CRUD for employees
│   │   ├── attendance.py       # HTTP endpoints for attendance logs
│   │   └── training.py         # Trigger embedding generation
│   ├── core/                   # System-wide configuration & security
│   │   ├── config.py           # Env vars (Settings) + business-rule constants
│   │   ├── security.py         # JWT creation/verification, bcrypt hashing
│   │   └── dependencies.py     # Auth & RBAC guards (Depends)
│   ├── db/                     # Database management
│   │   ├── session.py          # Async engine & session factory
│   │   └── base.py             # Import all models for Alembic
│   ├── models/                 # SQLAlchemy ORM models
│   │   ├── user.py             # Admin/Leader/Employee + pgvector embedding
│   │   └── attendance.py       # Daily IN/OUT, status, OT points
│   ├── schemas/                # Pydantic validation models
│   │   └── schemas.py          # Request/response schemas
│   ├── services/               # Core business logic
│   │   ├── face_service.py     # Detection, recognition & in-memory cache
│   │   ├── trainer_service.py  # Dataset → embedding pipeline + cache sync
│   │   └── attendance_logic.py # OT points, Late, Half-day, date validation
│   └── websocket/              # WebSocket handlers
│       └── stream.py           # Frame processing + attendance recording
├── data/
│   ├── dataset/                # Employee photos (organized by folder name = display name)
│   │   ├── Zaikhul Sulthon S/  # Folder name = employee display name
│   │   └── John Doe/
│   └── embeddings/             # Persisted .npy files (backup of in-memory cache)
├── tests/
│   └── test_attendance_logic.py # Unit tests for business logic
├── .env.example                # Environment variable template
├── alembic.ini                 # Alembic configuration
├── requirements.txt            # Python dependencies
├── README.md                   # Project documentation
└── Memory.md                   # This specification file (source of truth)
```

## 7. Configuration Architecture
- **Environment-dependent** values (database URL, secret key, debug flag) are loaded from `.env` via `pydantic-settings` in `app/core/config.py`.
- **Business-rule constants** (schedule times, OT intervals, face similarity threshold) are **hardcoded** in `app/core/config.py` as module-level constants. They are not read from `.env`.

## 8. Security Model
- **HTTP API**: All endpoints (except `/auth/login` and `/` health check) require a valid JWT Bearer token. Role-based guards (`require_admin`, `require_leader_or_admin`) enforce permissions.
- **WebSocket**: JWT is passed as a `?token=` query parameter during the handshake. The connection is rejected with code `1008` if the token is missing, invalid, or belongs to a non-authorized role.
- **Audit Trail**: Every attendance record includes a `recorded_by` field identifying which Leader or Admin performed the recognition.

## 9. Project Goal
To provide a lightweight, accurate, and scalable attendance solution that replaces manual input with automated biometric verification.