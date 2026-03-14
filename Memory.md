# Project Memory: Real-Time Attendance System (Face Recognition)

## 1. Project Overview
A real-time attendance system utilizing Computer Vision (Face Recognition) to automate employee check-in/out. The system focuses on high-speed processing via WebSockets and precise business logic for payroll/performance tracking.

## 2. System Roles & Permissions
### Admin
- **User Management**: Create and manage access for Team Leaders.
- **Subordinate Mapping**: Assign employees to specific Team Leaders.

### Team Leader
- **Self-Attendance**: Perform face recognition check-in/out for themselves.
- **Subordinate Attendance**: Perform face recognition check-in/out for their assigned team members.

## 3. Business Logic & Attendance Rules (Western Indonesian Time)
- **Check-In (IN)**: 07:30 WIB | **Check-Out (OUT)**: 16:30 WIB.
- **LATE**: If `IN > 08:00 WIB`.
- **HALF-DAY**: If `IN > 08:00 WIB` AND `OUT < 15:00 WIB` (Day Value = 0.5).
- **Overtime (OT) Points**: `+0.5 points` for every **30 minutes** of accumulated overtime (Early IN < 07:30 or Late OUT > 16:30).

## 4. Technical Stack
- **Backend**: Python (FastAPI).
- **Communication**: WebSockets.
- **CV Engine**: InsightFace.
- **Database**: PostgreSQL + pgvector.

## 5. Workflow Constraints
1. **Real-Time**: Process frames via WebSocket.
2. **Efficiency**: Use face embeddings (vectors) for comparison, not raw images.
3. **Cycle**: Daily one "IN" and one "OUT" logic.

## 6. Project Structure (Centralized Development)
The AI Agent must follow this directory structure to maintain modularity:

```text
root/
├── app/
│   ├── main.py              # Entry point for FastAPI & WebSocket
│   ├── api/                 # API Routes (v1)
│   │   ├── auth.py          # Login for Admin & Leader
│   │   ├── employee.py      # CRUD for employees
│   │   └── attendance.py    # Standard HTTP endpoints for logs
│   │   └── training.py      # Endpoint to trigger embedding generation
│   ├── core/                # System-wide configuration
│   │   ├── config.py        # Env vars, DB URL, Schedule Constants
│   │   └── security.py      # JWT and Password hashing
│   ├── db/                  # Database management
│   │   ├── session.py       # PostgreSQL engine & session
│   │   └── base.py          # Import all models for Alembic
│   ├── models/              # PostgreSQL Database Models
│   │   ├── user.py          # Admin/Leader/Employee data
│   │   └── attendance.py    # Logs, IN/OUT, OT Points
│   ├── schemas/             # Pydantic models (Data Validation)
│   ├── services/            # Core Business Logic
│   │   ├── face_service.py  # Face detection/recognition logic
│   │   ├── trainer_service.py # Logic for processing dataset to embeddings
│   │   └── attendance_logic.py # Calculations for OT points, Late, Half-day
│   └── websocket/           # WebSocket specific handlers
│       └── stream.py        # Frame processing loop
├── data/
│   ├── dataset/             # Organized by employee_id/name
│   │   ├── emp_001/
│   │   │   ├── img1.jpg
│   │   │   └── img2.jpg
│   │   └── emp_002/
│   └── embeddings/          # Exported .npy files (cache)
├── requirements.txt         # Dependency list
└── Memory.md                # This instruction file
```

## 7. Project Goal
To provide a lightweight, accurate, and scalable attendance solution that replaces manual input with automated biometric verification.