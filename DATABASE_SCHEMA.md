# DATABASE_SCHEMA.md — MySQL & Typesense Schemas

## 1. MySQL 8.0 (`Ai_attendance`) — System of Record
Managed by `init_db_and_load_state()` in `aiface-backend/attendance_core.py` (`InnoDB`, `utf8mb4_unicode_ci`).

### Table: `employees`
| Column | Type | Constraints / Default | Purpose |
| :--- | :--- | :--- | :--- |
| `id` | `INT` | `AUTO_INCREMENT PRIMARY KEY` | Internal numeric PK |
| `emp_id` | `VARCHAR(50)` | `UNIQUE NOT NULL`, `INDEX idx_emp_id` | Public unique employee identifier |
| `name` | `VARCHAR(100)` | `NOT NULL` | Display name |
| `photo_url` | `VARCHAR(255)` | `DEFAULT ''` | Primary aligned registration photo URL (`/employee_photos/...`) |
| `latest_live_photo` | `VARCHAR(255)` | `DEFAULT ''` | Latest live punch photo URL |
| `latest_live_timestamp` | `VARCHAR(50)` | `DEFAULT ''` | IST timestamp (`YYYY-MM-DD HH:MM:SS`) of last punch |
| `embedding_json` | `LONGTEXT` | `NOT NULL` | JSON array of 512-dim L2-normalized FaceNet embeddings |
| `created_at` | `TIMESTAMP` | `DEFAULT CURRENT_TIMESTAMP` | Row creation time |

### Table: `attendance`
| Column | Type | Constraints / Default | Purpose |
| :--- | :--- | :--- | :--- |
| `id` | `INT` | `AUTO_INCREMENT PRIMARY KEY` | Log ID (`#id`) |
| `user_id` | `VARCHAR(50)` | `NOT NULL`, `INDEX idx_user_status` | Matched `emp_id` or `'UNKNOWN'` |
| `name` | `VARCHAR(100)` | `NOT NULL` | Employee name or `'Unknown Visitor'` |
| `camera_id` | `VARCHAR(50)` | `NOT NULL DEFAULT 'SYSTEM_CAM'` | Gate / camera identifier |
| `photo_url` | `LONGTEXT` | Nullable | Display thumbnail URL (`/captures/...`) |
| `live_photo_url` | `LONGTEXT` | Nullable | Latest captured frame URL |
| `registered_photo_url` | `VARCHAR(255)` | `DEFAULT ''` | Reference registered photo URL |
| `similarity_score` | `VARCHAR(20)` | `DEFAULT '-'` | Formatted cosine similarity (`0.9100`) |
| `login_time` | `VARCHAR(50)` | `INDEX idx_login_date` | Check-in IST timestamp (`YYYY-MM-DD HH:MM:SS`) |
| `logout_time` | `VARCHAR(50)` | `DEFAULT '-'` | Check-out IST timestamp |
| `duration` | `VARCHAR(50)` | `DEFAULT '-'` | Shift duration (`HH:MM:SS`) |
| `status` | `VARCHAR(50)` | `DEFAULT 'IN OFFICE'`, `INDEX idx_user_status` | `'IN OFFICE'`, `'CHECKED OUT'`, `'UNAUTHORIZED'` |
| `created_at` | `TIMESTAMP` | `DEFAULT CURRENT_TIMESTAMP` | Row creation time |

---

## 2. Typesense (`27.1`, Port `8109`) — Primary Vector Search Index
Maintained automatically in `aiface-backend/typesense_vector_store.py`. Queried exclusively via `POST /multi_search`.

### Collection: `employee_face_embeddings` (`TYPESENSE_COLLECTION`)
- Document ID: `"{emp_id}__{index}"`
- Fields:
  - `emp_id`: `string`
  - `name`: `string`
  - `embedding`: `float[]` (`num_dim: 512`, `vec_dist: "cosine"`)

### Collection: `unknown_visitor_embeddings` (`TYPESENSE_UNKNOWN_COLLECTION`)
- Document ID: `"{record_id}"`
- Fields:
  - `record_id`: `int64` (references `attendance.id` for active last-18h `UNAUTHORIZED` entries)
  - `login_time`: `string`
  - `embedding`: `float[]` (`num_dim: 512`, `vec_dist: "cosine"`)
