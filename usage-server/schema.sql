CREATE TABLE IF NOT EXISTS usage_sessions (
  device_id TEXT NOT NULL,
  session_id TEXT NOT NULL,
  duration_seconds INTEGER,
  PRIMARY KEY (device_id, session_id)
) WITHOUT ROWID;
