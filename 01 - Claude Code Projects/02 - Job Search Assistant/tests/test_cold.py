"""Applications left at Waiting 45+ days go Cold on their own (asked 2026-12-15, D-041)."""

import sqlite3

from fastapi.testclient import TestClient

from jobhunt.api.main import app
from jobhunt.core import cold, users
from jobhunt.db import connection
from jobhunt.db.connection import get_db

B = {"X-Dev-User": "b@example.com"}


def _track(title, status="waiting", days_ago=None, user_id=1) -> int:
    """A tracked pasted job; `days_ago` sets applied_at that many days back (None leaves it empty)."""
    with get_db() as conn:
        job = conn.execute(
            "INSERT INTO jobs (user_id, dedupe_key, title, company) VALUES (?, ?, ?, 'Acme')",
            (user_id, f"u{user_id}:{title}", title),
        ).lastrowid
        applied = f"datetime('now', '-{days_ago} days')" if days_ago is not None else "NULL"
        app_id = conn.execute(
            f"INSERT INTO applications (user_id, job_id, status, applied_at) VALUES (?, ?, ?, {applied})",
            (user_id, job, status),
        ).lastrowid
        conn.execute(
            "INSERT INTO application_status_history (application_id, status) VALUES (?, ?)", (app_id, status)
        )
    return app_id


def _statuses(http, headers=None) -> dict[int, str]:
    return {a["id"]: a["status"] for a in http.get("/api/applications", headers=headers).json()}


def test_waiting_past_45_days_goes_cold_once_my_jobs_loads():
    old, recent = _track("Old", days_ago=46), _track("Recent", days_ago=44)
    drafting, interviewing = _track("Draft", "saved", 90), _track("Talking", "interviewing", 90)
    http = TestClient(app)
    statuses = _statuses(http)
    assert statuses == {old: "cold", recent: "waiting", drafting: "saved", interviewing: "interviewing"}
    [row] = [a for a in http.get("/api/applications").json() if a["id"] == old]
    assert row["history"][-1]["status"] == "cold" and row["history"][-1]["note"] == cold.NOTE
    assert "Cold" in http.get("/api/applications/export.csv").text


def test_with_no_applied_date_it_counts_from_when_it_became_waiting():
    app_id = _track("No date")
    with get_db() as conn:
        conn.execute(
            "UPDATE application_status_history SET changed_at = datetime('now', '-50 days') "
            "WHERE application_id = ?",
            (app_id,),
        )
    assert cold.sweep(1) == 1
    fresh = _track("No date, fresh")
    assert cold.sweep(1) == 0
    assert _statuses(TestClient(app))[fresh] == "waiting"


def test_moved_back_to_waiting_it_stays_there():
    app_id = _track("Old", days_ago=60)
    http = TestClient(app)
    assert _statuses(http)[app_id] == "cold"
    assert http.patch(f"/api/applications/{app_id}", json={"status": "waiting"}).status_code == 200
    assert _statuses(http)[app_id] == "waiting"
    assert cold.sweep(1) == 0


def test_cold_can_be_picked_by_hand_and_only_your_own_are_swept():
    users.create_user("b@example.com", "Bea", status="approved")
    b = users.get_user_by_email("b@example.com")["id"]
    theirs = _track("Theirs", days_ago=60, user_id=b)
    mine = _track("Mine", days_ago=3)
    http = TestClient(app)
    _statuses(http)  # the admin's load sweeps only the admin's
    with get_db() as conn:
        row = conn.execute("SELECT status FROM applications WHERE id = ?", (theirs,)).fetchone()
    assert row[0] == "waiting"
    assert http.patch(f"/api/applications/{mine}", json={"status": "cold"}).status_code == 200
    assert _statuses(http)[mine] == "cold"
    assert _statuses(http, B)[theirs] == "cold"


def test_a_table_without_cold_is_rebuilt_keeping_its_rows(tmp_path, monkeypatch):
    db_path = tmp_path / "before-cold.db"
    schema = connection.SCHEMA_PATH.read_text().replace(", 'cold')),", ")),")
    conn = sqlite3.connect(db_path, isolation_level=None)
    conn.executescript(schema)
    conn.execute(
        "INSERT INTO users (id, email, status, is_admin) VALUES (1, 'admin@localhost', 'approved', 1)"
    )
    conn.execute("INSERT INTO jobs (id, user_id, dedupe_key, title, company) VALUES (7, 1, 'u1:a', 'A', 'X')")
    conn.execute(
        "INSERT INTO applications (id, user_id, job_id, status, notes) VALUES (5, 1, 7, 'waiting', 'keep me')"
    )
    conn.execute("INSERT INTO application_status_history (application_id, status) VALUES (5, 'waiting')")
    conn.close()

    monkeypatch.setattr(connection, "DB_PATH", db_path)
    connection.init_db()
    connection.init_db()  # nothing left to do the second time
    assert len(list((tmp_path / "backups").glob("jobhunt-*-before-migration.db"))) == 1
    with get_db() as conn:
        assert tuple(conn.execute("SELECT id, job_id, status, notes FROM applications").fetchone()) == (
            5,
            7,
            "waiting",
            "keep me",
        )
        conn.execute("UPDATE applications SET status = 'cold' WHERE id = 5")
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
