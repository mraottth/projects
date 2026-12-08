"""'It's no longer posted' (asked 2026-12-08): a job a board still lists after the employer took it
down is hidden for the person everywhere, and recorded as nothing about what they want."""

from datetime import date

from fastapi.testclient import TestClient

from jobhunt.api.main import app
from jobhunt.core import digest, job_merge, queue, rescore, reset, run_audit, scoring, users
from jobhunt.db.connection import get_db

B = {"X-Dev-User": "b@example.com"}


def _source(*user_ids) -> int:
    with get_db() as conn:
        source = conn.execute(
            "INSERT INTO sources (kind, name, config_json) VALUES ('custom_board', 'Board', '{}')"
        ).lastrowid
        for uid in user_ids:
            conn.execute("INSERT INTO source_follows (user_id, source_id) VALUES (?, ?)", (uid, source))
    return source


def _job(title, source, user_id=1) -> int:
    with get_db() as conn:
        job = conn.execute(
            "INSERT INTO jobs (source_id, dedupe_key, title, company, description_text) "
            "VALUES (?, ?, ?, 'Civic Signal', 'x')",
            (source, f"k-{title}", title),
        ).lastrowid
        conn.execute(
            """INSERT INTO job_scores (user_id, job_id, model, interest_fit, interest_score,
               candidate_fit, candidate_fit_score, summary_text, rationale_text)
               VALUES (?, ?, 'claude', 'High', 90, 'High', 90, 's', 'r')""",
            (user_id, job),
        )
        conn.execute(
            "INSERT INTO digest_entries (user_id, digest_date, job_id, rank) VALUES (?, ?, ?, 1)",
            (user_id, digest.today_str(), job),
        )
    return job


def _queue(job, user_id=1):
    with get_db() as conn:
        conn.execute(
            "INSERT INTO scoring_queue (user_id, job_id, priority, status) VALUES (?, ?, 50, 'pending')",
            (user_id, job),
        )


def test_a_gone_job_is_hidden_everywhere_with_no_feedback():
    source = _source(1)
    gone, kept = _job("Analytics Lead", source), _job("Data Manager", source)
    waiting = _job("Waiting", source)
    _queue(waiting)
    http = TestClient(app)
    for job in (gone, waiting):
        assert http.post(f"/api/jobs/{job}/gone").status_code == 200

    assert [j["id"] for j in http.get("/api/jobs/ranked").json()] == [kept]
    assert [e["id"] for e in digest.get_digest(digest.today_str())] == [kept]
    assert run_audit.audit(date.today())["queue"]["jobs"] == []
    assert queue.select_batch(10) == []
    assert rescore.job_ids("all_jobs") == [kept]
    assert http.get(f"/api/jobs/{gone}").json()["gone"] is True

    # Not a signal: no feedback row, nothing in scoring's reasons.
    with get_db() as conn:
        assert conn.execute("SELECT COUNT(*) FROM feedback").fetchone()[0] == 0
    assert "Analytics Lead" not in scoring._passed_reasons_text()

    # Undo brings it back.
    assert http.delete(f"/api/jobs/{gone}/gone").json() == {"gone": False}
    assert sorted(j["id"] for j in http.get("/api/jobs/ranked").json()) == sorted([gone, kept])
    assert http.get(f"/api/jobs/{gone}").json()["gone"] is False


def test_its_only_for_the_person_who_marked_it():
    users.create_user("b@example.com", "Bea", status="approved")
    b = users.get_user_by_email("b@example.com")["id"]
    source = _source(1, b)
    job = _job("Analytics Lead", source)
    http = TestClient(app)
    http.post(f"/api/jobs/{job}/gone")
    assert [j["id"] for j in http.get("/api/jobs/ranked", headers=B).json()] == [job]
    # A job you can't see can't be marked.
    with get_db() as conn:
        other = conn.execute(
            "INSERT INTO jobs (source_id, dedupe_key, title, company) VALUES (?, 'k-x', 'Elsewhere', 'X')",
            (_source(),),
        ).lastrowid
    assert http.post(f"/api/jobs/{other}/gone").status_code == 404


def test_start_over_and_a_merge_handle_the_mark():
    source = _source(1)
    job = _job("Analytics Lead", source)
    TestClient(app).post(f"/api/jobs/{job}/gone")
    reset.delete_all_data()
    with get_db() as conn:
        assert conn.execute("SELECT COUNT(*) FROM job_gone").fetchone()[0] == 0

    # A pasted job marked gone that merges into a source's copy keeps one mark, on that copy.
    source = _source(1)
    from_source = _job("Data Manager", source)
    with get_db() as conn:
        pasted = conn.execute(
            "INSERT INTO jobs (user_id, dedupe_key, title, company) "
            "VALUES (1, 'u1:p', 'Data Manager', 'Civic Signal')"
        ).lastrowid
        conn.execute("INSERT INTO job_gone (user_id, job_id) VALUES (1, ?)", (pasted,))
        conn.execute("INSERT INTO job_gone (user_id, job_id) VALUES (1, ?)", (from_source,))
        job_merge.merge_into(pasted, from_source, 1)
        rows = conn.execute("SELECT job_id FROM job_gone").fetchall()
    assert [r[0] for r in rows] == [from_source]
