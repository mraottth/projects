"""Settings' daily run audit (asked 2026-11-17): checks, sources, new and scored jobs, the queue."""

import json
from datetime import date

from fastapi.testclient import TestClient

from jobhunt.api.main import app
from jobhunt.core import run_audit, users
from jobhunt.core.settings import update_settings
from jobhunt.db.connection import get_db
from jobhunt.pipeline import daily_run

DAY = date(2026, 11, 17)
NOON = "2026-11-17 17:00:00"  # noon in New York


def _source(name, company=None, user_id=1, kind="custom_board") -> int:
    with get_db() as conn:
        sid = conn.execute(
            "INSERT INTO sources (kind, name, company_name, config_json) VALUES (?, ?, ?, '{}')",
            (kind, name, company),
        ).lastrowid
        conn.execute("INSERT INTO source_follows (user_id, source_id) VALUES (?, ?)", (user_id, sid))
    return sid


def _job(source_id, title, seen=NOON, location=None) -> int:
    with get_db() as conn:
        return conn.execute(
            "INSERT INTO jobs (source_id, dedupe_key, title, company, location, first_seen_at) "
            "VALUES (?, ?, ?, 'Acme', ?, ?)",
            (source_id, f"{source_id}-{title}", title, location, seen),
        ).lastrowid


def _score(job_id, at=NOON, user_id=1):
    with get_db() as conn:
        conn.execute(
            "INSERT INTO job_scores (user_id, job_id, scored_at, interest_fit, interest_score, "
            "candidate_fit, candidate_fit_score) VALUES (?, ?, ?, 'High', 80, 'Med', 50)",
            (user_id, job_id, at),
        )


def _queue(job_id, priority, screen=None, user_id=1):
    with get_db() as conn:
        conn.execute(
            "INSERT INTO scoring_queue (user_id, job_id, priority, screen) VALUES (?, ?, ?, ?)",
            (user_id, job_id, priority, screen),
        )


def _run(checked, failed=None, started="2026-11-17T19:00:00+00:00", user_id=1):
    fails = {str(k): v for k, v in (failed or {}).items()}
    with get_db() as conn:
        conn.execute(
            "INSERT INTO runs (user_id, run_date, started_at, finished_at, audit_json) "
            "VALUES (?, ?, ?, ?, ?)",
            (user_id, "2026-11-17", started, started, json.dumps({"checked": checked, "failed": fails})),
        )


def test_a_check_records_the_sources_it_read_and_those_that_failed(monkeypatch):
    good = _source("Good Board")
    bad = _source("Bad Org", company="Bad Org")
    users.create_user("bea@example.com", "Bea", status="approved")
    theirs = _source("Their Board", user_id=2)

    def read(source):
        if source["id"] == bad:
            raise RuntimeError("timed out")
        return [{"title": f"Job {source['id']}", "company": "Acme"}]

    monkeypatch.setattr(daily_run, "ADAPTERS", {"custom_board": read})
    daily_run.run_daily(only_user=1)
    with get_db() as conn:
        audit = json.loads(
            conn.execute("SELECT audit_json FROM runs WHERE user_id = 1 ORDER BY id DESC").fetchone()[0]
        )
    assert audit["checked"] == [good] and theirs not in audit["checked"]
    assert audit["failed"] == {str(bad): "timed out"}


def test_the_audit_for_a_day():
    board = _source("Big Board")
    org = _source("Acme", company="Acme")
    _source("Quiet Org", company="Quiet Org")
    gh = _source("Greenhouse Org", kind="ats_greenhouse")
    _run([board, org], failed={gh: "404"}, started="2026-11-17T19:00:00+00:00")
    _run([gh], started="2026-11-17T20:00:00+00:00")  # a later read clears the earlier failure
    _run([board], started="2026-11-16T19:00:00+00:00")  # another day

    a, b = _job(board, "Analyst"), _job(board, "Lead")
    _job(org, "Director")
    _job(board, "Old", seen="2026-11-15 12:00:00")
    _job(board, "Late night", seen="2026-11-18 03:00:00")  # 10pm on the 17th in New York
    _score(a)
    _score(b, at="2026-11-10 12:00:00")
    _score(b)  # a rescore

    out = run_audit.audit(DAY, "America/New_York")
    assert len(out["checks"]) == 2
    src = out["sources"]
    assert src["recorded"] and src["failed"] == []
    assert src["organizations"] == {"checked": 2, "total": 3}  # Acme, Greenhouse Org; not Quiet Org
    assert src["boards"] == {"checked": 1, "total": 1}
    assert out["new_jobs"] == [{"source": "Big Board", "jobs": 3}, {"source": "Acme", "jobs": 1}]
    assert [(s["title"], s["rescored"]) for s in out["scored"]] == [("Analyst", False), ("Lead", True)]
    assert out["failures"] == []
    assert [(c["kind"], c["scored"]) for c in out["checks"]] == [("score", 0), ("score", 0)]


def test_the_audit_tells_the_morning_read_from_a_scoring_check():
    with get_db() as conn:
        conn.execute(
            "INSERT INTO runs (user_id, run_date, started_at, finished_at, kind, llm_scored_count) "
            "VALUES (1, '2026-11-17', '2026-11-17T15:00:00+00:00', '2026-11-17T15:01:00+00:00', 'read', 0)"
        )
        conn.execute(
            "INSERT INTO runs (user_id, run_date, started_at, finished_at, kind, llm_scored_count) "
            "VALUES (1, '2026-11-17', '2026-11-17T19:00:00+00:00', '2026-11-17T19:05:00+00:00', 'score', 12)"
        )
    checks = run_audit.audit(DAY, "America/New_York")["checks"]
    assert [(c["kind"], c["scored"]) for c in checks] == [("read", 0), ("score", 12)]


def test_the_queue_is_in_scoring_order_and_counts_what_it_hides():
    one, two = _source("One"), _source("Two")
    first = _job(one, "Top of One")
    second = _job(two, "Top of Two")
    third = _job(one, "Second of One")
    dropped = _job(two, "Set aside")
    far = _job(two, "Far away", location="London, UK")
    for job, priority in ((first, 50), (third, 40), (second, 10), (far, 90)):
        _queue(job, priority)
    _queue(dropped, 99, screen="drop")
    with users.acting_as(1):
        update_settings({"prefilter_locations": ["DC"], "location_dealbreaker": True})
    q = run_audit.audit(DAY, "America/New_York")["queue"]
    # Round-robin like queue.select_batch: each source's best, then each source's second best.
    assert [j["title"] for j in q["jobs"]] == ["Top of One", "Top of Two", "Second of One"]
    assert (q["set_aside"], q["hidden"]) == (1, 1)


def test_the_route_is_per_person_and_checks_its_date():
    bea = users.create_user("bea@example.com", "Bea", status="approved")["id"]
    mine = _source("Mine")
    _score(_job(mine, "My job"))
    with TestClient(app) as http:
        assert http.get("/api/digest/run-audit?date=2026-11-17&tz=America/New_York").json()["scored"]
        theirs = http.get(
            "/api/digest/run-audit?date=2026-11-17&tz=America/New_York",
            headers={"X-Dev-User": "bea@example.com"},
        ).json()
        assert theirs["scored"] == [] and theirs["new_jobs"] == []
        assert http.get("/api/digest/run-audit?date=nope").status_code == 400
        assert http.get("/api/digest/run-audit?tz=Not/AZone").status_code == 200
    assert bea


def test_scored_jobs_come_best_first():
    board = _source("Board")
    with get_db() as conn:
        for title, interest, fit in (("Okay", 50, 40), ("Best", 90, 85), ("Weak", 20, 10)):
            job = _job(board, title)
            conn.execute(
                "INSERT INTO job_scores (user_id, job_id, scored_at, interest_fit, interest_score, "
                "candidate_fit, candidate_fit_score) VALUES (1, ?, ?, 'Med', ?, 'Med', ?)",
                (job, NOON, interest, fit),
            )
    scored = run_audit.audit(DAY, "America/New_York")["scored"]
    assert [s["title"] for s in scored] == ["Best", "Okay", "Weak"]


def _system_run(started, status="ok", error=None, errors=()):
    with get_db() as conn:
        conn.execute(
            "INSERT INTO runs (user_id, run_date, started_at, status, error, errors_json) "
            "VALUES (NULL, ?, ?, ?, ?, ?)",
            (started[:10], started, status, error, json.dumps({"errors": list(errors), "people": 2})),
        )


def _joined(day="2026-11-01 12:00:00", user_id=1):
    with get_db() as conn:
        conn.execute("UPDATE users SET created_at = ? WHERE id = ?", (day, user_id))


def test_the_calendar_colors_days_ran_failed_or_not():
    _joined()
    # Nov 14: ran. Nov 15: their part of the daily check failed. Nov 16: the whole run failed
    # before their part. Nov 17: the run failed after their part was recorded, so it ran for them.
    # Nov 13: failed in the morning, then a Refresh ran; the failure still shows.
    _run([], started="2026-11-14T19:00:00+00:00")
    _system_run("2026-11-15T19:00:00+00:00", errors=["Acme: timed out", "user 1: KeyError: 'x'"])
    _system_run("2026-11-16T19:00:00+00:00", status="failed", error="RuntimeError: boom")
    _system_run("2026-11-17T19:00:00+00:00", status="failed", error="RuntimeError: late")
    _run([], started="2026-11-17T19:00:00+00:00")
    _system_run("2026-11-13T14:00:00+00:00", status="running")  # never finished
    _run([], started="2026-11-13T20:00:00+00:00")
    cal = run_audit.calendar(date(2026, 11, 1), "America/New_York")
    days = cal["days"]
    assert cal["first"] == "2026-11-01" and cal["month"] == "2026-11"
    assert days["2026-11-12"] == "none" and days["2026-11-14"] == "ran"
    assert days["2026-11-15"] == "failed" and days["2026-11-16"] == "failed"
    assert days["2026-11-17"] == "ran" and days["2026-11-13"] == "failed"
    # The month's last day, or today while it's still that month (this ran in November first).
    assert "2026-10-31" not in days and max(days) == min(cal["today"], "2026-11-30")
    # Nov 11: only the 10am read ran, so nothing was scored yet (asked 2026-11-18).
    # Nov 10: the read, then the 2pm run, is a full day.
    with get_db() as conn:
        for started, kind in (
            ("2026-11-11T15:00:00+00:00", "read"),
            ("2026-11-10T15:00:00+00:00", "read"),
            ("2026-11-10T19:00:00+00:00", "score"),
        ):
            conn.execute(
                "INSERT INTO runs (user_id, run_date, started_at, kind) VALUES (1, ?, ?, ?)",
                (started[:10], started, kind),
            )
    days = run_audit.calendar(date(2026, 11, 1), "America/New_York")["days"]
    assert days["2026-11-11"] == "read" and days["2026-11-10"] == "ran"
    # Before the account was made, nothing is colored.
    assert run_audit.calendar(date(2026, 10, 1), "America/New_York")["days"] == {}


def test_the_audit_says_why_a_day_failed_and_only_the_admin_sees_the_apps_error():
    _joined()
    bea = users.create_user("bea@example.com", "Bea", status="approved")["id"]
    _joined(user_id=bea)
    _system_run("2026-11-15T19:00:00+00:00", errors=[f"user {bea}: KeyError: 'x'"])
    _system_run("2026-11-16T19:00:00+00:00", status="failed", error="RuntimeError: boom")
    with users.acting_as(1):
        assert run_audit.audit(date(2026, 11, 15), "America/New_York")["failures"] == []
        mine = run_audit.audit(date(2026, 11, 16), "America/New_York")["failures"]
        assert [f["message"] for f in mine] == ["The daily check failed: RuntimeError: boom"]
    with users.acting_as(bea):
        theirs = run_audit.audit(date(2026, 11, 15), "America/New_York")["failures"]
        assert [f["message"] for f in theirs] == ["Your part failed: KeyError: 'x'"]
        hidden = run_audit.audit(date(2026, 11, 16), "America/New_York")["failures"]
        assert [f["message"] for f in hidden] == ["The daily check failed"]


def test_the_calendar_route_checks_its_month():
    with TestClient(app) as http:
        assert http.get("/api/digest/run-calendar?month=2026-11&tz=America/New_York").status_code == 200
        assert http.get("/api/digest/run-calendar").json()["month"]
        assert http.get("/api/digest/run-calendar?month=nope").status_code == 400


def test_closed_and_dismissed_jobs_leave_the_queue_until_they_come_back():
    from jobhunt.core import queue, screening

    board = _source("Board")
    open_job, closed, passed = _job(board, "Open"), _job(board, "Closed"), _job(board, "Passed on")
    for job in (open_job, closed, passed):
        _queue(job, 50)
    with get_db() as conn:
        conn.execute("UPDATE jobs SET status = 'expired' WHERE id = ?", (closed,))
        conn.execute(
            "INSERT INTO feedback (user_id, job_id, interested, note) "
            "VALUES (1, ?, 'not_interested', 'Too senior')",
            (passed,),
        )

    waiting = [j["title"] for j in run_audit.audit(DAY, "America/New_York")["queue"]["jobs"]]
    assert waiting == ["Open"]
    to_screen, _ = screening._split([board])
    assert len(to_screen) == 1
    assert queue.select_batch(10) == [open_job]

    # The closed posting is listed again: it's waiting once more.
    with get_db() as conn:
        conn.execute("UPDATE jobs SET status = 'active' WHERE id = ?", (closed,))
        conn.execute("UPDATE scoring_queue SET status = 'pending' WHERE job_id = ?", (open_job,))
    assert sorted(queue.select_batch(10)) == sorted([open_job, closed])
