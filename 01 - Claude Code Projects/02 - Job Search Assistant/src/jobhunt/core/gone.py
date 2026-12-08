"""Jobs a person marked as no longer posted (asked 2026-12-08).

A job board can keep listing a posting the employer has taken down. "It's no longer posted" in the
Not Interested dialog hides that job for the person, everywhere a job is offered to them (All Jobs,
New & Noteworthy and the email, the scoring queue and run audit, rescores, network openings),
without recording any feedback: it says nothing about whether they'd want the job, so scoring and
the preference profile never see it. Undo removes the mark.
"""

from jobhunt.core.users import current_user_id, job_is_visible
from jobhunt.db.connection import get_db


def not_gone_sql(user: str, job: str) -> str:
    """A SQL condition: the job isn't one this person marked as no longer posted."""
    return f"NOT EXISTS (SELECT 1 FROM job_gone g WHERE g.user_id = {user} AND g.job_id = {job})"


def mark(job_id: int) -> None:
    if not job_is_visible(job_id):
        raise LookupError(job_id)
    with get_db() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO job_gone (user_id, job_id) VALUES (?, ?)", (current_user_id(), job_id)
        )


def unmark(job_id: int) -> None:
    with get_db() as conn:
        conn.execute("DELETE FROM job_gone WHERE user_id = ? AND job_id = ?", (current_user_id(), job_id))


def is_gone(job_id: int) -> bool:
    with get_db() as conn:
        return (
            conn.execute(
                "SELECT 1 FROM job_gone WHERE user_id = ? AND job_id = ?", (current_user_id(), job_id)
            ).fetchone()
            is not None
        )
