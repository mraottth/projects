"""Applications that have waited too long go Cold (asked 2026-12-15, D-041).

A My Jobs row still at Waiting `COLD_AFTER_DAYS` after the person applied moves to `cold` on its own,
with a status-history row saying why. Cold counts as closed on My Jobs.

Time waiting runs from `applied_at` (people backdate it when adding jobs they applied to earlier),
else from when it last became Waiting, else from when it was tracked. It happens once per
application: one already moved to Cold before, and moved back to Waiting by hand, stays there.
Plain SQL, no Claude call: run before My Jobs is read and in each person's daily run.
"""

from jobhunt.db.connection import get_db

COLD_AFTER_DAYS = 60  # 45 at first; the owner moved it to 60 the same day
NOTE = f"no answer in {COLD_AFTER_DAYS} days"

_WAITING_SINCE = """COALESCE(
    a.applied_at,
    (SELECT MAX(h.changed_at) FROM application_status_history h
      WHERE h.application_id = a.id AND h.status = 'waiting'),
    a.created_at)"""

_DUE = f"""SELECT a.id FROM applications a
 WHERE a.user_id = ? AND a.status = 'waiting'
   AND julianday('now') - julianday({_WAITING_SINCE}) >= {COLD_AFTER_DAYS}
   AND NOT EXISTS (SELECT 1 FROM application_status_history h
                    WHERE h.application_id = a.id AND h.status = 'cold')"""


def sweep(user_id: int) -> int:
    """Moves the person's long-waiting applications to Cold; returns how many moved."""
    with get_db() as conn:
        ids = [r[0] for r in conn.execute(_DUE, (user_id,)).fetchall()]
        for app_id in ids:
            conn.execute(
                "UPDATE applications SET status = 'cold', updated_at = datetime('now') WHERE id = ?",
                (app_id,),
            )
            conn.execute(
                "INSERT INTO application_status_history (application_id, status, note) VALUES (?, 'cold', ?)",
                (app_id, NOTE),
            )
    return len(ids)
