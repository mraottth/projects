import pytest

from jobhunt.core import profile
from jobhunt.db.connection import get_db
from tests.fakes import FakeAnthropicClient, FakeCreateResponse


def _insert_resume(label, raw_text, source_modified_at, is_archived=0):
    with get_db() as conn:
        conn.execute(
            """INSERT INTO resumes
               (user_id, kind, label, file_name, file_type, stored_path, raw_text,
                source_modified_at, is_archived)
               VALUES (1, 'resume', ?, ?, 'docx', '/tmp/x.docx', ?, ?, ?)""",
            (label, f"{label}.docx", raw_text, source_modified_at, is_archived),
        )


def test_rebuild_requires_resumes():
    with pytest.raises(ValueError, match="no resumes/cover letters"):
        profile.rebuild_candidate_profile()


def test_rebuild_orders_by_effective_date_not_upload_order(monkeypatch):
    # Insert newest first to prove ordering comes from source_modified_at, not insertion order.
    _insert_resume("newest", "NEWEST CONTENT MARKER", "2026-01-01T00:00:00")
    _insert_resume("oldest", "OLDEST CONTENT MARKER", "2020-01-01T00:00:00")

    client = FakeAnthropicClient(create_result=FakeCreateResponse("profile text"))
    monkeypatch.setattr(profile, "get_client", lambda: client)
    captured = {}
    orig_create = client.messages.create

    def spy_create(**kwargs):
        captured["content"] = kwargs["messages"][0]["content"]
        return orig_create(**kwargs)

    client.messages.create = spy_create

    profile.rebuild_candidate_profile()

    oldest_idx = captured["content"].index("OLDEST CONTENT MARKER")
    newest_idx = captured["content"].index("NEWEST CONTENT MARKER")
    assert oldest_idx < newest_idx


def test_rebuild_tags_archived_documents(monkeypatch):
    _insert_resume("old_one", "ARCHIVED CONTENT MARKER", "2020-01-01T00:00:00", is_archived=1)
    _insert_resume("current_one", "CURRENT CONTENT MARKER", "2026-01-01T00:00:00", is_archived=0)

    client = FakeAnthropicClient(create_result=FakeCreateResponse("profile text"))
    monkeypatch.setattr(profile, "get_client", lambda: client)
    captured = {}
    orig_create = client.messages.create

    def spy_create(**kwargs):
        captured["content"] = kwargs["messages"][0]["content"]
        return orig_create(**kwargs)

    client.messages.create = spy_create

    profile.rebuild_candidate_profile()

    lines = captured["content"].split("\n\n---\n\n")
    archived_block = next(line for line in lines if "ARCHIVED CONTENT MARKER" in line)
    current_block = next(line for line in lines if "CURRENT CONTENT MARKER" in line)
    assert "archived" in archived_block.split("\n")[0]
    assert "archived" not in current_block.split("\n")[0]


def test_rebuild_stores_profile_and_logs_usage(monkeypatch):
    _insert_resume("r1", "Some resume content.", "2026-01-01T00:00:00")
    monkeypatch.setattr(
        profile, "get_client", lambda: FakeAnthropicClient(create_result=FakeCreateResponse("built profile"))
    )

    text = profile.rebuild_candidate_profile()
    assert text == "built profile"
    assert profile.get_current_candidate_profile() == "built profile"

    with get_db() as conn:
        calls = conn.execute("SELECT * FROM llm_calls WHERE call_type = 'career_profile'").fetchall()
    assert len(calls) == 1


def test_set_candidate_profile_overrides_current_without_llm_call():
    _insert_resume("r1", "Some resume content.", "2026-01-01T00:00:00")
    with get_db() as conn:
        conn.execute(
            "INSERT INTO candidate_profile (user_id, text, model, source_resume_ids_json) "
            "VALUES (1, ?, 'x', '[]')",
            ("old profile",),
        )

    text = profile.set_candidate_profile("edited profile text")
    assert text == "edited profile text"
    assert profile.get_current_candidate_profile() == "edited profile text"

    with get_db() as conn:
        calls = conn.execute("SELECT * FROM llm_calls").fetchall()
    assert len(calls) == 0


def test_profile_prompts_use_first_name_not_surname():
    # Caught live: the profile called the user "Roth" (third-person style defaults to surname).
    assert "first name" in profile.SYSTEM_PROMPT
    assert "first name" in profile.REVISE_SYSTEM_PROMPT


FENCED = "```markdown\n**Career progression**\n\nMatt leads data teams.\n```"


def test_unfence_strips_only_a_wrapping_code_block():
    assert profile.unfence(FENCED) == "**Career progression**\n\nMatt leads data teams."
    assert profile.unfence("```\nplain\n```\n") == "plain"
    inner = "Intro.\n\n```\ncode\n```\n\nOutro."
    assert profile.unfence(inner) == inner
    assert profile.unfence("No fences here.") == "No fences here."


def test_revise_stores_profile_without_code_fence(monkeypatch):
    _insert_resume("r1", "Some resume content.", "2026-01-01T00:00:00")
    profile.set_candidate_profile("old profile")
    monkeypatch.setattr(
        profile, "get_client", lambda: FakeAnthropicClient(create_result=FakeCreateResponse(FENCED))
    )
    text = profile.revise_candidate_profile("make it shorter")
    assert text.startswith("**Career progression**")
    with get_db() as conn:
        stored = conn.execute("SELECT text FROM candidate_profile ORDER BY id DESC LIMIT 1").fetchone()
    assert "```" not in stored["text"]


def test_a_fenced_profile_already_saved_reads_unfenced():
    with get_db() as conn:
        conn.execute(
            "INSERT INTO candidate_profile (user_id, text, model, source_resume_ids_json) "
            "VALUES (1, ?, 'x', '[]')",
            (FENCED,),
        )
    assert profile.get_current_candidate_profile() == "**Career progression**\n\nMatt leads data teams."
