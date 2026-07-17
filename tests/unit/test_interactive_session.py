"""Unit coverage for the terminal-dx interactive REPL — command grammar and
attach-to-seq bookkeeping — driven against a real :class:`InProcessTrialSession`
with an :class:`io.StringIO` pair standing in for stdin/stdout.
"""

from __future__ import annotations

import io

import pytest

from tolokaforge.dx.interactive_session import _SeqBox, run_repl
from tolokaforge.session.in_process import InProcessTrialSession
from tolokaforge.session.interventions import (
    InjectMessage,
    Kill,
    Pause,
    Resume,
)
from tolokaforge.session.protocols import ParticipantRole


@pytest.fixture
def session() -> InProcessTrialSession:
    return InProcessTrialSession(trial_id="t:0")


def _drive(session: InProcessTrialSession, script: str) -> tuple[list, io.StringIO]:
    handle = session.attach(participant_id="test", role=ParticipantRole.ADMIN)
    stdin = io.StringIO(script)
    stdout = io.StringIO()
    run_repl(
        session=session,
        handle=handle,
        trial_id="t:0",
        stdin=stdin,
        stdout=stdout,
    )
    session.detach(handle)
    # snapshot() exposes the intervention history under "interventions"
    snap = session.snapshot()
    return snap["interventions"], stdout


def test_bare_enter_submits_resume(session):
    interventions, _ = _drive(session, "\n/quit\n")
    kinds = [i["intervention"]["kind"] for i in interventions]
    assert kinds == ["resume"]


def test_free_text_submits_inject_message(session):
    interventions, _ = _drive(session, "try /v2/auth first\n/quit\n")
    assert len(interventions) == 1
    assert interventions[0]["intervention"]["kind"] == "inject_message"
    assert interventions[0]["intervention"]["content"] == "try /v2/auth first"


def test_pause_command(session):
    interventions, _ = _drive(session, "/pause\n/quit\n")
    assert [i["intervention"]["kind"] for i in interventions] == ["pause"]


def test_resume_command(session):
    interventions, _ = _drive(session, "/resume\n/quit\n")
    assert [i["intervention"]["kind"] for i in interventions] == ["resume"]


def test_kill_with_reason(session):
    interventions, _ = _drive(session, "/kill agent went off-rails\n/quit\n")
    assert len(interventions) == 1
    kill = interventions[0]["intervention"]
    assert kill["kind"] == "kill"
    assert kill["reason"] == "agent went off-rails"


def test_kill_without_reason_uses_default(session):
    interventions, _ = _drive(session, "/kill\n/quit\n")
    assert interventions[0]["intervention"]["reason"] == "user-requested kill"


def test_help_prints_grammar_and_does_not_submit(session):
    interventions, stdout = _drive(session, "/help\n/quit\n")
    assert interventions == []
    assert "Interactive-mode commands" in stdout.getvalue()


def test_unknown_slash_command_does_not_submit(session):
    interventions, stdout = _drive(session, "/bogus\n/quit\n")
    assert interventions == []
    assert "unknown command" in stdout.getvalue()


def test_eof_leaves_repl_without_submit(session):
    # No trailing /quit — EOF terminates the readline loop.
    interventions, _ = _drive(session, "")
    assert interventions == []


def test_seq_box_is_monotonic():
    """SeqBox is what the event pump uses to track attach_to_seq for
    interventions — must be monotonic under concurrent updates."""
    box = _SeqBox()
    assert box.value == 0
    box.update(1)
    box.update(0)  # stale — ignored
    box.update(5)
    box.update(3)  # stale — ignored
    assert box.value == 5


def test_intervention_types_are_registered_variants(session):
    """Guard against grammar drift: every command that submits must produce
    one of the four intervention types we advertise."""
    interventions, _ = _drive(session, "hello\n/pause\n/resume\n/kill boom\n/quit\n")
    kinds = [i["intervention"]["kind"] for i in interventions]
    assert kinds == ["inject_message", "pause", "resume", "kill"]
    # Round-trip through the strict types to catch pydantic-shape regressions.
    types = [
        InjectMessage,
        Pause,
        Resume,
        Kill,
    ]
    for i, cls in zip(interventions, types, strict=True):
        cls(**i["intervention"])
