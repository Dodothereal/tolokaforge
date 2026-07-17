"""Interactive REPL that drives an Open-Agent-Loop session from the terminal.

Entered from :class:`~tolokaforge.dx.live_panel.LiveRunDisplay` when the user
presses ``i`` on a focused trial whose config enables the intervener. The
Rich Live is stopped and the panel's keyboard listener is suspended before
this module runs — this REPL owns stdin/stdout for its lifetime and returns
control to the panel when the user issues ``/quit``.

Command grammar (kept aligned with
:mod:`intervener.controllers.keyboard` so operators do not learn two
prompts):

* bare Enter          → ``Resume`` (step / let the agent keep running)
* free text           → ``InjectMessage`` with the text as ``content``
* ``/pause``          → ``Pause`` the trial at the next safe seam
* ``/resume``         → ``Resume`` an active pause
* ``/kill <reason>``  → ``Kill`` the trial immediately
* ``/help`` / ``/?``  → emit the grammar again
* ``/quit`` / Ctrl-D  → leave the REPL (trial continues running)

Events published by the loop while the REPL is open are pulled off the
session on a small daemon thread and written to stdout so the user can see
what the agent is doing between commands.
"""

from __future__ import annotations

import sys
import threading
from datetime import UTC, datetime
from typing import TextIO

from tolokaforge.session.events import TrialEvent
from tolokaforge.session.in_process import InProcessTrialSession
from tolokaforge.session.interventions import (
    InjectMessage,
    Kill,
    Pause,
    Resume,
)
from tolokaforge.session.protocols import ParticipantHandle

__all__ = ["run_repl"]

_HELP = """\
Interactive-mode commands:
  <Enter>              — resume/step the trial
  <text>               — inject a user-role message into the next agent turn
  /pause               — pause the trial at the next safe seam
  /resume              — resume an active pause
  /kill <reason>       — terminate the trial with the given reason
  /help                — emit this help
  /quit                — leave interactive mode (trial continues running)
"""


def run_repl(
    *,
    session: InProcessTrialSession,
    handle: ParticipantHandle,
    trial_id: str,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
) -> None:
    """Drive ``session`` interactively until the user exits.

    The caller MUST have already ``attach``-ed ``handle`` and MUST call
    ``session.detach(handle)`` after this function returns. This function
    does not manage attachment lifetime so it stays testable with a stubbed
    :class:`ParticipantHandle`.
    """
    stdin = stdin if stdin is not None else sys.stdin
    stdout = stdout if stdout is not None else sys.stdout

    def emit(msg: str, *, end: str = "\n") -> None:
        stdout.write(msg + end)
        stdout.flush()

    emit(f"── interactive mode · {trial_id} ──")
    emit("Type /help for commands. /quit to leave (trial keeps running).")

    last_seq = _EventPump(session=session, handle=handle, out=stdout).start()

    while True:
        try:
            emit("[interactive] > ", end="")
            raw = stdin.readline()
        except KeyboardInterrupt:
            emit("")
            break
        if raw == "":  # EOF (Ctrl-D)
            emit("")
            break
        stripped = raw.rstrip("\n").strip()
        env = _env(trial_id=trial_id, handle=handle, seq=last_seq.value)

        if stripped == "":
            _submit(session, handle, Resume(**env), out=stdout)
            continue
        if stripped in ("/quit", "/exit"):
            break
        if stripped in ("/help", "/?", "?"):
            emit(_HELP)
            continue
        if stripped == "/pause":
            _submit(session, handle, Pause(**env), out=stdout)
            continue
        if stripped == "/resume":
            _submit(session, handle, Resume(**env), out=stdout)
            continue
        if stripped.startswith("/kill"):
            reason = stripped[len("/kill") :].strip() or "user-requested kill"
            _submit(session, handle, Kill(**env, reason=reason), out=stdout)
            continue
        if stripped.startswith("/"):
            emit(f"unknown command: {stripped!r}. Type /help for the list.")
            continue

        _submit(session, handle, InjectMessage(**env, content=stripped), out=stdout)


def _env(*, trial_id: str, handle: ParticipantHandle, seq: int) -> dict:
    return {
        "trial_id": trial_id,
        "attach_to_seq": seq,
        "participant_id": handle.participant_id,
        "timestamp": datetime.now(UTC),
    }


def _submit(
    session: InProcessTrialSession,
    handle: ParticipantHandle,
    intervention,
    *,
    out: TextIO,
) -> None:
    ack = session.interventions().submit(handle, intervention)
    out.write(f"    → {ack.intervention_kind}: {ack.outcome}\n")
    out.flush()


class _SeqBox:
    """Thread-safe container for the most-recent event ``seq``."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._value = 0

    @property
    def value(self) -> int:
        with self._lock:
            return self._value

    def update(self, seq: int) -> None:
        with self._lock:
            if seq > self._value:
                self._value = seq


class _EventPump:
    """Daemon-thread event drain that writes event summaries to ``out``.

    Also tracks the most-recent event ``seq`` so the REPL can use it as
    ``attach_to_seq`` on submitted interventions. Iteration stops when the
    session closes (the queue yields a terminal sentinel that
    :meth:`iter_events` translates to loop-exit).
    """

    def __init__(
        self,
        *,
        session: InProcessTrialSession,
        handle: ParticipantHandle,
        out: TextIO,
    ) -> None:
        self._session = session
        self._handle = handle
        self._out = out
        self._seq = _SeqBox()

    def start(self) -> _SeqBox:
        thread = threading.Thread(
            target=self._run, name="tolokaforge-interactive-events", daemon=True
        )
        thread.start()
        return self._seq

    def _run(self) -> None:
        for event in self._session.events().iter_events(self._handle):
            self._seq.update(event.seq)
            self._out.write(f"    · seq={event.seq} {_format_event(event)}\n")
            self._out.flush()


def _format_event(event: TrialEvent) -> str:
    kind = getattr(event, "kind", type(event).__name__)
    parts = [str(kind)]
    for attr in ("content", "message", "text", "call_id", "tool_name", "reason"):
        val = getattr(event, attr, None)
        if val is None:
            continue
        s = str(val)
        if len(s) > 80:
            s = s[:77] + "…"
        parts.append(f"{attr}={s!r}")
    return " ".join(parts)
