"""Session conversation memory for multi-turn clinical Q&A follow-ups."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class TurnRecord:
    question: str
    resolved_question: str
    top_condition: str
    specialty: str
    answer_summary: str


@dataclass
class SessionState:
    session_id: str
    active_condition: Optional[str] = None
    active_specialty: Optional[str] = None
    history: List[TurnRecord] = field(default_factory=list)


class ConversationMemory:
    """Tracks clinical context across multi-turn user questions."""

    def __init__(self, max_turns: int = 10) -> None:
        self.max_turns = max_turns
        self._sessions: Dict[str, SessionState] = {}

    def get_session(self, session_id: str = "default") -> SessionState:
        if session_id not in self._sessions:
            self._sessions[session_id] = SessionState(session_id=session_id)
        return self._sessions[session_id]

    def resolve_followup(self, question: str, session_id: str = "default") -> str:
        """If the question is a short/pronoun follow-up, anchor it to the active condition."""
        sess = self.get_session(session_id)
        if not sess.active_condition:
            return question
        q_low = question.lower().strip()
        pronouns = ("it", "its", "this", "this condition", "that", "same", "the patient", "here", "for this")
        follow_starters = ("what about", "how about", "and what", "what are the", "when to refer", "any red flags", "dosage", "investigations", "side effects", "monitoring", "contraindications")
        is_short = len(q_low.split()) <= 7
        if any(f" {p} " in f" {q_low} " for p in pronouns) or (is_short and any(q_low.startswith(s) for s in follow_starters)):
            if sess.active_condition.lower() not in q_low:
                return f"{question} (regarding {sess.active_condition})"
        return question

    def record_turn(
        self,
        session_id: str,
        question: str,
        resolved_question: str,
        top_condition: str,
        specialty: str,
        answer_summary: str,
    ) -> None:
        sess = self.get_session(session_id)
        if top_condition:
            sess.active_condition = top_condition
            sess.active_specialty = specialty
        sess.history.append(
            TurnRecord(
                question=question,
                resolved_question=resolved_question,
                top_condition=top_condition,
                specialty=specialty,
                answer_summary=answer_summary[:300],
            )
        )
        if len(sess.history) > self.max_turns:
            sess.history = sess.history[-self.max_turns :]

    def clear(self, session_id: str = "default") -> None:
        self._sessions.pop(session_id, None)
