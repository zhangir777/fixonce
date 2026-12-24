"""A fix is the unit of shared memory: what broke, why, what repaired it, who proved it."""

import re
import uuid
from dataclasses import dataclass, field

_FIELDS = {
    "Symptoms": "symptoms",
    "Root cause": "root_cause",
    "Confirm first": "confirm_first",
    "Action": "action",
    "Learned from": "learned_from",
    "Supersedes": "supersedes",
}
_HEADER = re.compile(r"^FIX (fx-[0-9a-f]{8}) \| (.+)$", re.M)

_PII = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "[email]"),
    (re.compile(r"\b(?:\d[ -]?){13,19}\b"), "[card]"),
    (re.compile(r"\+?\d[\d ()-]{8,}\d"), "[phone]"),
    (re.compile(r"\b(?:ORD|INV|ACC)-\d+\b", re.I), "[ref]"),
]


def redact(text: str) -> str:
    """Remove customer data before anything becomes memory that other agents can read."""
    for pattern, label in _PII:
        text = pattern.sub(label, text)
    return text


@dataclass
class Fix:
    title: str
    symptoms: str
    root_cause: str
    confirm_first: str
    action: str
    learned_from: str = ""
    supersedes: str = ""
    id: str = field(default_factory=lambda: f"fx-{uuid.uuid4().hex[:8]}")

    def to_text(self) -> str:
        """Plain text on purpose: it survives any memory store and is readable by any agent."""
        lines = [f"FIX {self.id} | {_one_line(self.title)}"]
        for label, attr in _FIELDS.items():
            if value := getattr(self, attr):
                lines.append(f"{label}: {_one_line(value)}")
        return redact("\n".join(lines))

    @classmethod
    def from_text(cls, text: str) -> "Fix | None":
        header = _HEADER.search(text)
        if not header:
            return None
        values = {attr: "" for attr in _FIELDS.values()}
        for label, attr in _FIELDS.items():
            if m := re.search(rf"^{label}: (.+)$", text, re.M):
                values[attr] = m.group(1).strip()
        if not values["action"]:
            return None
        return cls(id=header.group(1), title=header.group(2).strip(), **values)


def _one_line(text: str) -> str:
    return " ".join(str(text).split())
