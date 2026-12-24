"""Memory interface used by the agents, and a local SQLite version of it.

`LocalMemory` follows the same rules as the Meko backend (private drafts, one-way promotion to
shared), so the app, the tests and the benchmark run without an account.
"""

import math
import re
import sqlite3
import uuid
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .fixes import Fix
from .world import search_docs


@dataclass
class Hit:
    fix: Fix
    score: float
    memory_id: str


class MemoryFailure(Exception):
    """The memory service failed. Not the same as "nothing found"."""


class Memory(Protocol):
    name: str

    async def open_conversation(self, agent_id: str, ticket_id: str, title: str) -> str: ...
    async def log(
        self, conv: str, agent_id: str, asked: str, answered: str, reasoning: str, plan: list[str]
    ) -> None: ...
    async def track_tokens(
        self, conv: str, model: str, tokens_in: int, tokens_out: int
    ) -> None: ...
    async def search(self, query: str, agent_id: str, conv: str) -> list[Hit]: ...
    async def save_draft(self, fix: Fix, agent_id: str, conv: str) -> str: ...
    async def approve(self, memory_id: str, agent_id: str, conv: str) -> None: ...
    async def shared(self) -> list[Fix]: ...
    async def docs(self, query: str, agent_id: str, conv: str) -> str: ...
    async def save_report(self, filename: str, text: str) -> None: ...
    async def close(self) -> None: ...


_STOP = set(
    "a an and are as at be been but by can cannot for from had has have how i if in is it its "
    "me my no not of on or our since so that the them then there they this to us was we were "
    "what when why will with you your please help hi hello still after every all any do does "
    "did just only now today yesterday".split()
)


def words(text: str) -> list[str]:
    result = []
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        if w in _STOP or len(w) < 2:
            continue
        for suffix in ("ing", "ed", "es", "s"):
            if w.endswith(suffix) and len(w) - len(suffix) >= 3:
                w = w[: -len(suffix)]
                break
        result.append(w)
    return result


def current_only(hits: list[Hit]) -> list[Hit]:
    """Drop fixes that a newer fix in the same result replaced."""
    replaced = {h.fix.supersedes for h in hits if h.fix.supersedes}
    return [h for h in hits if h.fix.id not in replaced]


class LocalMemory:
    name = "local"

    def __init__(self, path: str | Path = ":memory:", min_score: float = 2.5, limit: int = 3):
        self.db = sqlite3.connect(path)
        self.min_score, self.limit = min_score, limit
        self.db.executescript(
            """
            CREATE TABLE IF NOT EXISTS memories(
                id TEXT PRIMARY KEY, agent_id TEXT, conv TEXT, text TEXT, shared INTEGER DEFAULT 0);
            CREATE TABLE IF NOT EXISTS messages(
                conv TEXT, agent_id TEXT, asked TEXT, answered TEXT, reasoning TEXT, plan TEXT);
            CREATE TABLE IF NOT EXISTS tokens(
                conv TEXT, model TEXT, tokens_in INTEGER, tokens_out INTEGER);
            """
        )

    async def open_conversation(self, agent_id: str, ticket_id: str, title: str) -> str:
        return f"conv-{ticket_id}-{uuid.uuid4().hex[:6]}"

    async def log(self, conv, agent_id, asked, answered, reasoning, plan) -> None:
        row = (conv, agent_id, asked, answered, reasoning, "\n".join(plan))
        with self.db:
            self.db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?)", row)

    async def track_tokens(self, conv, model, tokens_in, tokens_out) -> None:
        with self.db:
            self.db.execute(
                "INSERT INTO tokens VALUES(?,?,?,?)", (conv, model, tokens_in, tokens_out)
            )

    async def search(self, query: str, agent_id: str, conv: str) -> list[Hit]:
        rows = self.db.execute(
            "SELECT id, text FROM memories WHERE shared = 1 OR agent_id = ?", (agent_id,)
        ).fetchall()
        fixes = [(mid, fix) for mid, text in rows if (fix := Fix.from_text(text))]
        docs = [Counter(words(f"{f.title} {f.symptoms}")) for _, f in fixes]
        df = Counter(w for d in docs for w in d)
        avg = sum(sum(d.values()) for d in docs) / len(docs) if docs else 1
        hits = []
        for (mid, fix), doc in zip(fixes, docs, strict=True):
            size, score = sum(doc.values()), 0.0
            for w in set(words(query)):
                if tf := doc[w]:
                    # smoothed against an imaginary corpus of 20, so a young memory still ranks
                    idf = math.log(1 + (len(docs) + 20 - df[w] + 0.5) / (df[w] + 0.5))
                    score += idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * size / avg))
            if score >= self.min_score:
                hits.append(Hit(fix, round(score, 2), mid))
        hits.sort(key=lambda h: -h.score)
        return current_only(hits)[: self.limit]

    async def save_draft(self, fix: Fix, agent_id: str, conv: str) -> str:
        memory_id = f"mem-{uuid.uuid4().hex[:8]}"
        with self.db:
            self.db.execute(
                "INSERT INTO memories(id, agent_id, conv, text) VALUES(?,?,?,?)",
                (memory_id, agent_id, conv, fix.to_text()),
            )
        return memory_id

    async def approve(self, memory_id: str, agent_id: str, conv: str) -> None:
        with self.db:
            done = self.db.execute("UPDATE memories SET shared = 1 WHERE id = ?", (memory_id,))
        if not done.rowcount:
            raise MemoryFailure(f"no such memory: {memory_id}")

    async def shared(self) -> list[Fix]:
        rows = self.db.execute("SELECT text FROM memories WHERE shared = 1 ORDER BY rowid")
        return [fix for (text,) in rows if (fix := Fix.from_text(text))]

    async def docs(self, query: str, agent_id: str, conv: str) -> str:
        return search_docs(query)

    async def save_report(self, filename: str, text: str) -> None:
        pass  # the file on disk is enough

    async def close(self) -> None:
        self.db.close()


class NoMemory(LocalMemory):
    """Control group for the benchmark: every ticket is the first one."""

    name = "off"

    async def search(self, query, agent_id, conv) -> list[Hit]:
        return []
