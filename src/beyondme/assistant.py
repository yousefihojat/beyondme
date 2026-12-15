"""Building a chat session the same way for the CLI and the web app."""

from __future__ import annotations

from beyondme.chat import ChatSession
from beyondme.config import Settings
from beyondme.documents import DocumentStore
from beyondme.history import HistoryStore
from beyondme.llm import ChatModel
from beyondme.memory import MemoryStore
from beyondme.rag import Retriever
from beyondme.tools import add_personal_tools, basic_tools


def make_session(settings: Settings, client: ChatModel, history: HistoryStore, documents: DocumentStore | None,
                 memory: MemoryStore | None, *, conversation_id: int | None = None, use_documents: bool = True,
                 super_mode: bool = False, use_tools: bool = True, think: bool = False,
                 model: str | None = None) -> ChatSession:
    retriever = Retriever(documents, client, settings, memory) if documents is not None else None
    session = ChatSession(client, history, settings, conversation_id=conversation_id, retriever=retriever,
                          memory=memory, super_mode=super_mode)
    session.use_documents = retriever is not None and use_documents
    session.think = think
    session.model_override = model
    if use_tools:
        session.tools = add_personal_tools(basic_tools(), documents, memory,
                                           lambda text: client.embed([text], model=settings.embed_model)[0],
                                           lambda: session.conversation_id)
    return session


def tool_summary(name: str, result: object) -> str:
    """One short line describing a tool call, for the chat display."""
    if isinstance(result, dict):
        if "error" in result:
            return f"{name}: error - {result['error']}"
        if name == "calculate":
            return f"calculated {result.get('expression')} = {result.get('result')}"
        if name == "days_between":
            return f"counted {result.get('days')} days"
        if name == "convert_date":
            return f"converted date: {result.get('date')} = {result.get('jalali')} (Jalali)"
        if name == "remember":
            return f"remembered: {result.get('saved')}"
        if name == "forget":
            return f"forgot memory {result.get('memory_id')}"
        if name == "spending":
            duplicates = len(result.get("possible_duplicates") or [])
            sums = result.get("totals_without_duplicates") if duplicates else result.get("totals")
            totals = ", ".join(f"{v} {k}" for k, v in (sums or {}).items())
            line = f"spending: {result.get('count', 0) - duplicates} receipts, {totals or 'nothing'}"
            return line + (f" ({duplicates} possible duplicate left out)" if duplicates == 1 else
                           f" ({duplicates} possible duplicates left out)" if duplicates else "")
        if name == "deadlines":
            return f"deadlines: {len(result.get('items', []))} found"
        if name == "decision_matrix":
            return f"decision matrix: best is {result.get('best')}"
    return f"used {name}"
