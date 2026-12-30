""" common utils used by multiple class modules """
from __future__ import annotations
import os
import re
import ast
import sys
import json
import datetime
import secrets
import tempfile
import shutil
import fcntl
from uuid import uuid4
from contextlib import contextmanager
from dataclasses import dataclass, field, asdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Mapping, Optional
from typing import NamedTuple
import pytz
import yaml
from langchain_core.documents import Document
from pypdf import PdfReader

def load_pdf(path: str) -> list:
    """Read a PDF with pypdf. Replaces langchain_community.PyPDFLoader."""
    reader = PdfReader(path)
    docs = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ''
        docs.append(
            Document(page_content=text, metadata={'source': str(path), 'page': i})
        )
    return docs


# End-of-turn markers the story prompts tell the model to close its reply
# with. They are also registered as server-side stop strings, so a server
# that honors ``stop`` never streams them; the client-side cut below is
# the safety net for servers that stream the marker anyway or stop
# mid-marker. Without it, one skipped EOS lets the model start a second
# take of the scene inside the same message (the "double post").
END_MARKERS = ('<END_BEAT>', '<END_TURN>')
_PARTIAL_MARKER_MIN = 4  # shortest prefix worth cutting ('<END')


def strip_end_markers(text: str) -> str:
    """Cut an LLM reply at its first end-of-turn marker, if any."""
    if not text:
        return text
    cut = len(text)
    for marker in END_MARKERS:
        idx = text.find(marker)
        if idx != -1:
            cut = min(cut, idx)
    cleaned = text[:cut]
    # A server may stop mid-marker; drop a trailing partial marker too.
    for marker in END_MARKERS:
        for size in range(len(marker) - 1, _PARTIAL_MARKER_MIN - 1, -1):
            if cleaned.endswith(marker[:size]):
                cleaned = cleaned[:-size]
                break
        else:
            continue
        break
    return cleaned.rstrip()


def chunk_finish_reason(chunk) -> str:
    """``finish_reason`` carried by a LangChain stream chunk ('' if none).

    The final chunk of an OpenAI-compatible stream reports 'stop' or
    'length' ('length' = max_completion_tokens exhausted, reasoning tokens
    included). Streams cut short — user stop or an <END_TURN> marker —
    never deliver it, so a 'length' here is always a genuine budget hit.
    """
    meta = getattr(chunk, 'response_metadata', None)
    if isinstance(meta, dict):
        return str(meta.get('finish_reason') or '')
    return ''


class EndMarkerFeed:
    """
    ### EndMarkerFeed

    Streaming companion to :func:`strip_end_markers`. Text is released
    only once it can no longer become ``<END_BEAT>`` / ``<END_TURN>``, so
    the marker is never painted, streamed to Spur, or assembled into the
    reply. When a full marker arrives ``hit`` flips True — the caller
    should stop reading the stream (``prompt_progress.stop_inference``)
    and let post-processing take over.

    *Usage:*
        .. code-block:: python
            feed = EndMarkerFeed()
            for chunk in llm_stream:
                emit = feed.feed(chunk.content)
                if feed.hit:
                    stop_inference()
                    break
            emit += feed.flush()
    """

    def __init__(self) -> None:
        self.buf = ''
        self.hit = False

    def feed(self, text: str) -> str:
        """Consume one chunk; return the text safe to emit now."""
        if self.hit or not text:
            return ''
        self.buf += text
        cut = -1
        for marker in END_MARKERS:
            idx = self.buf.find(marker)
            if idx != -1 and (cut == -1 or idx < cut):
                cut = idx
        if cut != -1:
            self.hit = True
            released, self.buf = self.buf[:cut], ''
            return released
        # Hold back the longest tail that could still complete a marker.
        hold = 0
        for marker in END_MARKERS:
            for size in range(min(len(marker) - 1, len(self.buf)), 0, -1):
                if self.buf.endswith(marker[:size]):
                    hold = max(hold, size)
                    break
        split = len(self.buf) - hold
        released, self.buf = self.buf[:split], self.buf[split:]
        return released

    def flush(self) -> str:
        """Drop the holdback at end of stream.

        ``feed`` only ever leaves a marker prefix in the buffer, so what
        is held is cut like a partial marker: prose loses at most the few
        characters that looked like the start of ``<END_TURN>``, and a
        server-cut marker never surfaces.
        """
        self.buf = ''
        return ''

class RAGTag(NamedTuple):
    """
    ### RAGTag

    One pre-processor metadata field. ``content`` is a string or a list
    of strings (entities, topics). Stored on Chroma children as scalars
    (lists joined with ``, ``).

    *Class init args:*
        .. code-block:: python
            tag: str              # field name (entity, document_topics, …)
            content: str | list   # value(s)

    *Usage:*
        - construct / unpack:
            .. code-block:: python
                tag = RAGTag('entity', ['alice', 'bob'])
                tags = CommonUtils.parse_tags({'entity': 'alice, bob'})
    """
    tag: str
    content: str|list


HISTORY_JSON = 'chat_history.json'
HISTORY_VERSION = 1
HISTORY_META_KEYS = frozenset({
    'current', 'assistant_mode', 'branch_modes', 'version',
})

_USER_TURN_RE = re.compile(r'USER:\s*(.*?)\s*(?:\n\nAI:|\Z)', re.S)

# A pre-processor list field meaning "nothing here". Small taggers write
# these where an empty array was asked for — including a nested ``[]``,
# which used to reach the tag dedupe key and raise "unhashable type: 'list'".
TAG_LIST_JUNK = frozenset({
    '', 'none', 'null', 'nil', 'n/a', 'na', 'unknown', 'unspecified',
    '[]', '[ ]', '{}', 'no one', 'nobody', 'nothing',
})


def drop_last_assistant(messages: list) -> bool:
    """Remove the last AI reply only. Keep the user text. True if changed."""
    if not messages:
        return False
    last = messages[-1]
    if isinstance(last, dict):
        if last.get('role') == 'assistant':
            messages.pop()
            return True
        return False
    if isinstance(last, str):
        match = _USER_TURN_RE.search(last)
        if match and '\n\nAI:' in last:
            messages[-1] = f"USER: {match.group(1).strip()}\n\n"
            return True
        if match:
            return False
        messages.pop()
        return True
    return False


def last_user_text(messages: list) -> str:
    """Content of the most recent user turn."""
    if not messages:
        return ''
    for item in reversed(messages):
        if isinstance(item, dict) and item.get('role') == 'user':
            return str(item.get('content') or '')
        if isinstance(item, str):
            match = _USER_TURN_RE.search(item)
            if match:
                return match.group(1).strip()
    return ''


def edit_user_turn(messages: list, n: int, text: str) -> list | None:
    """Keep through the nth user message (1-based), replace text, drop later turns."""
    if not isinstance(messages, list) or n < 1:
        return None
    seen = 0
    for i, item in enumerate(messages):
        if isinstance(item, dict) and item.get('role') == 'user':
            seen += 1
            if seen == n:
                item['content'] = text
                return messages[: i + 1]
    return None


def append_turn(
    messages: list,
    user_content: str,
    assistant_content: str,
    extra: dict | None = None,
    regenerate: bool = False,
) -> None:
    """Append a user/assistant pair, or only a new assistant when regenerating."""
    assistant_msg: dict = {'role': 'assistant', 'content': assistant_content}
    if extra:
        assistant_msg.update({k: v for k, v in extra.items() if k not in ('role',)})
    if regenerate:
        drop_last_assistant(messages)
        messages.append(assistant_msg)
        return
    messages.append({'role': 'user', 'content': user_content})
    messages.append(assistant_msg)


_GOLD_SUFFIX = 'gold_documents'


def format_rag_entry_ref(collection: str, parent_id: str) -> str:
    """Encode a stored parent as ``collection:id`` for history ``ragEntryIds``.

    Spur and the TUI stamp these on each turn so rewind / regenerate / edit
    can delete *this turn's* pre-processor snippets without touching the gold
    cabinet (Documents). Collection names have no colon; parent ids are uuids.
    """
    return f'{str(collection).strip()}:{str(parent_id).strip()}'


def parse_rag_entry_ref(ref: str) -> tuple[str, str] | None:
    """Split ``collection:id``. Gold cabinet refs are ignored (never auto-deleted)."""
    text = str(ref or '').strip()
    if ':' not in text:
        return None
    collection, parent_id = text.split(':', 1)
    collection = collection.strip()
    parent_id = parent_id.strip()
    if not collection or not parent_id:
        return None
    if collection == _GOLD_SUFFIX or collection.endswith(f'_{_GOLD_SUFFIX}'):
        return None
    return collection, parent_id


def collect_rag_entry_refs(messages: list) -> list[tuple[str, str]]:
    """Pull ``(collection, parent_id)`` pairs off dropped history messages.

    Each message may carry ``ragEntryIds`` written at store time: the user
    query lives on the user bubble (``{branch}_user_documents:uuid``) and the
    tagged assistant reply lives on the AI bubble. Call this *before* the
    messages are discarded, then ``purge_rag_entries``. Duplicate refs across
    a user/assistant pair are collapsed so ``delete_entries`` runs once.
    """
    refs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for item in messages or []:
        if not isinstance(item, dict):
            continue
        for raw in item.get('ragEntryIds') or []:
            parsed = parse_rag_entry_ref(raw)
            if parsed and parsed not in seen:
                seen.add(parsed)
                refs.append(parsed)
    return refs


def purge_rag_entries(rag, messages: list) -> int:
    """Delete Chroma parents listed on ``messages``.

    ``rag`` is duck-typed (needs ``purge_entry_refs``). Empty / None / missing
    method is a no-op so tests and ``--no-rags`` sessions stay quiet. Returns
    the number of child chunks ``delete_entries`` removed.

    Gold cabinet files are never in the collected refs, so Documents stays
    put even if a turn mentioned an attached file.
    """
    refs = collect_rag_entry_refs(messages)
    if not refs or rag is None:
        return 0
    purge = getattr(rag, 'purge_entry_refs', None)
    if not callable(purge):
        return 0
    return int(purge(refs) or 0)


def remember_rag_entry_ids(
    target: dict,
    collection: str,
    parent_ids: list[str] | None,
    slot: str = 'ragEntryIds',
) -> list[str]:
    """Append ``collection:id`` refs onto ``target[slot]``. Returns the slot list.

    Used both on history messages (``ragEntryIds``) and on the in-flight
    ``documents`` dict (``user_rag_entry_ids``) so ``save_history`` can stamp
    the user bubble after ``store_data`` returns.
    """
    current = [str(x) for x in (target.get(slot) or []) if str(x).strip()]
    seen = set(current)
    for parent_id in parent_ids or []:
        parent_id = str(parent_id).strip()
        if not collection or not parent_id:
            continue
        ref = format_rag_entry_ref(collection, parent_id)
        if ref not in seen:
            seen.add(ref)
            current.append(ref)
    if current:
        target[slot] = current
    return current


def stamp_user_rag_entry_ids(messages: list, refs: list[str] | None) -> None:
    """Write ``ragEntryIds`` onto the latest user message (this turn's query)."""
    if not refs:
        return
    for item in reversed(messages or []):
        if isinstance(item, dict) and item.get('role') == 'user':
            item['ragEntryIds'] = list(refs)
            return


def rebranch_rag_entry_refs(messages: list, src: str, target: str) -> None:
    """Point forked history messages' ``ragEntryIds`` at the fork's collections.

    A fork deep-copies the source branch's messages, so their
    ``ragEntryIds`` still name ``{src}_user_documents`` / ``{src}_ai_documents``
    while ``clone_collection`` has placed the data under ``{target}_*``.
    Purges triggered on the fork (edit re-run, rewind, delete-last,
    regenerate) resolve the collection from the ref — left unrewritten they
    delete the SOURCE branch's stored turns and leave the fork's clones (the
    retrievable ones) behind, so the next turn retrieves stale snippets.

    Retrieval is always branch-scoped, so refs only drive purges; rewriting
    them at fork time keeps every purge on-branch. The clone preserves
    ``doc_id`` in child metadata and the docstore filenames, so the rewritten
    refs resolve inside the fork. Refs that do not carry the ``{src}_``
    prefix are left alone. No-op when ``src``/``target`` are empty or equal.
    """
    if not src or not target or src == target:
        return
    src_prefix = f'{src}_'
    for item in messages or []:
        if not isinstance(item, dict):
            continue
        refs = item.get('ragEntryIds')
        if not refs:
            continue
        rewritten = []
        changed = False
        for raw in refs:
            ref = str(raw or '').strip()
            if ref.startswith(src_prefix):
                rewritten.append(f'{target}_{ref[len(src_prefix):]}')
                changed = True
            else:
                rewritten.append(ref)
        if changed:
            item['ragEntryIds'] = rewritten


def reserve_ai_rag_entry(documents: dict, collection: str) -> list[str]:
    """Mint the assistant parent id now; ``store_data`` consumes it later.

    ``save_response`` tags the reply on a daemon thread so the prompt can
    return. History has to know the parent id *before* that thread finishes,
    otherwise a quick regenerate cannot call ``delete_entries`` and the old
    snippet leaks into the next retrieve.

    Stashes ``ai_rag_collection`` / ``ai_rag_parent_ids`` on ``documents``.
    """
    parent_id = str(uuid4())
    documents['ai_rag_collection'] = collection
    documents['ai_rag_parent_ids'] = [parent_id]
    return [format_rag_entry_ref(collection, parent_id)]


def item_text(item) -> str:
    """Content of a history message or a RAG page. Empty for None."""
    if isinstance(item, dict):
        return str(item.get('content', '') or '')
    return str(item) if item is not None else ''


def overlap_ratio(needle: str, haystack: str) -> float:
    """How much of ``needle`` appears as one contiguous run in ``haystack``.

    1.0 means ``needle`` is already in the conversation. Asymmetric on
    purpose: a short user turn that happens to appear inside a gold file
    must not drop that file from DOCUMENTS. ``autojunk`` is off — spaces
    and common letters would otherwise be treated as junk on anything
    longer than ~200 characters, which is every real reply.
    """
    if not needle:
        return 0.0
    if needle in haystack:
        return 1.0
    matcher = SequenceMatcher(None, needle, haystack, autojunk=False)
    match = matcher.find_longest_match(0, len(needle), 0, len(haystack))
    return match.size / len(needle)


def dedupe_rag_chunks(
    chunks: list,
    history_items: list,
    sanitize,
    threshold: float = 0.65,
) -> list[str]:
    """Drop RAG pages that chat history already covers.

    ``store_data`` writes parents through ``sanitize_response(..., strip=True)``
    (lowercase, collapsed whitespace, ``` fences stripped). History still
    has the original markdown. Comparing those raw strings with
    SequenceMatcher was case-sensitive and fence-sensitive, so the previous
    turn's USER_RAG / AI_RAG were pasted next to CHAT_HISTORY almost
    verbatim.

    ``sanitize`` must be that same function. Gold files only drop when the
    *file* is largely already in history — never because history is a
    subset of the file.
    """
    hay = '\n'.join(
        sanitize(item_text(item)) for item in (history_items or [])
    )
    cleaned: list[str] = []
    seen_norm: list[str] = []
    for chunk in chunks or []:
        text = item_text(chunk)
        needle = sanitize(text)
        if not needle.strip():
            continue
        if hay and overlap_ratio(needle, hay) > threshold:
            continue
        if any(overlap_ratio(needle, prior) > threshold for prior in seen_norm):
            continue
        cleaned.append(text)
        seen_norm.append(needle)
    return cleaned


def active_branch(assistant_mode: bool, history: dict | None) -> str:
    """Which history list to read/write.

    Honor ``history['current']`` when it names a real branch (including forks
    like ``testing``). ``assistant_mode`` only swaps the *protected* pair so a
    terminal ``./chat.py`` does not resume Spur's last session of the other
    flavor: ``--assistant-mode`` will not stay on ``story``, and a bare CLI
    will not stay on ``assistant``.
    """
    hist = history if isinstance(history, dict) else {}
    fallback = 'assistant' if assistant_mode else 'story'
    current = hist.get('current') or fallback
    if current in HISTORY_META_KEYS:
        return fallback
    if hist and not isinstance(hist.get(current), list):
        return fallback
    if assistant_mode and current == 'story':
        return 'assistant'
    if not assistant_mode and current == 'assistant':
        return 'story'
    return current


def _json_default(obj: Any):
    """Best-effort conversion for JSON serialization of non-standard types."""
    as_dict = getattr(obj, '_asdict', None)
    if callable(as_dict):
        return as_dict()
    if isinstance(obj, (set, tuple)):
        return list(obj)
    if isinstance(obj, bytes):
        return obj.decode('utf-8', errors='replace')
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def _read_json_dict(path: str) -> dict | None:
    """Load a JSON object from `path`, or None if missing/corrupt/not a dict."""
    try:
        with open(path, 'r', encoding='utf-8') as handle:
            data = json.load(handle)
    except FileNotFoundError:
        return None
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
        print(f'Warning: could not read {path}: {exc}')
        return None
    if isinstance(data, dict):
        return data
    print(f'Warning: {path} is a {type(data).__name__}, expected dict')
    return None


def _atomic_write_json(path: str, data: dict) -> None:
    """Write JSON via unique tmp + fsync + replace. Keeps path.bak as a copy.

    Concurrent saves (Spur persist + session GET) must not share chat_history.json.tmp
    or replace() the live file away before the tmp exists.
    """
    directory = os.path.dirname(path) or '.'
    os.makedirs(directory, exist_ok=True)
    bak = path + '.bak'
    with _history_lock(path):
        fd, tmp = tempfile.mkstemp(prefix='.chat_history.', suffix='.tmp', dir=directory)
        try:
            with os.fdopen(fd, 'w', encoding='utf-8') as handle:
                json.dump(
                    data, handle, ensure_ascii=False, indent=2, default=_json_default,
                )
                handle.write('\n')
                handle.flush()
                os.fsync(handle.fileno())
            if os.path.isfile(path):
                try:
                    shutil.copy2(path, bak)
                except OSError:
                    pass
            os.replace(tmp, path)
            tmp = ''
        finally:
            if tmp:
                try:
                    os.remove(tmp)
                except OSError:
                    pass


@contextmanager
def _history_lock(path: str):
    """Exclusive lock so two threads cannot interleave save/load-migrate."""
    lock_path = path + '.lock'
    handle = open(lock_path, 'a+', encoding='utf-8')
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        handle.close()


def load_history_from_dir(vector_dir: str) -> dict | None:
    """Load history from JSON, with fallback to .bak."""
    json_path = os.path.join(vector_dir, HISTORY_JSON)
    loaded = _read_json_dict(json_path)
    if loaded is not None:
        return _ensure_version(loaded)

    # Try backup
    loaded = _read_json_dict(json_path + '.bak')
    if loaded is not None:
        print(f'Warning: restored chat history from {json_path}.bak')
        try:
            _atomic_write_json(json_path, loaded)
        except OSError:
            pass
        return _ensure_version(loaded)

    return None


def _ensure_version(data: dict) -> dict:
    """Set the default history version in-place. The caller persists."""
    data.setdefault('version', HISTORY_VERSION)
    return data


@dataclass
class StandardAttributes:
    """
    ### StandardAttributes

    Immutable collection name map shared by RAG, import, and history
    prefixes (``user_documents`` / ``ai_documents`` / ``gold_documents``).

    *Class init args:*
        .. code-block:: python
            collections: dict  # {'user': 'user_documents', ...}

    *Usage:*
        - always via the classmethod:
            .. code-block:: python
                names = StandardAttributes.attributes().collections
    """
    collections: dict   # RAG Collection name to collection id

    @classmethod
    def attributes(cls)->'StandardAttributes':
        """ return project attributes shared throughout project """
        return cls(collections={'user' : 'user_documents',
                                'ai'   : 'ai_documents',
                                'gold' : 'gold_documents'}
                   )

# pylint: disable=too-many-instance-attributes  # thats what dataclasses are for
# Reasoning-effort levels (GLM-5.3 family: low / high / max). The empty
# string means "leave the parameter out" — servers that do not know the
# knob (OpenAI gpt-*, LM Studio, Ollama) must never see it.
REASONING_LEVELS = ('low', 'high', 'max')


def reasoning_effort(value) -> str:
    """Normalize a reasoning-effort knob; '' when unset or unrecognized."""
    text = '' if value is None else str(value).strip().lower()
    return text if text in REASONING_LEVELS else ''


@dataclass(slots=True, kw_only=True)
class ChatOptions:
    """
    ### ChatOptions

    Session flags: LLM/embedding hosts, model names, RAG knobs, UI.
    Built from ``.chat.yaml`` and/or argparse; specialized hosts inherit
    ``host`` when left blank.

    *Class init args:*
        .. code-block:: python
            (kw-only dataclass — see field groups below)
            # servers: host, pre_host, emb_host, agent_host, …
            # models:  model, preconditioner, embeddings, *_llm
            # rag:     matches, no_rags, history_sessions, vector_dir
            # ui:      assistant_mode, debug, color, light_mode

    *Usage:*
        - from yaml / argv:
            .. code-block:: python
                opts = ChatOptions.from_yaml(current_dir)
                opts = ChatOptions.from_args(current_dir, args, base)
    """
    # ---------- Servers
    # host: str = 'http://localhost:11434/v1'
    host: str | None = None
    pre_host: str | None = None
    emb_host: str | None = None
    polisher_host: str | None = None
    entity_host: str | None = None
    agent_host: str | None = None
    vision_host: str | None = None
    audio_host: str | None = None
    casual_host: str | None = None
    coder_host: str | None = None
    structured_host: str | None = None
    general_host: str | None = None
    nsfw_host: str | None = None
    rerank_host: str | None = None

    # ---------- Models
    model: str | None = None
    preconditioner: str | None = None
    embeddings: str | None = None
    polisher_llm: Optional[str] = 'None'
    entity_llm: Optional[str] = 'None'
    agent_llm: Optional[str] = 'None'
    vision_llm: Optional[str] = 'None'
    audio_llm: Optional[str] = 'None'
    casual_llm: str | None = None
    coder_llm: str | None = None
    structured_llm: str | None = None
    general_llm: str | None = None
    nsfw_llm: str | None = None
    rerank_llm: Optional[str] = 'None'

    # ---------- model settings
    model_temp: float = 1.0
    model_topp: float = 0.95
    model_reasoning_effort: str = ''    # low | high | max; '' = server default
    pre_temp: float = 0.7
    pre_topp: float = 0.95
    pre_reasoning_effort: str = ''
    nsfw_temp: float = 1.0
    nsfw_topp: float = 0.95
    nsfw_reasoning_effort: str = ''
    polisher_temp: float = 1.0
    polisher_topp: float = 0.95
    polisher_reasoning_effort: str = ''
    entity_temp: float = 0.7
    entity_topp: float = 0.95
    entity_reasoning_effort: str = ''
    agent_temp: float = 0.6
    agent_topp: float = 0.95
    agent_reasoning_effort: str = ''
    vision_temp: float = 0.9
    vision_topp: float = 0.95
    vision_reasoning_effort: str = ''
    audio_temp: float = 0.9
    audio_topp: float = 0.95
    audio_reasoning_effort: str = ''
    casual_temp: float = 0.9
    casual_topp: float = 0.95
    casual_reasoning_effort: str = ''
    general_temp: float = 0.9
    general_topp: float = 0.95
    general_reasoning_effort: str = ''
    coder_temp: float = 0.7
    coder_topp: float = 0.95
    coder_reasoning_effort: str = ''
    structured_temp: float = 0.7
    structured_topp: float = 0.95
    structured_reasoning_effort: str = ''
    completion_tokens: int = 4000
    # Upper limit on completion tokens for story/nsfw replies. Guards the
    # skipped-EOS "double post" runaway; 0 disables the clamp. See
    # Orchestration.completion_budget (src/model_orchestrator.py).
    story_completion_cap: int = 2000
    repeat_penalty: float = 1.10
    frequency_penalty: float = 0.4
    presence_penalty: float = 0.2
    context_window: int = 32768
    disable_thinking: bool = False

    seed: Optional[str] = str(secrets.randbits(32))

    time_zone: str = 'GMT'
    api_key: str = 'none'
    tavily_key: str = 'none'
    sd_server: str = ''
    sd_model: str = ''
    # Video sampling interval override (Settings slider). 0 = use the
    # ``video:`` section default in .chat.yaml.
    video_every_n_seconds: float = 0.0
    # Settings-page audio chunk slider override (seconds per LLM audio call);
    # 0 keeps the .chat.yaml ``audio.chunk_seconds`` value.
    audio_chunk_seconds: float = 0.0
    assistant_mode: bool = False
    no_rags: bool = False
    debug: bool = False
    verbose: bool = False
    light_mode: bool = False
    plot_manager: bool = True   # hidden fable brain behind story mode

    name: str = 'assistant'
    user_name: str = 'John'
    continue_from: int = -1
    sex: str = 'male'
    character_sheet: str = ''

    # ---------- Context / RAG / pre‑ & post‑processing / agentic use ----------
    vector_dir: str = field(default_factory=lambda: str(Path.cwd() / 'vector_data'))
    matches: int = 2
    chat_history: int = 10000
    history_sessions: int = 10
    unmolested_sessions: int = 4
    polisher_cnt: int = 1
    distrust_confidence: float = 0.6
    lookback: int | None = None
    rerank_timeout: float = 8.0

    # ---------- UI ----------
    syntax_theme: str = 'coffee'
    color: int = field(init=False)

    # ---------- bulk import ----------
    import_dir: str | bool = False
    import_pdf: str | bool = False
    import_txt: str | bool = False
    import_web: str | bool = False

    # --- post‑processing of derived fields ---
    def __post_init__(self) -> None:
        # derive colour from light/dark mode
        object.__setattr__(self, 'color', 245 if self.light_mode else 236)

        # LM Studio / Ollama want *some* string. Empty is a langchain error.
        key = (self.api_key or '').strip()
        if not key or key.lower() in {'none', 'null', 'not_set'}:
            object.__setattr__(self, 'api_key', 'none')

        # Vision/agent/polisher/entity are opt-in. ChatOpenAI rejects model=None;
        # the rest of the code treats the string 'None' as "not configured".
        for field_name in (
            'polisher_llm', 'entity_llm', 'agent_llm', 'vision_llm',
            'audio_llm', 'rerank_llm',
        ):
            value = getattr(self, field_name)
            if value is None or str(value).strip() == '':
                object.__setattr__(self, field_name, 'None')

        # If the specialized host wasn't explicitly supplied,
        # inherit the main model server.
        host_fields = (
            'pre_host',
            'emb_host',
            'polisher_host',
            'entity_host',
            'agent_host',
            'vision_host',
            'audio_host',
            'casual_host',
            'coder_host',
            'structured_host',
            'general_host',
            'nsfw_host',
            'rerank_host',
        )

        for field_name in host_fields:
            if not getattr(self, field_name):
                object.__setattr__(self, field_name, self.host)
        # Set Orchestration models to default model if not set.
        # Keep an explicit specialized server even when the model inherits —
        # overwriting the host used to send the generator model to the
        # generator's server, which broke multi-server setups.
        mode_fields = (
            'casual_llm',
            'coder_llm',
            'structured_llm',
            'general_llm',
            'nsfw_llm',
        )
        for llm_field in mode_fields:
            value = getattr(self, llm_field)

            if not value or str(value).strip().lower() in {'', 'none', 'not_set'}:
                object.__setattr__(self, llm_field, self.model)

    _ALIASES = {
        # YAML/config wording        # ChatOptions field
        'model_server':              'host',
        'llm_server':                'host',
        'polisher_server':           'polisher_host',
        'agent_server':              'agent_host',
        'vision_server':             'vision_host',
        'audio_server':              'audio_host',
        'pre_llm':                   'preconditioner',
        'embedding_llm':             'embeddings',
        'pre_server':                'pre_host',
        'embedding_server':          'emb_host',
        'entity_server':             'entity_host',
        'rerank_server':             'rerank_host',
        'rerank_llm':                'rerank_llm',
        'nsfw_server':               'nsfw_host',
        'history_dir':               'vector_dir',
        'rag_matches':               'matches',
        'history_max':               'chat_history',
        'chat_max':                  'chat_history',
        'casual_server':             'casual_host',
        'coder_server':              'coder_host',
        'structured_server':         'structured_host',
        'general_server':            'general_host',
        'tavily_key':                'tavily_key',
        'sd_server':                 'sd_server',
        'sd_host':                   'sd_server',
        'stable_diffusion':          'sd_server',
        'sd_model':                  'sd_model',
        'rerank_timeout':            'rerank_timeout',
    }

    _INT_FIELDS = {
        'matches', 'completion_tokens', 'story_completion_cap',
        'chat_history', 'history_sessions',
    }
    _FLOAT_FIELDS = {
        'rerank_timeout', 'video_every_n_seconds', 'audio_chunk_seconds',
        'model_temp', 'model_topp', 'pre_temp', 'pre_topp',
        'nsfw_temp', 'nsfw_topp', 'polisher_temp', 'polisher_topp',
        'entity_temp', 'entity_topp', 'agent_temp', 'agent_topp',
        'vision_temp', 'vision_topp', 'casual_temp', 'casual_topp',
        'general_temp', 'general_topp', 'coder_temp', 'coder_topp',
        'structured_temp', 'structured_topp',
    }
    _IGNORED_FIELDS = {'color', 'use_rags', 'spur', 'spur_rebuild', 'serve'}
    @classmethod
    def _build(cls,
               current_dir: str | Path,
               raw: Mapping[str, Any],
               base: 'ChatOptions | None' = None,) -> 'ChatOptions':
        """
        Convert *any* dict-like object (from YAML or argparse)
        into valid kwargs for the dataclass.
        """
        if base is None:
            base = cls()

        data = asdict(base)
        data.pop('color')
        for key, value in raw.items():
            if key in cls._IGNORED_FIELDS:
                continue
            field_name = cls._ALIASES.get(key, key)
            if field_name not in data:
                continue
            if field_name in cls._INT_FIELDS or field_name in cls._FLOAT_FIELDS:
                # Blank numbers (yaml `key:` with no value) keep the default.
                if value is None or (isinstance(value, str) and not value.strip()):
                    continue
                value = int(value) if field_name in cls._INT_FIELDS else float(value)
            elif field_name.endswith('_reasoning_effort'):
                value = reasoning_effort(value)
            data[field_name] = value

        # vector directory default needs `current_dir`
        data.setdefault('vector_dir', os.path.join(current_dir, 'vector_data'))
        # Old yaml used `use_rags: true` to *enable* RAG (the flag was inverted).
        # `no_rags` now means disable. Honor the old key only when the new one
        # is absent.
        if 'no_rags' not in raw and 'use_rags' in raw:
            data['no_rags'] = not bool(raw.get('use_rags'))
        return cls(**data)

    @classmethod
    def from_yaml(cls, current_dir: str | Path) -> 'ChatOptions':
        """Load `.chat.yaml` (if present) and merge with defaults."""
        cfg_file = Path(current_dir) / '.chat.yaml'
        raw: dict[str, Any] = {}
        if cfg_file.exists():
            raw = yaml.safe_load(cfg_file.read_text('utf-8')) or {}
            raw = raw.get('chat', {})
        return cls._build(current_dir, raw)

    @classmethod
    def from_args(cls, current_dir: str | Path, args_namespace, base) -> 'ChatOptions':
        """Build from an `argparse.Namespace`."""
        return cls._build(current_dir, vars(args_namespace), base)
# pylint: enable=too-many-instance-attributes

@dataclass
class RegExp:
    """
    ### RegExp

    Compiled patterns used by tagging, ``{{include}}``, OOC detection,
    think-block stripping, and safe filenames. Instantiated once on
    ``CommonUtils``.

    *Class init args:*
        .. code-block:: python
            (none — defaults are the compiled patterns)

    *Usage:*
        - via CommonUtils:
            .. code-block:: python
                paths = common.regex.curly_match.findall(user_input)
                if common.regex.ooc_prefix.match(line):
                    ...
    """
    # model_re = re.compile(r'(\w+)\W+')
    model_re = re.compile(r'([a-zA-Z]+\d*[a-zA-Z]*)[-_]?(\w*)?[-_](\d+[a-z]*)', flags=re.IGNORECASE)
    meta_start_re = re.compile(r'{\W*(metadata)\W+:', re.IGNORECASE)
    json_template = re.compile(r'\{+\s*((?:".+?":.+?)+)\s*\}+', re.DOTALL)
    json_style = re.compile(r'```json.*```', re.DOTALL)
    json_malformed = re.compile(r'{+(.*)}', re.DOTALL)
    all_json = re.compile(r'{.*}', re.DOTALL)
    curly_match = re.compile(r'\{\{\s*(.*?)\s*\}\}', re.DOTALL)
    entities = re.compile(r'[;,|\n]+|\s{2,}|(?<!\w)\s(?!\w)', re.DOTALL)
    safe_name = re.compile(r'[^a-z0-9]+')  # lowercase + underscores
    core = re.compile(r'[^a-z0-9._:-]+') # friendly token
    names = re.compile(r"([A-Za-z'-]+)")
    ooc_prefix = re.compile(r'^\s*(?:OOC:|SYSTEM:|OOC>)', re.I)
    think_re = re.compile(r'<think>.*</think>(.*)', re.DOTALL)
    metadata_key = 'metadata'

class CommonUtils():
    """
    ### CommonUtils

    Session glue: history JSON, sanitize/dedup text, RAG tag parse,
    attachment bookkeeping, debug logs, heat-map colors. Module-level
    helpers (``append_turn``, ``purge_rag_entries``, ``dedupe_rag_chunks``)
    live next to this class in the same file.

    *Class init args:*
        .. code-block:: python
            console: Console
            args: ChatOptions  # creates vector_dir if missing

    *Usage:*
        - construct once per Chat:
            .. code-block:: python
                common = CommonUtils(console, opts)
                hist = common.load_chat()
                common.save_chat(hist)

        - before store_data:
            .. code-block:: python
                body = common.sanitize_response(text, strip=True)
                tags = common.get_tags(preprocessor_output)
    """
    def __init__(self, console, args):
        self.console = console
        self.__set_project_attributes()
        self.opts = args
        self.regex = RegExp()
        if not os.path.exists(args.vector_dir):
            try:
                os.makedirs(args.vector_dir)
            except OSError:
                print(f'Unable to create directory: {args.vector_dir}')
                sys.exit(1)

        # Session's Chat History dictionary
        self.chat_history_session = {'story': [],
                                     'assistant': [],
                                     'current': 'assistant' if args.assistant_mode else 'story',
                                     'branch_modes': {},
                                     'assistant_mode': args.assistant_mode,
                                     }
        self.chat_history_session = self.load_chat()

        # Heat Map
        self.heat_map = 0
        self.prompt_map = self.create_heatmap(int(args.context_window))
        self.cleaned_map = self.create_heatmap(1000)

    def __set_project_attributes(self):
        """ create dataclass with project attributes """
        self.attributes = StandardAttributes.attributes()

    def sanitize_response(self, response: str, strip: bool = False)->str:
        """ remove emojis, metadata tagging, etc """
        response = strip_end_markers(response)
        response = self.remove_tags(response)
        response = self.removed_other(response)
        if strip:
            response = self.normalize_for_dedup(response)
        return response

    @staticmethod
    def history_line(msg: dict) -> str:
        """One USER:/AI: line, plus [attached: …] when the turn had files."""
        role = 'USER' if msg.get('role') == 'user' else 'AI'
        content = msg.get('content', '')
        names = []
        for att in msg.get('attachments') or []:
            if isinstance(att, dict) and att.get('name'):
                names.append(str(att['name']))
        if names:
            return f'{role}: {content}\n[attached: {", ".join(names)}]'
        return f'{role}: {content}'

    @staticmethod
    def record_attachment(documents: dict, name: str, text: str = '',
                          kind: str = 'text') -> None:
        """Track a user file so it can be gold-ingested after this turn's retrieve."""
        documents.setdefault('attachment_texts', [])
        documents['attachment_texts'].append({
            'name': name or 'file',
            'text': text or '',
            'kind': kind or 'text',
        })

    @staticmethod
    def collect_filenames(*groups: Any) -> list[str]:
        """Basenames from attachment/file dicts or path strings. Deduped."""
        names: list[str] = []
        seen: set[str] = set()

        def add(raw: object) -> None:
            text = str(raw or '').strip()
            if not text:
                return
            name = os.path.basename(text.rstrip('/')) or text
            key = name.lower()
            if key in seen:
                return
            seen.add(key)
            names.append(name)

        for group in groups:
            if group is None or group is False:
                continue
            if isinstance(group, str):
                add(group)
                continue
            try:
                items = list(group)
            except TypeError:
                add(group)
                continue
            for item in items:
                if isinstance(item, dict):
                    add(item.get('name'))
                else:
                    add(item)
        return names

    @staticmethod
    def attachment_filenames(documents: dict) -> list[str]:
        """This-turn paperclip names. Never file bodies."""
        return CommonUtils.collect_filenames(
            documents.get('attachment_texts'),
            documents.get('attached_filenames'),
        )

    @staticmethod
    def preprocessor_payload(documents: dict) -> dict:
        """Copy of ``documents`` the tagging LLM may see.

        Filenames only. File bodies (``dynamic_files``,
        ``attachment_texts[].text``, image pixels, gold dumps) stay out of
        the pre-processor prompt.
        """
        slim = dict(documents or {})
        history = slim.get('chat_history')
        if isinstance(history, list):
            slim['chat_history'] = '\n'.join(
                CommonUtils.history_line(msg) if isinstance(msg, dict) else str(msg)
                for msg in history
            )
        names = CommonUtils.attachment_filenames(slim)
        slim['attached_filenames'] = ', '.join(names)
        slim['dynamic_files'] = ''
        slim['dynamic_images'] = []
        slim['gold_documents'] = ''
        slim['attachment_texts'] = [
            {'name': name, 'kind': 'text'} for name in names
        ]
        return slim

    _FILE_EXTS = (
        'py', 'md', 'txt', 'json', 'yaml', 'yml', 'csv', 'pdf', 'js', 'ts',
        'tsx', 'jsx', 'html', 'css', 'rs', 'go', 'c', 'cpp', 'h', 'hpp',
        'java', 'sh', 'bash', 'toml', 'ini', 'xml', 'sql', 'ipynb', 'png',
        'jpg', 'jpeg', 'gif', 'webp', 'svg', 'rb', 'php', 'kt', 'swift',
        'r', 'lua', 'vue', 'scss', 'rst', 'tex', 'cfg', 'conf',
    )
    _FILE_NAME_RE = re.compile(
        r'(?<![A-Za-z0-9_.-])'
        r'([A-Za-z][\w.-]*\.(' + '|'.join(_FILE_EXTS) + r'))'
        r'(?![A-Za-z0-9_.-])',
        re.IGNORECASE,
    )

    @classmethod
    def extract_filenames(cls, text: str) -> list[str]:
        """Basenames mentioned in user text (spur-server.py, README.md, …)."""
        if not text:
            return []
        seen = set()
        out = []
        for match in cls._FILE_NAME_RE.finditer(text):
            name = match.group(1).lower()
            if name in seen:
                continue
            seen.add(name)
            out.append(name)
        return out

    @staticmethod
    def normalize_metadata_for_rag(meta: dict)->dict:
        """ serialize values for RAG meta-fields """
        result = {}
        for key, val in meta.items():
            if isinstance(val, list):
                result[key] = ', '.join(str(v) for v in val)
            elif isinstance(val, bool):
                result[key] = str(val).lower()  # optional: keep as string for uniformity
            elif val is None:
                result[key] = 'none'
            else:
                result[key] = str(val)
        return result

    def removed_other(self, response: str)->str:
        """ remove other fluff that the LLM likes to add """
        _response = str(response)
        _response = _response.replace('```', '')
        _response = _response.replace('Metadata:', '')
        _response = _response.replace('Metadata JSON object:', '')
        if not self.opts.assistant_mode:
            _response = _response.replace('json', '')
        return _response

    def remove_tags(self, response: str)->str:
        """ remove metadata from response """
        _response = str(response)
        for match in self.regex.all_json.findall(_response):
            _response = _response.replace(f'{match}', '')
        return _response

    @staticmethod
    def _clean_list_values(values) -> list[str]:
        """Flatten nested sequences from a tagger and drop placeholder junk.

        ``"audience": [[]]`` is what a ~2B model produces when told that an
        empty array is ``[]``. Left alone, that nested list reaches the tag
        dedupe key and raises ``unhashable type: 'list'``.
        """
        out: list[str] = []
        queue = list(values)
        while queue:
            item = queue.pop(0)
            if isinstance(item, (list, tuple, set, frozenset)):
                queue[0:0] = list(item)
                continue
            text = str(item).strip()
            if text.lower() in TAG_LIST_JUNK or text in out:
                continue
            out.append(text)
        return out

    @staticmethod
    def parse_tags(meta_tags: dict|list[list[str,str]])->list[RAGTag]:
        """ Parse supplied dictionary or list of lists into RAGTags """
        _rag_tags = []
        if isinstance(meta_tags, dict):
            items = meta_tags.items()
        else:
            items = meta_tags  # Assume it's list[list[str, str]]
        for key, value in items:
            if isinstance(value, str):
                # Try to split if it's a multi-item string (comma, semicolon, pipe, etc.)
                split_values = re.split(r'[;,|]\s*', value.strip())
                # Use list if it split into multiple values, else keep as string
                value = split_values if len(split_values) > 1 else split_values[0]
            elif isinstance(value, (list, tuple, set, frozenset)):
                value = CommonUtils._clean_list_values(value)
            _rag_tags.append(RAGTag(key, value))
        return _rag_tags

    @staticmethod
    def dedupe_tags(tags: list[RAGTag]) -> list[RAGTag]:
        """Stable-dedupe tags.

        Keyed on ``repr()`` of the content, so no tag shape can produce an
        unhashable key. The previous ``tuple(content)`` key raised
        ``unhashable type: 'list'`` when a tagger returned a nested list.
        """
        seen = set()
        out = []
        for tag in tags:
            key = (tag.tag, repr(tag.content))
            if key not in seen:
                seen.add(key)
                out.append(tag)
        return out

    @staticmethod
    def extract_first_json(text: str) -> dict | str:
        """
        Extract the first JSON object from LLM output.

        Strategy
        --------
        1. Remove markdown fences
        2. Find first '{'
        3. Extract balanced braces
        4. Try strict JSON parse
        5. Fallback to Python literal parser
        """

        if not text:
            return ''

        # --- remove markdown fences (common with LLMs) ---
        text = re.sub(r'```(?:json)?', '', text)

        # --- normalize python booleans ---
        text = re.sub(r'\bTrue\b', 'true', text)
        text = re.sub(r'\bFalse\b', 'false', text)
        text = re.sub(r'\bNone\b', 'null', text)

        # --- locate first json object ---
        start = text.find('{')
        if start == -1:
            return ''

        depth = 0
        end = None
        for i, ch in enumerate(text[start:], start):
            if ch == '{':
                depth += 1
            elif ch == '}':
                depth -= 1
                if depth == 0:
                    end = i + 1
                    break

        if end is None:
            return ''
        candidate = text[start:end]
        # --- json repairs
        # remove stray double quote after numbers
        candidate = re.sub(r'(:\s*\d+(?:\.\d+)?)"', r'\1', candidate)
        # --- strict JSON parse ---
        try:
            obj = json.loads(candidate)
            return obj if isinstance(obj, dict) else candidate
        except json.JSONDecodeError:
            pass
        # --- python literal fallback (handles single quotes etc) ---
        try:
            obj = ast.literal_eval(candidate)
            if isinstance(obj, dict):
                return obj
        # pylint: disable-next=broad-exception-caught
        except Exception:
            pass
        return candidate

    def get_tags(self, response: str)->list[RAGTag]:
        """ Extract tags in JSON and meta_tag format from the LLM's response """
        _tags = []
        # Sometimes LLMs prioritize Markdown over JSON output, even when you ask for only JSON.
        response = response.replace('\\_', '_')
        # We must remove the reasoning frame to capture the real JSON output block the model was
        # trying to generate
        think_frame = self.regex.think_re.findall(response)
        if think_frame:
            response = think_frame[0]
            if self.opts.debug:
                self.console.print(f'PRE-PROCESSOR REASONING REMOVED RESPONSE:\n{response}\n\n',
                                style=f'color({self.opts.color})', highlight=False)
        matches = self.extract_first_json(response)
        if isinstance(matches, str):
            self.console.print('\nPardon the intrusion, but pre-processor returned non-valid JSON '
                               'results. Please see:\n\n\tvector_data/pre_processor_*_debug.log\n\t'
                               'vector_data/json_load_debug.log\n\nfor more information (This turn '
                               'was not saved to the RAG).',
                                style=f'color({self.opts.color})', highlight=False)
            self.write_debug('json_load', matches)
            return []
        if matches:
            _tags.extend(self.parse_tags(matches.get('metadata', {})))
        return CommonUtils.dedupe_tags(_tags)

    @staticmethod
    def _string_list(response: str, key: str) -> list[str]:
        """Top-level ``key`` string array from a pre-processor response.

        Returns ``[]`` for anything malformed — a bad list must never break
        a turn, it just means nothing was selected.
        """
        if not response:
            return []
        response = response.replace('\\_', '_')
        think_frame = RegExp.think_re.findall(response)
        if think_frame:
            response = think_frame[0]
        matches = CommonUtils.extract_first_json(response)
        if not isinstance(matches, dict):
            return []
        raw = matches.get(key)
        if isinstance(raw, str):
            raw = [raw]
        if not isinstance(raw, list):
            return []
        out = []
        for item in raw:
            name = str(item).strip().lower()
            if name and name not in out:
                out.append(name)
        return out

    @staticmethod
    def get_prompt_stack(response: str) -> list[str]:
        """Extract the tagger's top-level ``prompt_stack`` array.

        Deliberately NOT part of ``metadata``: metadata fields become
        ``RAGTag``s, so they are written to Chroma and merged into the
        scene file. A prompt stack is presentation, not retrieval, so it
        travels as a sibling key and never touches either.
        """
        return CommonUtils._string_list(response, 'prompt_stack')

    @staticmethod
    def get_families(response: str) -> list[str]:
        """Extract the mood router's top-level ``families`` array."""
        return CommonUtils._string_list(response, 'families')

    @staticmethod
    def normalize_for_dedup(text: str)->str:
        """ remove emojis and other markdown """
        text = re.sub(r'[\U0001F600-\U0001F64F\u2600-\u26FF\u2700-\u27BF]', '', text)
        return ' '.join(text.lower().split())

    @staticmethod
    def stringify_lists(nested_list: list|str)->str:
        """ return a flat string """
        def process(item):
            result = []
            if isinstance(item, list):
                for subitem in item:
                    result.extend(process(subitem))
            else:
                result.append(str(item))
            return result
        flat_strings = process(nested_list)
        return '\n\n'.join(flat_strings)

    def create_heatmap(self, hot_max: int = 0, reverse: bool =False)->dict[int:int]:
        """
        Return a dictionary of ten color ascii codes (values) with the keys representing
        the maximum integer for said color code:
        ./heat_map(10) --> {0: 123, 1: 51, 2: 46, 3: 42, 4: 82, 5: 154,
                            6: 178, 7: 208, 8: 166, 9: 203, 10: 196}
        Options: reverse = True for opposite effect
        """
        heat = {0: 123} # declare a zero
        colors = [51, 46, 42, 82, 154, 178, 208, 166, 203, 196]
        if self.opts.light_mode:
            heat = {0: 21} # declare a zero
            colors = [19, 26, 30, 28, 65, 58, 94, 130, 124, 196]
        if reverse:
            colors = colors[::-1]
            heat = {0: 196} # declare a zero
        for i in range(10):
            x = int(((i+1)/10) * hot_max)
            heat[x] = colors[i]
        return heat

    def empty_chat_history(self) -> dict:
        """Default branched history. Never a list — callers do .items()."""
        assistant = bool(getattr(self.opts, 'assistant_mode', False))
        return {
            'story': [],
            'assistant': [],
            'current': 'assistant' if assistant else 'story',
            'branch_modes': {},
            'assistant_mode': assistant,
            'version': HISTORY_VERSION,
        }

    def active_branch(self, history: dict | None = None) -> str:
        """See module-level ``active_branch``."""
        hist = history if isinstance(history, dict) else self.load_chat()
        return active_branch(bool(self.opts.assistant_mode), hist)

    def save_chat(self, history)->None:
        """Persist chat history as JSON. Atomic replace + .bak."""
        if self.opts.continue_from != -1:
            if self.opts.debug:
                self.console.print('CONTINUE_FROM Enabled. Not saving chat',
                                   style=f'color({self.opts.color})', highlight=True)
            return
        if not isinstance(history, dict):
            print(f'Error saving chat: history is {type(history).__name__}, not dict')
            return
        history.setdefault('version', HISTORY_VERSION)
        history_file = os.path.join(self.opts.vector_dir, HISTORY_JSON)
        try:
            _atomic_write_json(history_file, history)
            self.chat_history_session = history
        except FileNotFoundError as e:
            print(f'Error saving chat. Check --history-dir\n{e}')
        except Exception as exc:  # pylint: disable=broad-exception-caught
            print(f'Error saving chat: {exc}')

    def load_chat(self)->dict:
        """Load JSON history."""
        loaded = load_history_from_dir(self.opts.vector_dir)
        if loaded is None:
            if isinstance(self.chat_history_session, dict):
                return self.chat_history_session
            self.chat_history_session = self.empty_chat_history()
            return self.chat_history_session
        self.chat_history_session = loaded
        return self.chat_history_session

    def write_debug(self, prefix: str, message: str)->None:
        """ Write to vector_data/{prefix}_debug.log """
        sanitized = prefix.replace('/', '-')
        with open(os.path.join(self.opts.vector_dir, f'{sanitized}_debug.log'),
                  'w', encoding='utf-8') as f:
            f.write(str(message))

    @staticmethod
    def get_time(tzone: str)->str:
        """ return the time """
        mdt_timezone = pytz.timezone(tzone)
        my_time = datetime.datetime.now(mdt_timezone)
        _str_fmt = (f'{my_time.year}-{my_time.month}-{my_time.day}'
                   f':{my_time.hour}:{my_time.minute}:{my_time.second}'
                   f' {"AM" if my_time.hour < 12 else "PM"}')
        return _str_fmt
