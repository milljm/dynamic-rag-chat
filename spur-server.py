#!/usr/bin/env python3
# pylint: disable=line-too-long,too-many-lines  # Wrapper file containing all GUI adaptation code

"""
Spur adapter — drop this next to chat.py.

The React UI is only a view. This process owns Chat / SessionContext /
RenderWindow: branches, JSON history, RAG clone/reset, agent tools,
prepare_turn, stream_response, save_history. LM Studio (or whatever is
in .chat.yaml) is reached the same way the terminal app already does.

  ./chat.py --spur

One process: this adapter on :8765 also serves the built UI from
spur/dist/client. First run builds the UI (needs Node). Rebuild with
./chat.py --spur --spur-rebuild.

Split-dev (optional): python spur-server.py   then
  VITE_CHAT_API=http://127.0.0.1:8765 npm run dev   in spur/
"""
from __future__ import annotations

import asyncio
import base64
import json
import mimetypes
import os
import queue
import re
import shutil
import sys
import threading
import time
import uuid
from copy import deepcopy
from pathlib import Path
from typing import Any, AsyncIterator, Iterator

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from rich.console import Console

# Import local modules. The project root is automatically in sys.path
# when running python spur-server.py from the repo root.
from chat import (
    Chat,
    ChatOptions,
    SessionContext,
    parse_args,
    parse_user_input,
    seed_from_string,
)
from src.model_orchestrator import Orchestration
from src.think_tags import ThinkFeed
from src.gold_fetch import MAX_GOLD_FETCHES, recall_status
from src.search_fetch import (
    MidTurnFeed,
    MAX_SEARCH_FETCHES,
    MAX_URL_FETCHES,
    search_status,
    url_status,
)
from src.attachment_store import list_attachments
from src.video_pipeline import (
    VIDEO_MIMES, VideoConfig, VideoPipelineError, analysis_dir, analyze_video,
    build_timeline, key_frame_data_urls, poster_data_url, video_path,
)
from src.video_store import VideoStore
from src.audio_pipeline import (
    AUDIO_MIMES, AudioConfig, analysis_dir as audio_analysis_dir,
    analyze_audio, audio_path, build_audio_timeline, probe_audio,
)
from src.audio_store import AudioStore
from src.chat_utils import (
    HISTORY_META_KEYS,
    CommonUtils,
    EndMarkerFeed,
    load_history_from_dir,
    drop_last_assistant,
    edit_user_turn as slice_edit_user_turn,
    purge_rag_entries,
    rebranch_rag_entry_refs,
    stamp_user_rag_entry_ids,
    strip_end_markers,
)
from src.settings_yaml import (
    ALL_KEYS,
    TUNING_KEYS,
    blank,
    list_models,
    load_file as load_settings_file,
    save_file as save_settings_file,
)
from src.sd_client import ping_sd, sd_enabled
from src.sd_session import clear_session
from src.prompt_progress import (
    PromptProgress,
    abort_generation,
    begin_generation,
    format_prompt_status,
    generation_stopped,
    stop_inference,
)


ROOT = os.path.dirname(os.path.abspath(__file__))

LOCKED_BRANCHES = frozenset({'assistant', 'story'})
# Metadata keys in the history file — not message lists.
RESERVED_NAMES = frozenset(
    {'current', 'assistant', 'story', 'assistant_mode', 'branch_modes', 'version'}
)

app = FastAPI(title='Spur')
app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],
    allow_methods=['*'],
    allow_headers=['*'],
)

console = Console(highlight=True)
_chat: Chat | None = None
_stream_lock = threading.Lock()
_streams = 0
YAML_PATH = Path(ROOT) / '.chat.yaml'


def get_chat() -> Chat:
    global _chat
    if _chat is None:
        opts = ChatOptions.from_yaml(ROOT)
        args = parse_args(sys.argv[1:], opts)
        built = ChatOptions.from_args(ROOT, args, opts)
        built.seed = seed_from_string(str(built.seed))
        session = SessionContext.from_args(console, built)
        _chat = Chat(session, built)
        _sync_chat_object(_chat)
    return _chat


def _opts_snapshot(opts: ChatOptions) -> dict[str, str]:
    """Effective running values (after inherit)."""
    snapshot = {
        'llm_server': blank(opts.host),
        'api_key': blank(opts.api_key) or 'none',
        'model': blank(opts.model),
        'pre_llm': blank(opts.preconditioner),
        'embedding_llm': blank(opts.embeddings),
        'pre_server': blank(opts.pre_host),
        'embedding_server': blank(opts.emb_host),
        'vision_llm': blank(opts.vision_llm),
        'vision_server': blank(opts.vision_host),
        'agent_llm': blank(opts.agent_llm),
        'agent_server': blank(opts.agent_host),
        'coder_llm': blank(opts.coder_llm),
        'coder_server': blank(opts.coder_host),
        'casual_llm': blank(opts.casual_llm),
        'casual_server': blank(opts.casual_host),
        'general_llm': blank(opts.general_llm),
        'general_server': blank(opts.general_host),
        'structured_llm': blank(opts.structured_llm),
        'structured_server': blank(opts.structured_host),
        'nsfw_llm': blank(opts.nsfw_llm),
        'nsfw_server': blank(opts.nsfw_host),
        'polisher_llm': blank(opts.polisher_llm),
        'polisher_server': blank(opts.polisher_host),
        'entity_llm': blank(opts.entity_llm),
        'entity_server': blank(opts.entity_host),
        'rerank_llm': blank(getattr(opts, 'rerank_llm', '')),
        'rerank_server': blank(getattr(opts, 'rerank_host', '')),
        'tavily_key': blank(opts.tavily_key),
        'sd_server': blank(getattr(opts, 'sd_server', '')),
        'sd_model': blank(getattr(opts, 'sd_model', '')),
    }
    # Sampling knobs (temperature / top_p / reasoning effort) per role.
    for key in TUNING_KEYS:
        if key.endswith('_reasoning_effort'):
            snapshot[key] = blank(getattr(opts, key, ''))
        else:
            value = getattr(opts, key, None)
            snapshot[key] = '' if value is None else str(value)
    return snapshot


def _rebuild_chat_from_yaml() -> None:
    """Replace the live Chat after ``.chat.yaml`` changes. Next turn uses new models."""
    global _chat
    prev = _chat
    opts = ChatOptions.from_yaml(ROOT)
    if prev is not None:
        opts.assistant_mode = bool(prev.opts.assistant_mode)
        opts.vector_dir = prev.opts.vector_dir
        opts.verbose = bool(prev.opts.verbose)
        opts.debug = bool(prev.opts.debug)
        opts.no_rags = bool(prev.opts.no_rags)
        opts.light_mode = bool(prev.opts.light_mode)
        opts.disable_thinking = bool(prev.opts.disable_thinking)
        seed_src = prev.opts.seed
    else:
        seed_src = opts.seed
    if isinstance(seed_src, int):
        opts.seed = seed_src
    else:
        opts.seed = seed_from_string(str(seed_src or ''))
    session = SessionContext.from_args(console, opts)
    new_chat = Chat(session, opts)
    _sync_chat_object(new_chat)
    _chat = new_chat


def sse(obj: dict[str, Any]) -> str:
    # Escape < > so a proxy/browser that HTML-parses the SSE body cannot
    # treat a MiniMax inner <think> token as a real tag and swallow the rest
    # of the stream.
    payload = json.dumps(obj).replace('<', '\\u003c').replace('>', '\\u003e')
    return f'data: {payload}\n\n'


def _hook_sse(kind: str, payload: Any) -> bytes:
    """status_hook / image_hook frames from the SD or web agent thread."""
    if kind == 'image' and isinstance(payload, dict):
        return sse({
            'type': 'image',
            'name': payload.get('name') or 'image.png',
            'mime': payload.get('mime') or 'image/png',
            'dataUrl': payload.get('dataUrl') or '',
            'size': int(payload.get('size') or 0),
            'prompt': payload.get('prompt') or '',
            'negative': payload.get('negative') or '',
        }).encode()
    return sse({'type': 'status', 'message': str(payload)}).encode()


async def _aiter_sync(
    factory, request: Request | None = None,
) -> AsyncIterator[bytes]:
    """Run a sync iterator in a thread so each item can flush over SSE."""
    boxed: queue.Queue[tuple[str, Any]] = queue.Queue()

    def run() -> None:
        try:
            for item in factory():
                boxed.put(('item', item))
        except Exception as exc:  # pylint: disable=broad-exception-caught
            boxed.put(('err', exc))
        else:
            boxed.put(('done', None))

    task = asyncio.create_task(asyncio.to_thread(run))
    try:
        while True:
            if request is not None and await request.is_disconnected():
                abort_generation()
            try:
                kind, payload = boxed.get_nowait()
            except queue.Empty:
                if task.done() and boxed.empty():
                    break
                await asyncio.sleep(0.02)
                continue
            if kind == 'done':
                break
            if kind == 'err':
                raise payload
            yield payload
    except asyncio.CancelledError:
        abort_generation()
        raise
    finally:
        abort_generation()
        try:
            await asyncio.wait_for(asyncio.shield(task), timeout=2.0)
        except (asyncio.TimeoutError, asyncio.CancelledError):
            pass
        except Exception:  # pylint: disable=broad-exception-caught
            pass


def _status_sse(
    message: str, model: str = '', route: str = '', context: int = 0,
    recalled: list[str] | None = None,
    searched: list[str] | None = None,
    scraped: list[str] | None = None,
) -> bytes:
    """status event; attach recalled names / search queries / page URLs so Spur badges the turn."""
    payload: dict[str, Any] = {
        'type': 'status',
        'message': message,
        'model': model or '',
        'route': route or '',
        'context': context or 0,
    }
    if recalled:
        payload['recalled'] = list(recalled)
    if searched:
        payload['searched'] = list(searched)
    if scraped:
        payload['scraped'] = list(scraped)
    return sse(payload).encode()


def _history(chat: Chat) -> dict:
    hist = chat.session.common.load_chat()
    if isinstance(hist, dict):
        return hist
    return chat.session.common.empty_chat_history()


def _vector_dir() -> str:
    if _chat is not None:
        return _chat.opts.vector_dir
    opts = ChatOptions.from_yaml(ROOT)
    vdir = opts.vector_dir
    if not os.path.isabs(vdir):
        vdir = os.path.join(ROOT, vdir)
    return vdir


def _video_config(chat: Chat | None = None) -> VideoConfig:
    """``video:`` section of .chat.yaml -> VideoConfig (flat keys).

    The Settings-page slider writes ``chat.video_every_n_seconds``; when
    set (> 0) it overrides the section's ``every_n_seconds``.
    """
    path = Path(ROOT) / '.chat.yaml'
    raw: dict = {}
    if path.is_file():
        try:
            # pylint: disable=import-outside-toplevel
            import yaml
            doc = yaml.safe_load(path.read_text(encoding='utf-8')) or {}
            section = doc.get('video')
            raw = section if isinstance(section, dict) else {}
        except Exception:  # pylint: disable=broad-exception-caught
            raw = {}
    cfg = VideoConfig.from_mapping(raw)
    if chat is not None:
        override = float(getattr(chat.opts, 'video_every_n_seconds', 0) or 0)
        if override > 0:
            cfg.every_n_seconds = override
    # Re-derive the timeline batch span from the final interval (the slider
    # override above may have changed it); no-op when batch_frames is pinned.
    cfg.resolve()
    return cfg


def _video_store(chat: Chat) -> VideoStore | None:
    """Per-branch Chroma store for video summaries (None without Chat)."""
    try:
        rag = chat.session.context.rag
        branch = CommonUtils.active_branch(_history(chat))
        return VideoStore(rag, str(branch))
    except Exception:  # pylint: disable=broad-exception-caught
        return None


def _vision_llm(chat: Chat):
    """The configured vision ChatOpenAI, or None."""
    try:
        return chat.session.renderer.orchestrator.get_model('vision')
    except Exception:  # pylint: disable=broad-exception-caught
        return None


def _audio_config(chat: Chat | None = None) -> AudioConfig:
    """``audio:`` section of .chat.yaml -> AudioConfig (flat keys).

    The Settings-page slider writes ``chat.audio_chunk_seconds``; when
    set (> 0) it overrides the section's ``chunk_seconds``. resolve()
    re-clamps to the 5-30s encoder-safe window either way.
    """
    path = Path(ROOT) / '.chat.yaml'
    raw: dict = {}
    if path.is_file():
        try:
            # pylint: disable=import-outside-toplevel
            import yaml
            doc = yaml.safe_load(path.read_text(encoding='utf-8')) or {}
            section = doc.get('audio')
            raw = section if isinstance(section, dict) else {}
        except Exception:  # pylint: disable=broad-exception-caught
            raw = {}
    cfg = AudioConfig.from_mapping(raw)
    if chat is not None:
        override = float(getattr(chat.opts, 'audio_chunk_seconds', 0) or 0)
        if override > 0:
            cfg.chunk_seconds = override
    cfg.resolve()
    return cfg


def _audio_store(chat: Chat) -> AudioStore | None:
    """Per-branch Chroma store for audio descriptions (None without Chat)."""
    try:
        rag = chat.session.context.rag
        branch = CommonUtils.active_branch(_history(chat))
        return AudioStore(rag, str(branch))
    except Exception:  # pylint: disable=broad-exception-caught
        return None


def _audio_llm(chat: Chat):
    """The configured audio ChatOpenAI, or None."""
    try:
        return chat.session.renderer.orchestrator.get_model('audio')
    except Exception:  # pylint: disable=broad-exception-caught
        return None


def read_hist() -> dict:
    """Load JSON without constructing Chat/Chroma."""
    loaded = load_history_from_dir(_vector_dir())
    if isinstance(loaded, dict):
        return loaded
    if _chat is not None:
        return _history(_chat)
    return {
        'story': [],
        'assistant': [],
        'current': 'story',
        'branch_modes': {},
        'assistant_mode': False,
        'version': 1,
    }


def _canonical_mode(name: str) -> bool | None:
    if name == 'assistant':
        return True
    if name == 'story':
        return False
    return None


def _persisted_mode(hist: dict, name: str, fallback: bool = False) -> bool:
    canon = _canonical_mode(name)
    if canon is not None:
        return canon
    return bool(hist.get('branch_modes', {}).get(name, fallback))


def _turn_count(msgs: list) -> int:
    if not msgs:
        return 0
    return sum(1 for m in msgs if isinstance(m, dict) and m.get('role') == 'user')


def _refresh_mode_runtime(chat: Chat) -> None:
    mode = bool(chat.opts.assistant_mode)
    renderer = chat.session.renderer
    context = chat.session.context
    for holder in (
        getattr(renderer, 'opts', None),
        getattr(renderer, 'args', None),
        getattr(renderer, 'state', None),
        getattr(getattr(renderer, 'prompts', None), 'args', None),
        getattr(context, 'opts', None),
        getattr(context, 'args', None),
        getattr(getattr(context, 'prompts', None), 'args', None),
    ):
        if holder is not None and hasattr(holder, 'assistant_mode'):
            holder.assistant_mode = mode
    if hasattr(renderer, 'state'):
        renderer.state.assistant_mode = mode
    renderer.assistant_prompt = mode
    context.assistant_prompt = mode
    context.mode = 'document_topics' if mode else 'entity'
    if hasattr(renderer, 'prompts') and hasattr(renderer.prompts, 'build_prompts'):
        renderer.prompts.build_prompts()
    if hasattr(renderer, 'build_prompts'):
        renderer.build_prompts()
    if hasattr(context, 'prompts') and hasattr(context.prompts, 'build_prompts'):
        context.prompts.build_prompts()


def _sync_chat_object(chat: Chat, hist: dict | None = None) -> tuple[str, bool]:
    hist = hist or _history(chat)
    branch = hist.get('current', 'story')
    mode = _persisted_mode(
        hist, branch, fallback=bool(hist.get('assistant_mode', False))
    )
    chat.chat_branch = branch
    chat.opts.assistant_mode = mode
    hist['assistant_mode'] = mode
    hist.setdefault('branch_modes', {})
    if _canonical_mode(branch) is None:
        hist['branch_modes'][branch] = mode
    chat.session.common.save_chat(hist)
    _refresh_mode_runtime(chat)
    return branch, mode


def _message_text(value: Any) -> str:
    if value is None:
        return ''
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                parts.append(
                    _message_text(item.get('text') or item.get('content') or '')
                )
        return ''.join(parts)
    return str(value)


def _mode_label(assistant: bool) -> str:
    return 'assistant' if assistant else 'story'


def session_payload(chat: Chat | None = None) -> dict[str, Any]:
    hist = _history(chat) if chat is not None else read_hist()
    if not isinstance(hist, dict):
        hist = {
            'story': [],
            'assistant': [],
            'current': 'story',
            'branch_modes': {},
            'assistant_mode': False,
        }
    if chat is not None:
        current, mode = _sync_chat_object(chat, hist)
    else:
        current = hist.get('current', 'story')
        mode = _persisted_mode(
            hist, current, fallback=bool(hist.get('assistant_mode', False))
        )
    branches: dict[str, Any] = {}
    for name, msgs in hist.items():
        if name in HISTORY_META_KEYS or not isinstance(msgs, list):
            continue
        locked = name in LOCKED_BRANCHES
        assistant = _persisted_mode(hist, name, fallback=mode)
        clean = []
        for m in msgs:
            if isinstance(m, dict):
                row = {
                    'role': 'user' if m.get('role') == 'user' else 'assistant',
                    'content': _message_text(m.get('content')),
                }
                if m.get('reasoning'):
                    row['reasoning'] = m['reasoning']
                if m.get('metrics'):
                    row['metrics'] = m['metrics']
                if m.get('attachments'):
                    row['attachments'] = _hydrate_attachments(
                        _vector_dir(), m['attachments']
                    )
                if m.get('recalled'):
                    row['recalled'] = list(m['recalled'])
                if m.get('searched'):
                    row['searched'] = list(m['searched'])
                if m.get('scraped'):
                    row['scraped'] = list(m['scraped'])
                if m.get('ragIds'):
                    row['ragIds'] = list(m['ragIds'])
                if m.get('ragEntryIds'):
                    row['ragEntryIds'] = list(m['ragEntryIds'])
                clean.append(row)
            elif isinstance(m, str) and m.strip():
                clean.append({'role': 'assistant', 'content': m})
        branches[name] = {
            'id': name,
            'name': name,
            'mode': _mode_label(assistant),
            'locked': locked,
            'messages': clean,
        }
    if 'story' not in branches:
        branches['story'] = {
            'id': 'story',
            'name': 'story',
            'mode': 'story',
            'locked': True,
            'messages': [],
        }
    if 'assistant' not in branches:
        branches['assistant'] = {
            'id': 'assistant',
            'name': 'assistant',
            'mode': 'assistant',
            'locked': True,
            'messages': [],
        }
    if current not in branches:
        current = 'story'
    opts = chat.opts if chat is not None else ChatOptions.from_yaml(ROOT)
    return {
        'currentId': current,
        'branches': branches,
        'needsSetup': _core_setup_incomplete(opts),
        'sdEnabled': sd_enabled(getattr(opts, 'sd_server', '')),
    }


def _core_setup_incomplete(opts: ChatOptions) -> bool:
    """True when the three required models + a server URL are missing."""
    snap = _opts_snapshot(opts)
    has_server = bool(blank(snap.get('llm_server')) or blank(snap.get('embedding_server')))
    return not (
        blank(snap.get('model'))
        and blank(snap.get('pre_llm'))
        and blank(snap.get('embedding_llm'))
        and has_server
    )


def switch_branch(chat: Chat, name: str) -> tuple[bool, str]:
    hist = _history(chat)
    if not isinstance(hist.get(name), list):
        return False, f"Branch '{name}' does not exist."
    old = hist.get('current', 'story')
    if name == old:
        return True, f"Already on '{name}'."
    new_mode = _persisted_mode(hist, name, fallback=bool(chat.opts.assistant_mode))
    hist['current'] = name
    hist['assistant_mode'] = new_mode
    if _canonical_mode(name) is None:
        hist.setdefault('branch_modes', {})[name] = new_mode
    chat.session.common.save_chat(hist)
    chat.chat_branch = name
    chat.opts.assistant_mode = new_mode
    if hasattr(chat.session.renderer, 'clear_ooc'):
        chat.session.renderer.clear_ooc()
    # Point scene + fable at the branch now, not lazily at the next turn.
    context = getattr(chat.session, 'context', None)
    if context is not None:
        context.switch_ephemeral_branch(name)
    _refresh_mode_runtime(chat)
    return True, f"Switched to '{name}'."


def create_branch(chat: Chat, name: str, cut_turns: int | None) -> tuple[bool, str]:
    name = (name or '').strip()
    if not name:
        return False, 'Branch name cannot be empty.'
    if name in RESERVED_NAMES:
        return False, f"'{name}' is reserved."
    hist = _history(chat)
    src = hist.get('current', 'story')
    base = hist.get(src, [])
    if not isinstance(base, list):
        return False, f"Source branch '{src}' is invalid."
    if name in hist:
        return switch_branch(chat, name)
    if cut_turns is not None:
        cut_idx = max(0, min(int(cut_turns) * 2, len(base)))
        new_list = deepcopy(base[:cut_idx])
    else:
        new_list = deepcopy(base)
    # Forked messages keep the source branch's ragEntryIds; point them at
    # this fork's collections so ref-based purges (edit re-run, rewind,
    # delete-last, regenerate) hit the data that is actually retrieved —
    # clone_collection preserves doc_ids, so the rewritten refs resolve.
    rebranch_rag_entry_refs(new_list, src, name)
    source_mode = _persisted_mode(hist, src, fallback=bool(chat.opts.assistant_mode))
    hist[name] = new_list
    hist['current'] = name
    hist.setdefault('branch_modes', {})[name] = source_mode
    hist['assistant_mode'] = source_mode
    try:
        chat.session.common.save_chat(hist)
        if hasattr(chat.session.renderer, 'clear_ooc'):
            chat.session.renderer.clear_ooc()
        # Each branch is its own book: the fable and the grounded scene
        # travel with the fork.
        context = getattr(chat.session, 'context', None)
        if context is not None:
            context.fork_ephemeral_branch(src, name, cut_turns)
            # The fork is now the current branch — scene + fable follow
            # immediately, not at the next turn.
            context.switch_ephemeral_branch(name)
        if cut_turns is None:
            chat.session.rag.clone_collection(src, name, overwrite=False)
        elif hasattr(chat.session.rag, 'build_collection_from_texts'):
            texts = [
                m.get('content', '') if isinstance(m, dict) else str(m)
                for m in new_list
            ]
            chat.session.rag.build_collection_from_texts(name, texts, overwrite=True)
        chat.chat_branch = name
        chat.opts.assistant_mode = source_mode
        _refresh_mode_runtime(chat)
        return True, f"Branched to '{name}'."
    except Exception as exc:  # pylint: disable=broad-exception-caught
        hist.pop(name, None)
        hist['current'] = src
        hist.setdefault('branch_modes', {}).pop(name, None)
        chat.session.common.save_chat(hist)
        chat.chat_branch = src
        return False, f'RAG sync failed: {exc}'


def delete_branch(chat: Chat, name: str) -> tuple[bool, str]:
    if name in RESERVED_NAMES or name in LOCKED_BRANCHES:
        return False, f"Cannot delete protected branch '{name}'."
    hist = _history(chat)
    if hist.get('current') == name:
        return False, 'Cannot delete the branch you are on.'
    if name not in hist or not isinstance(hist.get(name), list):
        return False, f"Unknown branch '{name}'."
    hist.pop(name, None)
    hist.get('branch_modes', {}).pop(name, None)
    chat.session.common.save_chat(hist)
    if hasattr(chat.session.rag, 'wipe_branch_stores'):
        chat.session.rag.wipe_branch_stores(name)
    elif hasattr(chat.session.rag, 'delete_collection'):
        chat.session.rag.delete_collection(name)
    context = getattr(chat.session, 'context', None)
    if context is not None:
        context.delete_ephemeral_branch(name)
    return True, f"Deleted '{name}'."


def _clear_sd(chat: Chat) -> None:
    """Drop the Image-mode prompt stack (rewind / reset / delete-last)."""
    clear_session(str(getattr(chat.opts, 'vector_dir', '') or ''))


def reset_branch(chat: Chat) -> tuple[bool, str]:
    hist = _history(chat)
    branch = hist.get('current', 'story')
    if hasattr(chat.session.rag, 'wipe_branch_stores'):
        chat.session.rag.wipe_branch_stores(branch)
    elif hasattr(chat.session.rag, 'delete_collection'):
        chat.session.rag.delete_collection(branch)
    hist[branch] = []
    chat.session.common.save_chat(hist)
    context = getattr(chat.session, 'context', None)
    if context is not None:
        context.reset_ephemeral_branch(branch)
    if hasattr(chat.session.renderer, 'clear_ooc'):
        chat.session.renderer.clear_ooc()
    _clear_sd(chat)
    return True, f"Reset '{branch}'."


def _purge_chat_rag(chat: Chat, messages: list) -> None:
    """Drop turn-scoped RAG parents listed on ``messages``.

    Called from rewind / delete-last / edit-user / regenerate so the next
    retrieve no longer sees the discarded turn's pre-processor snippets.
    Gold cabinet files are never in those refs.
    """
    rag = getattr(getattr(chat, 'session', None), 'rag', None)
    purge_rag_entries(rag, messages)


def delete_last_turn(chat: Chat) -> tuple[bool, str]:
    hist = _history(chat)
    branch = hist.get('current', 'story')
    msgs = hist.get(branch, [])
    if not msgs:
        return False, 'History empty.'
    dropped = []
    if msgs and isinstance(msgs[-1], dict) and msgs[-1].get('role') == 'assistant':
        dropped.append(msgs.pop())
    if msgs and isinstance(msgs[-1], dict) and msgs[-1].get('role') == 'user':
        dropped.append(msgs.pop())
    _purge_chat_rag(chat, dropped)
    hist[branch] = msgs
    chat.session.common.save_chat(hist)
    context = getattr(chat.session, 'context', None)
    if context is not None:
        context.rewind_ephemeral(_turn_count(msgs), branch)
    if hasattr(chat.session.renderer, 'clear_ooc'):
        chat.session.renderer.clear_ooc()
    _clear_sd(chat)
    return True, 'Deleted last turn.'


def pop_last_assistant(chat: Chat) -> tuple[bool, str]:
    hist = _history(chat)
    branch = hist.get('current', 'story')
    msgs = hist.get(branch, []) or []
    dropped = []
    if msgs and isinstance(msgs[-1], dict) and msgs[-1].get('role') == 'assistant':
        dropped.append(msgs[-1])
    if drop_last_assistant(msgs):
        _purge_chat_rag(chat, dropped)
        hist[branch] = msgs
        chat.session.common.save_chat(hist)
    if hasattr(chat.session.renderer, 'clear_ooc'):
        chat.session.renderer.clear_ooc()
    return True, 'Popped last assistant.'


def edit_user_turn(chat: Chat, n: int, text: str) -> tuple[bool, str]:
    """Replace the nth user turn (1-based) and drop everything after it."""
    hist = _history(chat)
    branch = hist.get('current', 'story')
    msgs = list(hist.get(branch, []) or [])
    sliced = slice_edit_user_turn(msgs, n, text)
    if sliced is None:
        return False, 'No such user turn.'
    dropped = msgs[len(sliced):]
    # The kept user turn is a new query — drop its old embedding too.
    stale = [sliced[-1]] if sliced else []
    _purge_chat_rag(chat, stale + dropped)
    if sliced and isinstance(sliced[-1], dict):
        sliced[-1].pop('ragEntryIds', None)
    hist[branch] = sliced
    chat.session.common.save_chat(hist)
    context = getattr(chat.session, 'context', None)
    if context is not None:
        context.rewind_ephemeral(n - 1, branch)
    if hasattr(chat.session.renderer, 'clear_ooc'):
        chat.session.renderer.clear_ooc()
    return True, 'Edited user turn.'


def rewind_to(chat: Chat, n: int) -> tuple[bool, str]:
    hist = _history(chat)
    branch = hist.get('current', 'story')
    msgs = hist.get(branch, [])
    total = _turn_count(msgs)
    if not 1 <= n <= total:
        return False, f'Rewind needs 1 ≤ N ≤ {total}.'
    kept = msgs[: n * 2]
    _purge_chat_rag(chat, msgs[n * 2:])
    hist[branch] = kept
    chat.session.common.save_chat(hist)
    context = getattr(chat.session, 'context', None)
    if context is not None:
        context.rewind_ephemeral(n, branch)
    if hasattr(chat.session.renderer, 'clear_ooc'):
        chat.session.renderer.clear_ooc()
    _clear_sd(chat)
    return True, f'Rewound to turn {n} of {total}.'


def set_assistant_mode(chat: Chat, enabled: bool) -> tuple[bool, str]:
    hist = _history(chat)
    current = hist.get('current', 'story')
    canon = _canonical_mode(current)
    target = canon if canon is not None else bool(enabled)
    if canon is None:
        hist.setdefault('branch_modes', {})[current] = target
    hist['assistant_mode'] = target
    chat.opts.assistant_mode = target
    chat.chat_branch = current
    chat.session.common.save_chat(hist)
    _refresh_mode_runtime(chat)
    return True, _mode_label(target)


def _slim_attachments(vector_dir: str, attachments: list | None) -> list[dict]:
    """Never store dataUrls in history. Images live under vector_dir/uploads/."""
    if not attachments:
        return []
    upload_dir = os.path.join(vector_dir, 'uploads')
    os.makedirs(upload_dir, exist_ok=True)
    slim: list[dict] = []
    for raw in attachments:
        if not isinstance(raw, dict):
            continue
        rec = {
            k: raw[k]
            for k in ('id', 'name', 'mime', 'kind', 'size', 'prompt',
                      'negative', 'videoId', 'audioId')
            if raw.get(k) is not None
        }
        rec.setdefault('id', uuid.uuid4().hex)
        if rec.get('kind') == 'video':
            # Videos stay on disk; only the reference is kept in history.
            raw.pop('dataUrl', None)
        rec.setdefault('kind', 'image' if raw.get('dataUrl') else 'text')
        if rec.get('kind') == 'text' and raw.get('text'):
            rec['text'] = str(raw['text'])[:100_000]
        data = raw.get('dataUrl')
        if rec.get('kind') == 'image' and isinstance(data, str) and data:
            payload = data.split(',', 1)[1] if data.startswith('data:') and ',' in data else data
            try:
                blob = base64.b64decode(payload)
            except Exception:  # pylint: disable=broad-exception-caught
                blob = b''
            if blob:
                mime = str(rec.get('mime') or 'image/png')
                ext = mimetypes.guess_extension(mime.split(';')[0].strip()) or '.png'
                if ext == '.jpe':
                    ext = '.jpg'
                fname = f"{rec['id']}{ext}"
                with open(os.path.join(upload_dir, fname), 'wb') as handle:
                    handle.write(blob)
                rec['file'] = f'uploads/{fname}'
        slim.append(rec)
    return slim


def _hydrate_attachments(vector_dir: str, attachments: list | None) -> list:
    """Re-attach dataUrls from uploads/ so Spur can render them."""
    if not isinstance(attachments, list):
        return []
    out = []
    for rec in attachments:
        if not isinstance(rec, dict):
            continue
        row = dict(rec)
        row.pop('dataUrl', None)
        if row.get('kind') == 'video' and row.get('videoId'):
            # Re-render chips from a small poster; the video never returns.
            ext = os.path.splitext(str(row.get('name') or ''))[1].lower()
            try:
                vpath = video_path(vector_dir, str(row['videoId']), ext)
                if vpath.is_file():
                    row['dataUrl'] = poster_data_url(vpath, size=640)
            except Exception:  # pylint: disable=broad-exception-caught
                pass
        rel = row.get('file')
        if rel:
            path = os.path.join(vector_dir, rel) if not os.path.isabs(str(rel)) else str(rel)
            try:
                if os.path.isfile(path) and os.path.getsize(path) <= 8_000_000:
                    mime = str(row.get('mime') or 'image/png')
                    b64 = base64.b64encode(open(path, 'rb').read()).decode('ascii')
                    row['dataUrl'] = f'data:{mime};base64,{b64}'
            except Exception:  # pylint: disable=broad-exception-caught
                pass
        out.append(row)
    return out


def persist_turn(  # pylint: disable=too-many-branches  # badge persistence is flat by design
    renderer,
    documents: dict,
    response: str,
    reasoning: str = '',
    metrics: dict | None = None,
    attachments: list | None = None,
    regenerate: bool = False,
    rag_ids: list | None = None,
    recalled: list | None = None,
    searched: list | None = None,
    scraped: list | None = None,
) -> None:
    documents['llm_response'] = response
    documents['regenerate'] = bool(regenerate)
    renderer.save_history(documents, response, reasoning=reasoning)
    common = renderer.common
    hist = common.load_chat()
    if not isinstance(hist, dict):
        hist = common.empty_chat_history()
    branch = hist.get('current', 'story')
    msgs = hist.get(branch) or []
    if not isinstance(msgs, list):
        msgs = []
        hist[branch] = msgs
    if (
        not regenerate
        and len(msgs) >= 3
        and isinstance(msgs[-1], dict)
        and isinstance(msgs[-2], dict)
        and isinstance(msgs[-3], dict)
        and msgs[-1].get('role') == 'assistant'
        and msgs[-2].get('role') == 'user'
        and msgs[-3].get('role') == 'user'
    ):
        msgs.pop(-2)
        hist[branch] = msgs
        common.save_chat(hist)
    if attachments:
        slim = _slim_attachments(_vector_dir(), attachments)
        for m in reversed(msgs):
            if isinstance(m, dict) and m.get('role') == 'user':
                m['attachments'] = slim
                break
    stamp_user_rag_entry_ids(msgs, documents.get('user_rag_entry_ids'))
    extra = {}
    if reasoning and reasoning.strip():
        extra['reasoning'] = reasoning
    if metrics:
        extra['metrics'] = metrics
    if rag_ids:
        extra['ragIds'] = list(rag_ids)
    if recalled:
        extra['recalled'] = list(recalled)
    if searched:
        extra['searched'] = list(searched)
    if scraped:
        extra['scraped'] = list(scraped)
    generated = [
        rec for rec in (documents.get('generated_images') or [])
        if isinstance(rec, dict) and not rec.get('prior')
    ]
    if generated:
        extra['attachments'] = _slim_attachments(_vector_dir(), generated)
    if msgs and isinstance(msgs[-1], dict) and msgs[-1].get('role') == 'assistant':
        # save_history runs sanitize_response which strips ``` fences.
        # Restore the streamed answer so reload still highlights. The
        # end-of-turn markers are cut again here: the stream filter
        # already withholds them, but a raw response must never be able
        # to resurrect one into history.
        msgs[-1]['content'] = strip_end_markers(response)
        msgs[-1].update(extra)
    common.save_chat(hist)


def _rag_ids_for_turn(
    documents: dict,
    body: dict,
    recalled: list[str] | None = None,
) -> list[str]:
    """Cabinet filenames used this turn — list_attachments names, not Chroma ids."""
    cabinet = list_attachments(_vector_dir())
    lower = {
        str(row.get('name') or '').lower(): str(row.get('name') or '')
        for row in cabinet
        if row.get('name')
    }
    found: list[str] = []
    seen: set[str] = set()

    def add(raw: object) -> None:
        name = os.path.basename(str(raw or '').strip())
        if not name:
            return
        canon = lower.get(name.lower(), name)
        key = canon.lower()
        if key in seen:
            return
        seen.add(key)
        found.append(canon)

    for name in CommonUtils.collect_filenames(
        documents.get('attached_filenames'),
        documents.get('attachment_texts'),
        body.get('attachments'),
        body.get('files'),
    ):
        add(name)
    query = str(body.get('text') or documents.get('user_query') or '')
    for name in CommonUtils.extract_filenames(query):
        if name.lower() in lower:
            add(lower[name.lower()])
    gold = str(documents.get('gold_documents') or '')
    for line in gold.splitlines():
        stripped = line.strip()
        if stripped.upper().startswith('ATTACHED FILE:'):
            add(stripped.split(':', 1)[1].strip().split()[0] if ':' in stripped else '')
    for line in str(documents.get('documents_index') or '').splitlines():
        item = line.strip().lstrip('- ').strip()
        if item.lower() in lower:
            add(item)
    for name in recalled or []:
        add(name)
    return found


def apply_includes(chat: Chat, documents: dict, raw: str) -> dict:
    """Load {{path}} / {{https://url}} the same way the terminal does."""
    try:
        parsed = parse_user_input(raw)
    except Exception:  # pylint: disable=broad-exception-caught
        return documents
    includes = list(parsed.includes or [])
    if not includes:
        try:
            includes = chat.session.common.regex.curly_match.findall(raw or '')
        except Exception:  # pylint: disable=broad-exception-caught
            includes = []
    if not includes or not hasattr(chat, 'load_content_as_context'):
        return documents
    urls = [item for item in includes if str(item).lower().startswith('http')]
    hook = getattr(getattr(chat.session, 'renderer', None), 'status_hook', None)
    if urls and callable(hook):
        hook('Fetching URL…')
    wrapped = ' '.join(f'{{{{{item}}}}}' for item in includes)
    try:
        extra = chat.load_content_as_context(wrapped)
    except Exception:  # pylint: disable=broad-exception-caught
        return documents
    documents.setdefault('dynamic_files', '')
    documents.setdefault('dynamic_images', [])
    if extra.get('dynamic_files'):
        documents['dynamic_files'] += extra['dynamic_files']
    if extra.get('dynamic_images'):
        documents['dynamic_images'].extend(extra['dynamic_images'])
    note = extra.get('user_query')
    if note and note != wrapped:
        documents['attached_files_note'] = note
    return documents


def fold_uploads(documents: dict, images: list, files: list,
                 attachments: list | None = None) -> dict:
    """Pixels from `images` or image attachments; text files into dynamic_files."""
    documents.setdefault('dynamic_images', [])
    documents.setdefault('dynamic_files', '')
    seen: set[str] = set()
    extras: list = list(images or [])
    for att in attachments or []:
        if not isinstance(att, dict):
            continue
        kind = str(att.get('kind') or '')
        mime = str(att.get('mime') or '')
        if kind != 'image' and not mime.startswith('image/'):
            continue
        url = att.get('dataUrl') or att.get('data_url')
        if isinstance(url, str) and url.strip():
            extras.append(url)
    for img in extras:
        raw = img
        if not isinstance(raw, str) or not raw.strip():
            continue
        raw = raw.strip()
        key = raw[:80] + str(len(raw))
        if key in seen:
            continue
        seen.add(key)
        documents['dynamic_images'].append(raw)
    for item in files or []:
        name = item.get('name', 'file')
        text = item.get('text', '')
        documents['dynamic_files'] += f'\n--- {name} ---\n\n{text}\n\n'
        CommonUtils.record_attachment(documents, name, text=str(text), kind='text')
    return documents


def include_branch(chat: Chat, documents: dict, name: str) -> dict:
    hist = _history(chat)
    msgs = hist.get(name)
    if not isinstance(msgs, list):
        return documents
    lines = []
    for m in msgs:
        if not isinstance(m, dict):
            continue
        role = 'USER' if m.get('role') == 'user' else 'AI'
        lines.append(f"{role}: {m.get('content', '')}")
    documents.setdefault('dynamic_files', '')
    documents['dynamic_files'] += f'\n=== include:{name} ===\n' + '\n'.join(lines)
    return documents


def _op(fn, *args) -> JSONResponse:
    ok, msg = fn(*args)
    return JSONResponse({'ok': ok, 'error': None if ok else msg, 'message': msg})


@app.get('/api/session')
def api_session() -> dict[str, Any]:
    # JSON history — do not construct Chat/Chroma just to list branches.
    return session_payload(_chat)


@app.post('/api/branches/switch')
async def api_switch(request: Request) -> JSONResponse:
    body = await request.json()
    return _op(switch_branch, get_chat(), str(body.get('id') or ''))


@app.post('/api/branches')
async def api_create(request: Request) -> JSONResponse:
    body = await request.json()
    cut = body.get('cutTurns')
    cut_n = int(cut) if cut is not None else None
    return _op(create_branch, get_chat(), str(body.get('name') or ''), cut_n)


@app.post('/api/branches/delete')
async def api_delete(request: Request) -> JSONResponse:
    body = await request.json()
    return _op(delete_branch, get_chat(), str(body.get('id') or ''))


@app.post('/api/history/reset')
def api_reset() -> JSONResponse:
    """Clear history and RAG for the current branch."""
    return _op(reset_branch, get_chat())


@app.post('/api/history/delete-last')
def api_delete_last() -> JSONResponse:
    """Delete the last turn on the current branch."""
    return _op(delete_last_turn, get_chat())


@app.post('/api/history/rewind')
async def api_rewind(request: Request) -> JSONResponse:
    """Rewind the current branch to turn N."""
    body = await request.json()
    return _op(rewind_to, get_chat(), int(body.get('n') or 0))


@app.post('/api/history/pop-assistant')
def api_pop() -> JSONResponse:
    """Drop the last assistant message (for regenerate)."""
    return _op(pop_last_assistant, get_chat())


@app.post('/api/history/edit-user')
async def api_edit_user(request: Request) -> JSONResponse:
    """Replace user turn N and drop everything after it."""
    body = await request.json()
    return _op(
        edit_user_turn,
        get_chat(),
        int(body.get('n') or 0),
        str(body.get('text') or ''),
    )


@app.post('/api/sd/reset')
def api_sd_reset() -> JSONResponse:
    """Drop the Image-mode prompt stack so the next generate is txt2img."""
    clear_session(_vector_dir())
    return JSONResponse({'ok': True, 'message': 'Image session cleared.'})


@app.post('/api/session/mode')
async def api_mode(request: Request) -> JSONResponse:
    """Switch story vs assistant mode."""
    body = await request.json()
    enabled = str(body.get('mode') or '') == 'assistant'
    return _op(set_assistant_mode, get_chat(), enabled)


@app.get('/api/documents')
def api_documents() -> dict[str, Any]:
    """Whole files in vector_dir/attachments."""
    return {'documents': list_attachments(_vector_dir())}


@app.post('/api/documents/delete')
async def api_documents_delete(request: Request) -> JSONResponse:
    """Remove a named file from the cabinet and gold chunks."""
    body = await request.json()
    name = str(body.get('name') or '')
    if not name:
        return JSONResponse({'ok': False, 'error': 'Missing name', 'message': 'Missing name'})
    chat = get_chat()
    ok = chat.session.context.delete_gold_file(name)
    if not ok:
        return JSONResponse({
            'ok': False, 'error': f'Could not delete {name}', 'message': f'Could not delete {name}',
        })
    return JSONResponse({'ok': True, 'error': None, 'message': f'Deleted {name}'})


def _videos_root() -> Path:
    return Path(_vector_dir()) / 'uploads' / 'videos'


def _video_manifest(root: Path, video_id: str) -> dict:
    """Sidecar {name, mime, size} written at upload time."""
    path = root / f'{video_id}.json'
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _video_library_records() -> list[dict]:
    """Uploaded videos + analyzed state + posters (for the Videos widget)."""
    root = _videos_root()
    store = None
    try:
        store = _video_store(get_chat())
    except Exception:  # pylint: disable=broad-exception-caught
        store = None
    analyzed: dict[str, dict] = {}
    if store is not None:
        try:
            analyzed = {row['video_id']: row for row in store.list_videos()}
        except Exception:  # pylint: disable=broad-exception-caught
            analyzed = {}
    records: list[dict] = []
    if not root.is_dir():
        return records
    for fpath in sorted(root.iterdir(), key=lambda p: p.name.lower()):
        ext = fpath.suffix.lower()
        if not fpath.is_file() or ext not in VIDEO_MIMES:
            continue
        video_id = fpath.stem
        manifest = _video_manifest(root, video_id)
        state = analyzed.get(video_id) or {}
        try:
            size = fpath.stat().st_size
        except OSError:
            size = 0
        try:
            poster = poster_data_url(str(fpath), size=640)
        except Exception:  # pylint: disable=broad-exception-caught
            poster = ''
        records.append({
            'videoId': video_id,
            'name': str(manifest.get('name') or fpath.name),
            'mime': str(manifest.get('mime') or VIDEO_MIMES[ext]),
            'size': size,
            'duration': state.get('duration') or 0.0,
            'analyzed': bool(video_id in analyzed),
            'posterUrl': poster,
        })
    return records


@app.get('/api/videos')
def api_videos() -> dict[str, Any]:
    """The video library (uploads + analysis state + poster thumbnails)."""
    return {'videos': _video_library_records()}


@app.post('/api/upload/video')
async def api_video_upload(request: Request, name: str = '') -> JSONResponse:
    """Raw-bytes upload (no multipart dependency); name carries the ext.

    Storage only — analysis happens at send time.
    """
    base = os.path.basename(name or '').strip()
    ext = os.path.splitext(base)[1].lower()
    if ext not in VIDEO_MIMES:
        return JSONResponse({
            'ok': False,
            'error': f'Unsupported video type: {ext or "unknown"} '
                     f'(mp4, mov, webm only)',
        }, status_code=400)
    blob = await request.body()
    max_bytes = 2 * 1024 * 1024 * 1024
    if not blob:
        return JSONResponse({'ok': False, 'error': 'Empty upload'},
                            status_code=400)
    if len(blob) > max_bytes:
        return JSONResponse({'ok': False, 'error': 'Video exceeds 2GB'},
                            status_code=413)
    video_id = uuid.uuid4().hex
    root = _videos_root()
    root.mkdir(parents=True, exist_ok=True)
    try:
        (root / f'{video_id}{ext}').write_bytes(blob)
        (root / f'{video_id}.json').write_text(json.dumps({
            'name': base,
            'mime': VIDEO_MIMES[ext],
            'size': len(blob),
        }), encoding='utf-8')
    except OSError as exc:
        return JSONResponse({'ok': False, 'error': f'Storage failed: {exc}'},
                            status_code=500)
    return JSONResponse({
        'ok': True, 'videoId': video_id, 'name': base,
        'mime': VIDEO_MIMES[ext], 'size': len(blob),
    })


@app.post('/api/videos/delete')
async def api_videos_delete(request: Request) -> JSONResponse:
    """Remove one video: file, manifest, frames, analysis, RAG entries."""
    body = await request.json()
    video_id = str(body.get('videoId') or '')
    if not re.fullmatch(r'[0-9a-f]{8,64}', video_id):
        return JSONResponse({'ok': False, 'error': 'Invalid video id'},
                            status_code=400)
    root = _videos_root()
    removed = 0
    for fpath in list(root.glob(f'{video_id}.*')) if root.is_dir() else []:
        try:
            fpath.unlink()
            removed += 1
        except OSError:
            pass
    frames = analysis_dir(_vector_dir(), video_id)
    if frames.is_dir():
        shutil.rmtree(frames, ignore_errors=True)
        removed += 1
    store = None
    try:
        store = _video_store(get_chat())
    except Exception:  # pylint: disable=broad-exception-caught
        store = None
    if store is not None:
        try:
            removed += store.delete_video(video_id)
        except Exception:  # pylint: disable=broad-exception-caught
            pass
    return JSONResponse({
        'ok': True, 'error': None, 'message': f'Video deleted',
        'removed': removed,
    })


def _audios_root() -> Path:
    return Path(_vector_dir()) / 'uploads' / 'audios'


def _audio_manifest(root: Path, audio_id: str) -> dict:
    """Sidecar {name, mime, size} written at upload time."""
    path = root / f'{audio_id}.json'
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _audio_library_records() -> list[dict]:
    """Uploaded audio + analyzed state (for the Audio widget)."""
    root = _audios_root()
    store = None
    try:
        store = _audio_store(get_chat())
    except Exception:  # pylint: disable=broad-exception-caught
        store = None
    analyzed: dict[str, dict] = {}
    if store is not None:
        try:
            analyzed = {row['audio_id']: row for row in store.list_audios()}
        except Exception:  # pylint: disable=broad-exception-caught
            analyzed = {}
    records: list[dict] = []
    if not root.is_dir():
        return records
    for fpath in sorted(root.iterdir(), key=lambda p: p.name.lower()):
        ext = fpath.suffix.lower()
        if not fpath.is_file() or ext not in AUDIO_MIMES:
            continue
        audio_id = fpath.stem
        manifest = _audio_manifest(root, audio_id)
        state = analyzed.get(audio_id) or {}
        try:
            size = fpath.stat().st_size
        except OSError:
            size = 0
        try:
            duration = float(state.get('duration') or 0.0)
            if duration <= 0:
                duration = float(probe_audio(fpath).duration)
        except Exception:  # pylint: disable=broad-exception-caught
            duration = 0.0
        records.append({
            'audioId': audio_id,
            'name': str(manifest.get('name') or fpath.name),
            'mime': str(manifest.get('mime') or AUDIO_MIMES[ext]),
            'size': size,
            'duration': duration,
            'analyzed': bool(audio_id in analyzed),
        })
    return records


@app.get('/api/audios')
def api_audios() -> dict[str, Any]:
    """The audio library (uploads + analysis state)."""
    return {'audios': _audio_library_records()}


@app.post('/api/upload/audio')
async def api_audio_upload(request: Request, name: str = '') -> JSONResponse:
    """Raw-bytes upload (no multipart dependency); name carries the ext.

    Storage only — analysis happens at send time.
    """
    base = os.path.basename(name or '').strip()
    ext = os.path.splitext(base)[1].lower()
    if ext not in AUDIO_MIMES:
        return JSONResponse({
            'ok': False,
            'error': f'Unsupported audio type: {ext or "unknown"} '
                     f'(mp3, wav, flac, ogg, m4a, aac, opus only)',
        }, status_code=400)
    blob = await request.body()
    max_bytes = 200 * 1024 * 1024
    if not blob:
        return JSONResponse({'ok': False, 'error': 'Empty upload'},
                            status_code=400)
    if len(blob) > max_bytes:
        return JSONResponse({'ok': False, 'error': 'Audio exceeds 200MB'},
                            status_code=413)
    audio_id = uuid.uuid4().hex
    root = _audios_root()
    root.mkdir(parents=True, exist_ok=True)
    try:
        (root / f'{audio_id}{ext}').write_bytes(blob)
        (root / f'{audio_id}.json').write_text(json.dumps({
            'name': base,
            'mime': AUDIO_MIMES[ext],
            'size': len(blob),
        }), encoding='utf-8')
    except OSError as exc:
        return JSONResponse({'ok': False, 'error': f'Storage failed: {exc}'},
                            status_code=500)
    return JSONResponse({
        'ok': True, 'audioId': audio_id, 'name': base,
        'mime': AUDIO_MIMES[ext], 'size': len(blob),
    })


@app.post('/api/audios/delete')
async def api_audios_delete(request: Request) -> JSONResponse:
    """Remove one audio file: file, manifest, chunks, analysis, RAG entries."""
    body = await request.json()
    audio_id = str(body.get('audioId') or '')
    if not re.fullmatch(r'[0-9a-f]{8,64}', audio_id):
        return JSONResponse({'ok': False, 'error': 'Invalid audio id'},
                            status_code=400)
    root = _audios_root()
    removed = 0
    for fpath in list(root.glob(f'{audio_id}.*')) if root.is_dir() else []:
        try:
            fpath.unlink()
            removed += 1
        except OSError:
            pass
    chunks = audio_analysis_dir(_vector_dir(), audio_id)
    if chunks.is_dir():
        shutil.rmtree(chunks, ignore_errors=True)
        removed += 1
    store = None
    try:
        store = _audio_store(get_chat())
    except Exception:  # pylint: disable=broad-exception-caught
        store = None
    if store is not None:
        try:
            removed += store.delete_audio(audio_id)
        except Exception:  # pylint: disable=broad-exception-caught
            pass
    return JSONResponse({
        'ok': True, 'error': None, 'message': 'Audio deleted',
        'removed': removed,
    })


@app.get('/api/generated/{name}')
def api_generated(name: str):
    """PNG written by the Stable Diffusion agent."""
    safe = os.path.basename(name)
    path = os.path.join(_vector_dir(), 'generated', safe)
    if not safe or not os.path.isfile(path):
        return JSONResponse({'ok': False, 'error': 'Not found'}, status_code=404)
    return FileResponse(path, media_type='image/png', filename=safe)


def _reload_all_prompts(chat: Chat) -> None:
    renderer = chat.session.renderer
    renderer.prompts.reload()
    renderer.build_prompts()
    ctx = chat.session.context
    ctx.prompts.reload()
    ctx.build_prompts()


@app.get('/api/prompts')
def api_prompts_get(mode: str = 'assistant', kind: str = 'system') -> JSONResponse:
    """The plot system file Spur will send this flavor (overlay if present)."""
    chat = get_chat()
    try:
        slot = chat.session.renderer.prompts.read_plot(mode, kind)
    except ValueError as exc:
        return JSONResponse({'ok': False, 'error': str(exc)}, status_code=400)
    except FileNotFoundError as exc:
        return JSONResponse(
            {'ok': False, 'error': 'Prompt file missing', 'path': str(exc)},
            status_code=404,
        )
    stock = slot['stock']
    path = slot['path']
    return JSONResponse({
        'ok': True,
        'mode': mode,
        'kind': kind,
        'path': os.path.relpath(path, ROOT if not slot['overlaid'] else chat.opts.vector_dir),
        'stock': os.path.relpath(stock, ROOT),
        'overlaid': slot['overlaid'],
        'content': slot['content'],
    })


@app.put('/api/prompts')
async def api_prompts_save(request: Request) -> JSONResponse:
    """Write a system-prompt overlay. Shipped templates are not touched."""
    if _streams > 0:
        return JSONResponse(
            {'ok': False, 'error': 'Wait for the current turn to finish.'},
            status_code=409,
        )
    body = await request.json()
    mode = str(body.get('mode') or '')
    kind = str(body.get('kind') or 'system')
    content = body.get('content')
    if not isinstance(content, str):
        return JSONResponse({'ok': False, 'error': 'Need content.'}, status_code=400)
    if len(content) > 400_000:
        return JSONResponse({'ok': False, 'error': 'Prompt is too large.'}, status_code=400)
    chat = get_chat()
    try:
        path = chat.session.renderer.prompts.write_plot(mode, kind, content)
    except ValueError as exc:
        return JSONResponse({'ok': False, 'error': str(exc)}, status_code=400)
    except RuntimeError as exc:
        return JSONResponse({'ok': False, 'error': str(exc)}, status_code=400)
    _reload_all_prompts(chat)
    return JSONResponse({
        'ok': True,
        'mode': mode,
        'kind': kind,
        'path': os.path.relpath(path, chat.opts.vector_dir),
        'overlaid': True,
        'message': 'Saved. Next turn uses this prompt.',
    })


@app.post('/api/prompts/restore')
async def api_prompts_restore(request: Request) -> JSONResponse:
    """Delete the overlay and return the shipped template."""
    if _streams > 0:
        return JSONResponse(
            {'ok': False, 'error': 'Wait for the current turn to finish.'},
            status_code=409,
        )
    body = await request.json()
    mode = str(body.get('mode') or '')
    kind = str(body.get('kind') or 'system')
    chat = get_chat()
    try:
        slot = chat.session.renderer.prompts.restore_plot(mode, kind)
    except ValueError as exc:
        return JSONResponse({'ok': False, 'error': str(exc)}, status_code=400)
    _reload_all_prompts(chat)
    return JSONResponse({
        'ok': True,
        'mode': mode,
        'kind': kind,
        'path': os.path.relpath(slot['stock'], ROOT),
        'overlaid': False,
        'content': slot['content'],
        'message': 'Restored the original prompt.',
    })


@app.get('/api/character-sheet')
def api_character_sheet_get() -> JSONResponse:
    """The configured character sheet file, if the user supplied one."""
    chat = get_chat()
    path = blank(getattr(chat.opts, 'character_sheet', ''))
    if not path:
        return JSONResponse({
            'ok': False,
            'enabled': False,
            'error': 'No character sheet configured.',
        })
    if not os.path.exists(path):
        return JSONResponse({
            'ok': False,
            'enabled': True,
            'path': path,
            'error': f'Character sheet file not found: {path}',
        })
    try:
        with open(path, 'r', encoding='utf-8') as handle:
            content = handle.read()
    except OSError as exc:
        return JSONResponse({
            'ok': False,
            'enabled': True,
            'path': path,
            'error': str(exc),
        })
    return JSONResponse({'ok': True, 'enabled': True, 'path': path, 'content': content})


@app.put('/api/character-sheet')
async def api_character_sheet_save(request: Request) -> JSONResponse:
    """Overwrite the character sheet file configured for this chat."""
    if _streams > 0:
        return JSONResponse(
            {'ok': False, 'error': 'Wait for the current turn to finish.'},
            status_code=409,
        )
    body = await request.json()
    content = body.get('content')
    if not isinstance(content, str):
        return JSONResponse({'ok': False, 'error': 'Need content.'}, status_code=400)
    if len(content) > 400_000:
        return JSONResponse(
            {'ok': False, 'error': 'Character sheet is too large.'},
            status_code=400,
        )
    chat = get_chat()
    path = blank(getattr(chat.opts, 'character_sheet', ''))
    if not path:
        return JSONResponse(
            {'ok': False, 'error': 'No character sheet configured.'},
            status_code=400,
        )
    try:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w', encoding='utf-8') as handle:
            handle.write(content)
    except OSError as exc:
        return JSONResponse({'ok': False, 'error': str(exc)}, status_code=400)
    return JSONResponse({
        'ok': True,
        'path': path,
        'message': 'Saved. Next turn uses this sheet.',
    })


def _analyze_turn_videos(chat: Chat, documents: dict, records: list[dict],
                         notes: queue.Queue | None) -> None:
    """Blocking full-video analysis for every video referenced this turn.

    Runs before prompt packing: the answering model sees the whole summary
    + transcript timeline, never raw pixels of a file it cannot open.
    """
    def push(msg: str) -> None:
        if notes is not None:
            notes.put(('status', str(msg)))

    vector_dir = _vector_dir()
    analyses = []
    for idx, rec in enumerate(records, start=1):
        video_id = str(rec.get('videoId') or '')
        name = str(rec.get('name') or video_id)
        ext = os.path.splitext(name)[1].lower() or '.mp4'
        if generation_stopped():
            documents['video_error'] = 'Video analysis stopped.'
            return
        try:
            path = video_path(vector_dir, video_id, ext)
        except VideoPipelineError as exc:
            push(f'Video skipped: {exc}')
            documents['video_error'] = str(exc)
            continue
        if not path.is_file():
            push(f'Video file missing: {name}')
            documents['video_error'] = f'Video file missing: {name}'
            continue
        push(f'Analyzing video {idx}/{len(records)}: {name}')
        try:
            analysis = analyze_video(
                path, vector_dir, llm=_vision_llm(chat),
                cfg=_video_config(chat), cancel=generation_stopped,
                progress=push, video_id=video_id, display_name=name,
            )
        except VideoPipelineError as exc:
            if generation_stopped():
                documents['video_error'] = 'Video analysis stopped.'
                return
            push(f'Video analysis failed for {name}: {exc}')
            documents['video_error'] = f'Video analysis failed: {exc}'
            continue
        except Exception as exc:  # pylint: disable=broad-exception-caught
            push(f'Video analysis failed for {name}: {exc}')
            documents['video_error'] = f'Video analysis failed: {exc}'
            continue
        analyses.append(analysis)
        CommonUtils.record_attachment(documents, name, kind='video')
        store = _video_store(chat)
        if store is not None:
            try:
                store.store_analysis(analysis)
            except Exception:  # pylint: disable=broad-exception-caught
                pass  # semantic recall is optional; timeline still injected
    if not analyses:
        return
    documents['video_summaries'] = build_timeline(analyses)
    documents['has_video'] = True
    documents['video_count'] = len(analyses)
    if _vision_llm(chat) is not None:
        images = documents.setdefault('dynamic_images', [])
        for analysis in analyses:
            images.extend(key_frame_data_urls(analysis, vector_dir, count=6))


def _analyze_turn_audios(chat: Chat, documents: dict, records: list[dict],
                         notes: queue.Queue | None) -> None:
    """Blocking audio analysis for every audio reference this turn.

    Mirrors _analyze_turn_videos: runs before prompt packing so the
    answering model reads chunk descriptions, never raw audio bytes it
    cannot open. ``records`` carry audioId (hex upload id) for audio
    attachments; video soundtracks pass their own records with a
    ``path`` already resolved (analysis id is the namespaced v<video_id>).
    """
    def push(msg: str) -> None:
        if notes is not None:
            notes.put(('status', str(msg)))

    vector_dir = _vector_dir()
    analyses = []
    for idx, rec in enumerate(records, start=1):
        audio_id = str(rec.get('audioId') or '')
        name = str(rec.get('name') or audio_id)
        ext = os.path.splitext(str(rec.get('path') or name))[1].lower()
        if generation_stopped():
            documents['audio_error'] = 'Audio analysis stopped.'
            return
        if rec.get('path'):
            path = Path(str(rec['path']))
        else:
            try:
                path = audio_path(vector_dir, audio_id, ext or '.mp3')
            except VideoPipelineError as exc:
                push(f'Audio skipped: {exc}')
                documents['audio_error'] = str(exc)
                continue
        if not path.is_file():
            push(f'Audio file missing: {name}')
            documents['audio_error'] = f'Audio file missing: {name}'
            continue
        push(f'Analyzing audio {idx}/{len(records)}: {name}')
        try:
            analysis = analyze_audio(
                path, vector_dir, llm=_audio_llm(chat),
                cfg=_audio_config(chat), cancel=generation_stopped,
                progress=push, audio_id=audio_id, display_name=name,
            )
        except VideoPipelineError as exc:
            if generation_stopped():
                documents['audio_error'] = 'Audio analysis stopped.'
                return
            if 'No audio stream found' in str(exc):
                # Silent video (or broken file): nothing to describe, not
                # an error the answering model should apologize for.
                push(f'No audio track in {name}; skipping.')
                continue
            push(f'Audio analysis failed for {name}: {exc}')
            documents['audio_error'] = f'Audio analysis failed: {exc}'
            continue
        except Exception as exc:  # pylint: disable=broad-exception-caught
            push(f'Audio analysis failed for {name}: {exc}')
            documents['audio_error'] = f'Audio analysis failed: {exc}'
            continue
        analyses.append(analysis)
        CommonUtils.record_attachment(documents, name, kind='audio')
        store = _audio_store(chat)
        if store is not None:
            try:
                store.store_analysis(analysis)
            except Exception:  # pylint: disable=broad-exception-caught
                pass  # semantic recall is optional; timeline still injected
    if not analyses:
        return
    timeline = build_audio_timeline(analyses)
    existing = str(documents.get('audio_summaries') or '')
    documents['audio_summaries'] = (
        f'{existing}\n\n{timeline}'.strip() if existing else timeline)
    documents['has_audio'] = True
    documents['audio_count'] = (
        int(documents.get('audio_count') or 0) + len(analyses))


def _prepare_chat_documents(chat, body: dict,
                            notes: queue.Queue | None = None,
                            ) -> tuple[dict, list]:
    """Run prepare_turn / no-context and stamp uploads, includes, agent flags."""
    prompt = str(body.get('text') or '')
    parsed = parse_user_input(prompt)
    if body.get('noContext'):
        documents = chat.no_context(parsed.args or parsed.clean_text or prompt)
        documents['no_context'] = True
        documents['in_line_commands'] = 'Meta: [no-context]'
        meta: list = []
    else:
        atts = body.get('attachments') or []
        has_text = any(
            isinstance(a, dict) and a.get('kind') == 'text' for a in atts
        )
        has_image = bool(body.get('images')) or any(
            isinstance(a, dict) and (
                a.get('kind') == 'image'
                or str(a.get('mime') or '').startswith('image/')
            )
            for a in atts
        )
        documents, meta = chat.prepare_turn(
            parsed.args or parsed.clean_text or prompt,
            extras={
                'has_images': has_image,
                'has_files': bool(body.get('files') or has_text or parsed.includes),
                'attached_filenames': CommonUtils.collect_filenames(
                    atts, body.get('files') or [], parsed.includes,
                ),
                **({'regenerate': True} if body.get('regenerate') else {}),
            },
        )
    if body.get('regenerate'):
        documents['regenerate'] = True
    documents = apply_includes(chat, documents, prompt)
    documents = fold_uploads(
        documents,
        body.get('images') or [],
        body.get('files') or [],
        body.get('attachments') or [],
    )
    # Image attachments: stub in gold (pixels stay this-turn for vision).
    for att in body.get('attachments') or []:
        if not isinstance(att, dict):
            continue
        if att.get('kind') == 'image' or str(att.get('mime') or '').startswith('image/'):
            CommonUtils.record_attachment(
                documents, str(att.get('name') or 'image'), kind='image',
            )
    # Video attachments: BLOCKING full-video analysis before answering.
    video_recs = [
        a for a in (body.get('attachments') or [])
        if isinstance(a, dict) and a.get('kind') == 'video'
        and str(a.get('videoId') or '')
    ]
    if video_recs and not documents.get('no_context'):
        _analyze_turn_videos(chat, documents, video_recs, notes)
        # Soundtrack pass: the same file's audio track feeds the audio LLM,
        # so music/vocals/sounds the frame summaries and whisper transcript
        # miss still reach the answering model (music-video case). Analysis
        # id is namespaced v<video_id>; the source is the stored video file.
        if _audio_llm(chat) is not None:
            soundtracks = []
            for rec in video_recs:
                name = str(rec.get('name') or '')
                ext = os.path.splitext(name)[1].lower() or '.mp4'
                try:
                    vpath = video_path(_vector_dir(),
                                       str(rec.get('videoId')), ext)
                except VideoPipelineError:
                    continue
                soundtracks.append({
                    'audioId': f'v{rec.get("videoId")}',
                    'name': f'{name} (soundtrack)',
                    'path': str(vpath),
                })
            if soundtracks:
                _analyze_turn_audios(chat, documents, soundtracks, notes)
    # Audio attachments: same blocking treatment as videos.
    audio_recs = [
        a for a in (body.get('attachments') or [])
        if isinstance(a, dict) and a.get('kind') == 'audio'
        and str(a.get('audioId') or '')
    ]
    if audio_recs and not documents.get('no_context'):
        _analyze_turn_audios(chat, documents, audio_recs, notes)
    if not documents.get('no_context'):
        chat.session.context.ingest_user_attachments(documents, meta)
    if body.get('includeBranch'):
        documents = include_branch(chat, documents, str(body['includeBranch']))
    force_agent = bool(body.get('useAgent')) or parsed.command == 'agent'
    if force_agent and chat.opts.assistant_mode:
        documents['use_agent'] = True
        documents['agent_ran'] = False
        documents['in_line_commands'] = 'Meta: [agent]'
    force_sd = bool(body.get('useSd')) or parsed.command == 'image'
    if force_sd and chat.opts.assistant_mode:
        documents['use_sd'] = True
        documents['sd_ran'] = False
        documents['in_line_commands'] = 'Meta: [image]'
    elif chat.opts.assistant_mode:
        clear_session(str(chat.opts.vector_dir))
    if body.get('illustrateScene') and not chat.opts.assistant_mode:
        documents['illustrate_scene'] = True
        documents['use_sd'] = True
        documents['sd_ran'] = False
        documents['in_line_commands'] = 'Meta: [image]'
    if body.get('rare'):
        documents['system_addendum'] = (
            'Story controls for this turn: ' + ', '.join(body['rare'])
        )
    return documents, meta


def _reset_renderer_think(renderer) -> None:
    """Clear ThinkFeed latches so this turn can reason again."""
    stream_state = getattr(getattr(renderer, 'state', None), 'stream', None)
    if stream_state is None:
        return
    stream_state.never_think = False
    stream_state.shadow_think = False
    stream_state.thinking = False
    if hasattr(stream_state, 'think_ns'):
        stream_state.think_ns = ''


def _iter_sse_chunks(
    renderer, packed, documents: dict, stats: dict,
    route: str = '', context: int = 0, meta=None,
    started=None,
) -> Iterator[bytes]:
    """Yield token/reasoning/status/usage SSE frames for one LLM stream.

    If the model emits <NEED_GOLD:file>, <NEED_SEARCH:query>, or
    <NEED_URL:url>, fetch that gold file / run a live lookup / scrape
    the page and resume in this same turn (assistant mode, capped).

    `started` anchors the TTFT/generation clock at request receipt so the
    persisted metrics match the client's wall-clock definition (send-click
    to first token on screen — RAG, preprocessing, agent search and model
    load all included). Callers that don't pass it keep the old
    stream-relative behavior.

    Mid-turn agent operations (gold fetch / NEED_SEARCH / NEED_URL) pause
    the generation clock: their duration is accumulated in `paused` and
    subtracted from `gen`, so Tok/s measures pure token-streaming time.
    TTFT is unaffected (the agent op runs after the first token) and is
    reported to the client via the `agentTime` field of the usage frame.
    """
    _reset_renderer_think(renderer)
    if started is None:
        started = time.time()
    first = True
    ttft = 0.0
    paused = 0.0  # seconds spent in mid-turn agent ops (excluded from gen)
    tokens = 0
    answer = ''
    reasoning = ''
    model = getattr(renderer.llm, 'model_name', '')
    fetches = 0
    searches = 0
    urls = 0
    recalled: list[str] = []
    searched: list[str] = []
    scraped: list[str] = []
    assistant = bool(getattr(renderer.opts, 'assistant_mode', False))

    def bump(count: int = 1) -> None:
        nonlocal tokens
        tokens += max(1, count)

    while True:
        if generation_stopped():
            break
        parser = ThinkFeed()
        mid_feed = MidTurnFeed()
        marker_feed = EndMarkerFeed()
        last_tag_channel = 'visible'
        _reset_renderer_think(renderer)
        chunks = renderer.stream_response(packed)
        announced_reason = False
        announced_stream = False
        try:
            for chunk in chunks:
                if generation_stopped():
                    break
                if isinstance(chunk, PromptProgress):
                    yield _status_sse(
                        format_prompt_status(chunk.fraction),
                        model or '', route or '', context or 0,
                        recalled,
                    )
                    continue
                if first:
                    ttft = time.time() - started
                    first = False
                visible, thought = parser.feed_chunk(chunk)
                # Null-token reasoners (gpt-oss): first chunks are blank
                # content. Don't yell Streaming until a visible token.
                if (
                    getattr(parser, 'shadow_think', False)
                    and not announced_reason
                    and not announced_stream
                ):
                    announced_reason = True
                    yield _status_sse(
                        'Reasoning…', model or '', route or '', context or 0,
                        recalled,
                    )
                if thought:
                    if not announced_reason and not announced_stream:
                        announced_reason = True
                        yield _status_sse(
                            'Reasoning…', model or '', route or '',
                            context or 0, recalled,
                        )
                    emit_t, hit_t = mid_feed.feed(thought)
                    if emit_t:
                        bump(len(emit_t.split()))
                        reasoning += emit_t
                        yield sse({'type': 'reasoning', 'content': emit_t}).encode()
                    if hit_t:
                        last_tag_channel = 'thought'
                        break
                if visible:
                    if not announced_stream:
                        announced_stream = True
                        yield _status_sse(
                            'Streaming…', model or '', route or '',
                            context or 0, recalled,
                        )
                    emit_v, hit_v = mid_feed.feed(visible)
                    if emit_v:
                        # The marker feed withholds <END_TURN>/<END_BEAT>;
                        # on a full marker the reply is over — stop reading
                        # so post-processing can start.
                        emit_v = marker_feed.feed(emit_v)
                        if emit_v:
                            bump(renderer.response_count(emit_v))
                            answer += emit_v
                            yield sse({'type': 'token', 'content': emit_v}).encode()
                        if marker_feed.hit:
                            break
                    if hit_v:
                        last_tag_channel = 'visible'
                        break
        finally:
            closer = getattr(chunks, 'close', None)
            if callable(closer):
                try:
                    closer()
                except Exception:  # pylint: disable=broad-exception-caught
                    pass
        leftover = mid_feed.flush()
        if leftover and not mid_feed.kind:
            if last_tag_channel == 'thought':
                bump(len(leftover.split()))
                reasoning += leftover
                yield sse({'type': 'reasoning', 'content': leftover}).encode()
            elif not marker_feed.hit:
                emit_v = marker_feed.feed(leftover)
                if emit_v:
                    bump(renderer.response_count(emit_v))
                    answer += emit_v
                    yield sse({'type': 'token', 'content': emit_v}).encode()
        if marker_feed.hit:
            # Reply closed itself: kill the inference, keep the turn.
            stop_inference()
        kind = mid_feed.kind
        value = mid_feed.value
        if generation_stopped() or not kind or not assistant or meta is None:
            break
        if kind == 'gold':
            if fetches >= MAX_GOLD_FETCHES:
                break
            _t0 = time.time()
            ok = renderer.state.context.fetch_gold_file(documents, value)
            paused += time.time() - _t0
            if not ok:
                break
            fetches += 1
            recalled.append(value)
            documents['gold_resume'] = answer
            yield _status_sse(recall_status(recalled), recalled=recalled)
        elif kind == 'search':
            if searches >= MAX_SEARCH_FETCHES:
                break
            _t0 = time.time()
            ok = renderer.run_need_search(documents, value)
            paused += time.time() - _t0
            if not ok:
                break
            searches += 1
            searched.append(value)
            documents['search_resume'] = answer
            yield _status_sse(search_status(searched), recalled=recalled, searched=searched)
        elif kind == 'url':
            if urls >= MAX_URL_FETCHES:
                break
            _t0 = time.time()
            ok = renderer.run_need_url(documents, value)
            paused += time.time() - _t0
            if not ok:
                break
            urls += 1
            scraped.append(value)
            documents['url_resume'] = answer
            yield _status_sse(
                url_status(scraped), recalled=recalled, searched=searched,
                scraped=scraped,
            )
        else:
            break
        yield b':\n\n'
        packed = renderer.get_messages(meta, documents)
        model = getattr(renderer.llm, 'model_name', '') or model
        context = renderer.packed_prompt_tokens(packed)
        documents['prompt_tokens'] = context
        # NOTE: `first` stays False across resumes — ttft must remain the
        # first-token-of-turn value (tokens were already on screen before
        # the agent op ran), not time-to-first-token of the last segment.
        yield _status_sse(
            format_prompt_status(0), model or '', route or '', context or 0,
            recalled,
        )
        yield b':\n\n'

    # Budget exhausted (finish_reason 'length' — reasoning tokens count
    # toward it): tell the UI. Never folded into `answer`, so the notice
    # can't reach chat_history / RAG / persist_turn.
    if getattr(renderer, 'last_finish_reason', '') == 'length':
        role = renderer.orchestrator.name_of(renderer.llm) or ''
        yield sse({
            'type': 'notice',
            'message': (
                '⚠️ Reply hit the completion-token cap '
                f'({Orchestration.completion_budget(renderer.opts, role)} '
                'tokens) — it may be truncated. Raise story_completion_cap '
                'in .chat.yaml for longer replies.'
            ),
        }).encode()

    gen = time.time() - started - paused
    stats.update({
        'answer': answer,
        'reasoning': reasoning,
        'model': model,
        'tokens': tokens,
        'ttft': ttft,
        'gen': gen,
        'finish_reason': getattr(renderer, 'last_finish_reason', ''),
        'recalled': list(recalled),
        'searched': list(searched),
        'scraped': list(scraped),
    })
    yield sse({
        'type': 'usage',
        'model': model,
        'promptTokens': documents.get('prompt_tokens', 0),
        'completionTokens': tokens,
        'tokenSavings': int(documents.get('token_savings') or 0),
        'ttft': ttft,
        'agentTime': paused,
    }).encode()


@app.post('/api/chat')
async def api_chat(request: Request) -> StreamingResponse:
    """SSE chat turn: RAG, optional agent search, then token stream."""
    body = await request.json()
    chat = get_chat()
    renderer = chat.session.renderer

    async def generate() -> AsyncIterator[bytes]:
        """Yield SSE frames for this request body."""
        # TTFT anchor: request receipt (user hit send). Everything before the
        # first token — RAG, preprocessing, agent search, packing, model load —
        # counts toward TTFT, matching the client's measurement in use-send.ts.
        req_started = time.time()
        global _streams
        begin_generation()
        with _stream_lock:
            _streams += 1
        notes: queue.Queue[tuple[str, Any]] = queue.Queue()
        renderer.status_hook = lambda msg: notes.put(('status', msg))
        renderer.image_hook = lambda rec: notes.put(('image', rec))
        try:
            _sync_chat_object(chat)
            regenerate = bool(body.get('regenerate'))
            if regenerate:
                pop_last_assistant(chat)
            yield sse({
                'type': 'status',
                'message': 'RAG Processing…',
            }).encode()
            # Prepare runs in a thread; drain its status notes while it
            # works so video analysis progress reaches the UI live.
            prepare_task = asyncio.create_task(asyncio.to_thread(
                _prepare_chat_documents, chat, body, notes,
            ))
            while not prepare_task.done():
                try:
                    kind, payload = notes.get_nowait()
                except queue.Empty:
                    await asyncio.sleep(0.05)
                    continue
                yield _hook_sse(kind, payload)
            documents, meta = await prepare_task
            while True:
                try:
                    kind, payload = notes.get_nowait()
                except queue.Empty:
                    break
                yield _hook_sse(kind, payload)
            if regenerate:
                documents['regenerate'] = True
            rag_ids = _rag_ids_for_turn(documents, body)
            if rag_ids:
                yield sse({'type': 'rag', 'ids': rag_ids}).encode()
            yield sse({
                'type': 'documents',
                'documents': list_attachments(_vector_dir()),
            }).encode()

            def _pack():
                renderer.set_llm(meta, documents)
                packed_local = renderer.get_messages(meta, documents)
                renderer.set_llm(meta, documents)
                return packed_local

            pack_task = asyncio.create_task(asyncio.to_thread(_pack))
            while not pack_task.done():
                try:
                    kind, payload = notes.get_nowait()
                except queue.Empty:
                    await asyncio.sleep(0.05)
                    continue
                yield _hook_sse(kind, payload)
            packed = await pack_task
            while True:
                try:
                    kind, payload = notes.get_nowait()
                except queue.Empty:
                    break
                yield _hook_sse(kind, payload)

            if documents.get('sd_ran') and not packed:
                persist_turn(
                    renderer,
                    documents,
                    '',
                    attachments=body.get('attachments') or None,
                    regenerate=regenerate,
                    rag_ids=rag_ids,
                )
                yield sse({'type': 'done'}).encode()
                return

            model = getattr(renderer.llm, 'model_name', '') or ''
            route = (renderer.orchestrator.name_of(renderer.llm)
                     or renderer.orchestrator.get_route_name(meta, documents))
            context = int(documents.get('prompt_tokens') or 0)
            if not context:
                context = renderer.packed_prompt_tokens(packed)
                documents['prompt_tokens'] = context
            yield sse({
                'type': 'status',
                'message': format_prompt_status(0),
                'model': model,
                'route': route,
                'context': context,
            }).encode()
            await asyncio.sleep(0.05)
            stats: dict = {}
            async for frame in _aiter_sync(lambda: _iter_sse_chunks(
                renderer, packed, documents, stats,
                route=route, context=context, meta=meta,
                started=req_started,
            ), request):
                yield frame
            if ((stats.get('answer') or stats.get('reasoning')
                    or documents.get('generated_images'))
                    and not documents.get('no_context')):
                recalled = list(stats.get('recalled') or [])
                searched = list(stats.get('searched') or [])
                scraped = list(stats.get('scraped') or [])
                rag_ids = _rag_ids_for_turn(documents, body, recalled)
                if rag_ids:
                    yield sse({'type': 'rag', 'ids': rag_ids}).encode()
                persist_turn(
                    renderer,
                    documents,
                    stats.get('answer', ''),
                    stats.get('reasoning', ''),
                    metrics={
                        'model': stats.get('model', ''),
                        'tokenCount': stats.get('tokens', 0),
                        'generationTime': stats.get('gen', 0.0),
                        'promptTokens': documents.get('prompt_tokens', 0),
                        'tokenSavings': int(documents.get('token_savings') or 0),
                        'ttft': stats.get('ttft', 0.0),
                    },
                    attachments=body.get('attachments') or None,
                    regenerate=regenerate,
                    rag_ids=rag_ids,
                    recalled=recalled,
                    searched=searched,
                    scraped=scraped,
                )
            yield sse({'type': 'done'}).encode()
        except Exception as exc:  # pylint: disable=broad-exception-caught
            yield sse({'type': 'error', 'error': str(exc)}).encode()
        finally:
            abort_generation()
            renderer.status_hook = None
            renderer.image_hook = None
            with _stream_lock:
                _streams -= 1
    return StreamingResponse(
        generate(),
        media_type='text/event-stream',
        headers={
            'Cache-Control': 'no-cache, no-transform',
            'Connection': 'keep-alive',
            'X-Accel-Buffering': 'no',
        },
    )




@app.post('/api/stop')
def api_stop() -> JSONResponse:
    """Abort the in-flight OpenAI ``/v1/chat/completions`` HTTP stream."""
    abort_generation()
    return JSONResponse({'ok': True, 'message': 'Stopping.'})


@app.get('/api/health')
def health() -> JSONResponse:
    """Liveness probe for Spur."""
    return JSONResponse({'ok': True, 'backend': 'chat.py'})


@app.get('/api/settings')
def api_settings_get() -> dict[str, Any]:
    """Current ``.chat.yaml`` values plus what Chat is actually running."""
    file_values, _text = load_settings_file(YAML_PATH)
    try:
        opts = _chat.opts if _chat is not None else ChatOptions.from_yaml(ROOT)
        effective = _opts_snapshot(opts)
    except Exception as exc:  # pylint: disable=broad-exception-caught
        effective = dict(file_values)
        return {
            'ok': False,
            'error': str(exc),
            'path': str(YAML_PATH),
            'values': file_values,
            'effective': effective,
            'busy': _streams > 0,
        }
    return {
        'ok': True,
        'path': str(YAML_PATH),
        'values': file_values,
        'effective': effective,
        'busy': _streams > 0,
    }


@app.post('/api/settings')
async def api_settings_save(request: Request) -> JSONResponse:
    """Write ``.chat.yaml`` and rebuild Chat so the next turn uses the new models."""
    if _streams > 0:
        return JSONResponse(
            {'ok': False, 'error': 'Wait for the current turn to finish.'},
            status_code=409,
        )
    body = await request.json()
    incoming = body.get('values') if isinstance(body.get('values'), dict) else body
    values = {key: blank(incoming.get(key)) for key in ALL_KEYS if key != 'model_server'}
    values['api_key'] = values.get('api_key') or 'none'
    if incoming.get('llm_server') is None and incoming.get('model_server'):
        values['llm_server'] = blank(incoming.get('model_server'))
    missing = [
        key for key in ('llm_server', 'model', 'pre_llm', 'embedding_llm')
        if not values.get(key)
    ]
    if missing:
        return JSONResponse(
            {
                'ok': False,
                'error': 'Need server + generator + pre-conditioner + embeddings.',
                'missing': missing,
            },
            status_code=400,
        )
    try:
        save_settings_file(YAML_PATH, values)
        _rebuild_chat_from_yaml()
    except Exception as exc:  # pylint: disable=broad-exception-caught
        return JSONResponse({'ok': False, 'error': str(exc)}, status_code=400)
    opts = _chat.opts if _chat is not None else ChatOptions.from_yaml(ROOT)
    return JSONResponse({
        'ok': True,
        'path': str(YAML_PATH),
        'values': load_settings_file(YAML_PATH)[0],
        'effective': _opts_snapshot(opts),
        'message': 'Saved. Next turn uses these models.',
    })


@app.post('/api/settings/ping')
async def api_settings_ping(request: Request) -> JSONResponse:
    """List models on an OpenAI-compatible server (LM Studio / Ollama)."""
    body = await request.json()
    host = blank(body.get('host') or body.get('llm_server') or body.get('sd_server'))
    api_key = blank(body.get('api_key')) or 'none'
    if body.get('kind') == 'sd':
        result = ping_sd(host)
    else:
        result = list_models(host, api_key)
    return JSONResponse(result, status_code=200 if result.get('ok') else 502)


STATIC = os.environ.get('SPUR_STATIC') or ''
_UI_MOUNTED = False


def ui_root() -> str:
    """Folder with index.html (built SPA). Empty string if none."""
    env = os.environ.get('SPUR_STATIC') or ''
    if env and os.path.isfile(os.path.join(env, 'index.html')):
        return env
    for candidate in (
        os.path.join(ROOT, 'spur', 'dist', 'client'),
        os.path.join(ROOT, 'spur', 'dist'),
        os.path.join(ROOT, 'spur-ui'),
        os.path.join(ROOT, 'spur', '.output', 'public'),
    ):
        if os.path.isfile(os.path.join(candidate, 'index.html')):
            return candidate
    return ''


def mount_ui(root: str | None = None) -> None:
    """Serve the built SPA from the same origin as /api (idempotent)."""
    global _UI_MOUNTED, STATIC
    if _UI_MOUNTED:
        return
    folder = root or ui_root()
    if not folder or not os.path.isdir(folder):
        return
    STATIC = folder
    app.mount('/', StaticFiles(directory=folder, html=True), name='ui')
    _UI_MOUNTED = True


if os.environ.get('SPUR_NO_MOUNT') != '1':
    mount_ui()


if __name__ == '__main__':
    import uvicorn

    uvicorn.run(app, host='127.0.0.1', port=8765)
