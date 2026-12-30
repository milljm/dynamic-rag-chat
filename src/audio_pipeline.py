"""Audio attachment pipeline.

ffprobe metadata, ffmpeg mono-WAV extraction (works on audio files AND video
soundtracks), fixed-length chunking, and audio-LLM per-chunk descriptions.
Everything here runs at SEND time; attaching an audio file only stores bytes.

The chunker mirrors Qwen2-Audio's native 30-second Whisper-encoder window:
``chunk_seconds`` defaults to 30 and is clamped to [5, 30] — longer chunks are
silently truncated by the encoder family, shorter ones starve the model of
context. Chunks travel to the model as OpenAI ``input_audio`` content parts
(base64 16 kHz mono WAV), so any OpenAI-compatible server that implements the
standard audio part works (vLLM, llama.cpp, MLX-Edge, ...).
"""
from __future__ import annotations

import base64
import json
import math
import os
import re
import shutil
import subprocess
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

from langchain_core.messages import HumanMessage

try:
    from .video_pipeline import VideoPipelineError, _run_ffmpeg, video_binaries
except ImportError:  # flat sys.path layouts (direct test runs)
    from video_pipeline import VideoPipelineError, _run_ffmpeg, video_binaries

# Same failure family as the video pipeline; aliased for audio call sites.
AudioPipelineError = VideoPipelineError

AUDIO_EXTS = ('.mp3', '.wav', '.flac', '.ogg', '.m4a', '.aac', '.opus')
AUDIO_MIMES = {
    '.mp3': 'audio/mpeg', '.wav': 'audio/x-wav', '.flac': 'audio/flac',
    '.ogg': 'audio/ogg', '.m4a': 'audio/mp4', '.aac': 'audio/aac',
    '.opus': 'audio/opus',
}

# Chunking defaults; overridden by .chat.yaml ``audio:`` keys.
DEFAULT_CHUNK_SECONDS = 30.0
CHUNK_MIN_SECONDS = 5.0
CHUNK_MAX_SECONDS = 30.0
DEFAULT_MAX_CHUNKS = 24
DEFAULT_SAMPLE_RATE = 16000

# Bump when extraction semantics change so cached analyses re-run.
ANALYSIS_VERSION = 1

_ANALYSIS_NAME = 'analysis.json'


def _fmt_ts(seconds: float) -> str:
    """``m:ss`` (or ``h:mm:ss``) for prompts and timelines."""
    seconds = max(0.0, float(seconds))
    minutes, secs = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f'{hours}:{minutes:02d}:{secs:02d}'
    return f'{minutes}:{secs:02d}'


@dataclass
class AudioConfig:
    """Chunking knobs (one struct, easy to fingerprint)."""

    chunk_seconds: float = DEFAULT_CHUNK_SECONDS
    max_chunks: int = DEFAULT_MAX_CHUNKS
    sample_rate: int = DEFAULT_SAMPLE_RATE

    def resolve(self) -> None:
        """Clamp chunk_seconds to the encoder-safe window; idempotent.

        Above CHUNK_MAX_SECONDS the Whisper-encoder audio towers truncate
        input silently; below ~5s a chunk rarely carries enough context for
        a coherent description. Call after every config change.
        """
        self.chunk_seconds = min(
            CHUNK_MAX_SECONDS,
            max(CHUNK_MIN_SECONDS, float(self.chunk_seconds)),
        )
        self.max_chunks = max(1, int(self.max_chunks))
        self.sample_rate = max(8000, int(self.sample_rate))

    @classmethod
    def from_mapping(cls, raw: dict | None) -> 'AudioConfig':
        """Yaml/args mapping -> validated config; bad values keep defaults."""
        raw = raw or {}
        cfg = cls()
        for key in ('chunk_seconds', 'max_chunks', 'sample_rate'):
            if key not in raw or raw[key] is None:
                continue
            want = type(getattr(cfg, key))
            try:
                value = want(raw[key])
            except (TypeError, ValueError):
                continue
            setattr(cfg, key, value)
        cfg.resolve()
        return cfg

    def fingerprint(self) -> str:
        """JSON of the fields that change analysis output (cache key)."""
        return json.dumps({
            'analysis_version': ANALYSIS_VERSION,
            'chunk_seconds': self.chunk_seconds,
            'max_chunks': self.max_chunks,
            'sample_rate': self.sample_rate,
        }, sort_keys=True)


@dataclass
class AudioMeta:
    """ffprobe facts for one stored audio file."""

    path: str
    name: str
    size: int
    duration: float
    sample_rate: int
    channels: int
    codec: str


@dataclass
class Segment:
    """Timeline entry: one chunk description, in seconds."""

    start: float
    end: float
    text: str
    kind: str = 'summary'  # summary | overview

    @property
    def frame_files(self) -> list[str]:
        """Video-store compatibility shim; audio keeps no frames."""
        return []


@dataclass
class AudioAnalysis:
    """Everything one audio file contributed: metadata, timeline, overview."""

    audio_id: str
    name: str
    size: int
    duration: float
    sample_rate: int
    channels: int
    codec: str
    config: str            # AudioConfig.fingerprint() the analysis was made with
    segments: list[Segment] = field(default_factory=list)
    overview: str = ''

    def has_content(self) -> bool:
        """True when the analysis produced anything prompt-worthy."""
        return bool(self.segments or self.overview)


def probe_audio(path: str | Path) -> AudioMeta:
    """ffprobe -show_format -show_streams -> AudioMeta (audio stream only)."""
    _, ffprobe = video_binaries()
    path = str(path)
    if not os.path.isfile(path):
        raise AudioPipelineError(f'Audio file missing: {path}')
    cmd = [ffprobe, '-v', 'error', '-print_format', 'json',
           '-show_format', '-show_streams', path]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=60, check=False)
    except subprocess.TimeoutExpired as exc:
        raise AudioPipelineError('ffprobe timed out') from exc
    if proc.returncode != 0:
        raise AudioPipelineError(
            f'ffprobe failed: {proc.stderr.decode("utf-8", "replace")[:300]}')
    try:
        data = json.loads(proc.stdout.decode('utf-8', 'replace'))
    except json.JSONDecodeError as exc:
        raise AudioPipelineError('ffprobe returned unreadable JSON') from exc
    fmt = data.get('format') or {}
    streams = data.get('streams') or []
    audio = next((s for s in streams if s.get('codec_type') == 'audio'), None)
    if not audio:
        raise AudioPipelineError('No audio stream found')
    try:
        duration = float(fmt.get('duration') or audio.get('duration') or 0.0)
    except (TypeError, ValueError):
        duration = 0.0
    try:
        rate = int(str(audio.get('sample_rate') or DEFAULT_SAMPLE_RATE))
    except (TypeError, ValueError):
        rate = DEFAULT_SAMPLE_RATE
    return AudioMeta(
        path=path,
        name=os.path.basename(path),
        size=int(fmt.get('size') or os.path.getsize(path)),
        duration=duration,
        sample_rate=rate,
        channels=int(audio.get('channels') or 0),
        codec=str(audio.get('codec_name') or ''),
    )


def extract_mono_wav(path: str | Path, out_path: str | Path,
                     sample_rate: int = DEFAULT_SAMPLE_RATE) -> Path:
    """Decode any audio/video container to 16-bit mono WAV at ``sample_rate``.

    ``-vn`` drops the video track, so this doubles as the music-video
    soundtrack extractor. Output bytes stay small: 30 s at 16 kHz mono is
    ~1 MB (~1.3 MB base64 on the wire).
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ['ffmpeg', '-i', str(path), '-vn', '-ac', '1', '-ar',
           str(sample_rate), '-acodec', 'pcm_s16le', '-y', str(out_path)]
    _run_ffmpeg(cmd, timeout=300)
    if not out_path.is_file():
        raise AudioPipelineError('Mono WAV extraction produced no file')
    return out_path


def split_chunks(wav_path: str | Path, out_dir: str | Path,
                 chunk_seconds: float, duration: float) -> list[Segment]:
    """Cut the mono WAV into fixed windows; returns their real spans.

    The last chunk is short when the track is not an exact multiple; spans
    are computed arithmetically because PCM segment cuts are exact.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob('chunk_*.wav'):
        try:
            old.unlink()
        except OSError:
            pass
    # The 5-30s quality window is AudioConfig.resolve()'s job (config level);
    # this function honors its caller. Floor guards degenerate input only.
    step = max(0.5, float(chunk_seconds))
    count = max(1, int(math.ceil((duration or 0.0) / step)))
    if count <= 1:
        # Whole track in one file: no segment pass needed.
        target = out_dir / 'chunk_00000.wav'
        if Path(wav_path).resolve() != target.resolve():
            shutil.copyfile(wav_path, target)
        end = duration or 0.0
        return [Segment(start=0.0, end=end, text='', kind='summary')]
    pattern = str(out_dir / 'chunk_%05d.wav')
    _run_ffmpeg(['ffmpeg', '-i', str(wav_path), '-f', 'segment',
                 '-segment_time', f'{step:g}', '-c', 'copy', '-y', pattern],
                timeout=300)
    produced = sorted(out_dir.glob('chunk_*.wav'))
    out: list[Segment] = []
    for i, _fpath in enumerate(produced):  # glob order == chunk order
        start = i * step
        end = min(start + step, duration) if duration > 0 else start + step
        out.append(Segment(start=round(start, 3), end=round(end, 3),
                           text='', kind='summary'))
    return out


_SUMMARY_INSTRUCTION = (
    'You are describing one chronological segment of an audio track. '
    'Describe what is heard in 2-4 sentences: music (genre, instruments, '
    'tempo, mood, production), singing or speech (summarize or quote short '
    'lyric fragments verbatim when present), and any notable sounds. '
    'Plain prose only.'
)


def _chunk_part(b64: str) -> dict:
    """OpenAI-standard audio content part (passed through by ChatOpenAI)."""
    return {'type': 'input_audio', 'input_audio': {'data': b64,
                                                   'format': 'wav'}}


def summarize_chunks(name: str, chunks: list[Segment], llm,
                     wav_dir: str | Path, cfg: AudioConfig | None = None,
                     cancel: callable | None = None,
                     progress: callable | None = None) -> list[Segment]:
    """One audio-LLM call per chunk; fills Segment.text in place."""
    cfg = cfg or AudioConfig()
    wav_dir = Path(wav_dir)
    total = len(chunks)
    out: list[Segment] = []
    for idx, chunk in enumerate(chunks):
        if cancel and cancel():
            raise AudioPipelineError('Cancelled')
        wav = wav_dir / f'chunk_{idx:05d}.wav'
        if not wav.is_file():
            continue
        if progress:
            progress(f'Describing audio: segment {idx + 1}/{total}…')
        blob = base64.b64encode(wav.read_bytes()).decode('ascii')
        content: list[dict] = [{'type': 'text', 'text': _SUMMARY_INSTRUCTION},
                               _chunk_part(blob)]
        content.append({'type': 'text', 'text':
                        f'Audio "{name}", segment covering '
                        f'{_fmt_ts(chunk.start)}-{_fmt_ts(chunk.end)} '
                        f'({idx + 1} of {total}).'})
        try:
            reply = llm.invoke([HumanMessage(content=content)])
            text = str(getattr(reply, 'content', '') or '').strip()
        except Exception as exc:  # pylint: disable=broad-exception-caught
            if cancel and cancel():
                raise AudioPipelineError('Cancelled') from exc
            text = f'(audio summary failed: {exc})'
        if text:
            chunk.text = text
            out.append(chunk)
    return out


def make_overview(name: str, segments: list[Segment], llm,
                  cancel: callable | None = None) -> str:
    """One text call folding chunk descriptions into a whole-track overview."""
    if not llm:
        return ''
    if cancel and cancel():
        raise AudioPipelineError('Cancelled')
    body = '\n'.join(f'[{_fmt_ts(s.start)}-{_fmt_ts(s.end)}] {s.text}'
                     for s in segments if s.kind == 'summary' and s.text)
    if not body.strip():
        return ''
    prompt = (f'Write a 2-3 sentence overview of the audio track "{name}" '
              f'from these chronological section notes. Plain prose only.'
              f'\n\n{body}')
    try:
        reply = llm.invoke([HumanMessage(content=prompt)])
        return str(getattr(reply, 'content', '') or '').strip()
    except Exception:  # pylint: disable=broad-exception-caught
        return ''


def build_audio_timeline(analyses: list['AudioAnalysis'],
                         budget_chars: int = 40_000) -> str:
    """Chronological chunk-description block for the prompt (budget-clipped).

    Later analyses keep their tail when clipping — matching the video
    timeline, since the attachment the user just dropped is the focus.
    """
    blocks: list[str] = []
    for analysis in analyses:
        if not analysis.has_content():
            continue
        lines = [f'AUDIO: {analysis.name} '
                 f'({_fmt_ts(analysis.duration)}, {analysis.codec or "audio"})']
        if analysis.overview:
            lines.append(f'OVERVIEW: {analysis.overview}')
        events = sorted((s for s in analysis.segments if s.text),
                        key=lambda s: (s.start, s.kind))
        for seg in events:
            tag = 'overview' if seg.kind == 'overview' else 'audio'
            lines.append(f'[{_fmt_ts(seg.start)}-{_fmt_ts(seg.end)}] '
                         f'({tag}) {seg.text}')
        blocks.append('\n'.join(lines))
    blob = '\n\n'.join(blocks)
    if len(blob) <= budget_chars:
        return blob
    lines = blob.split('\n')
    while lines and len('\n'.join(lines)) > budget_chars:
        lines.pop(0)
    return '\n'.join(lines)


# ------------------------------- orchestration -----------------------------

def analysis_dir(vector_dir: str, audio_id: str) -> Path:
    """vector_dir/uploads/audios/<id>/ — chunks + analysis.json live here."""
    return Path(vector_dir) / 'uploads' / 'audios' / audio_id


def audio_path(vector_dir: str, audio_id: str, ext: str) -> Path:
    """Stored audio path; id must be hex, ext must be a known audio type.

    Video soundtracks never come through here: ``analyze_audio`` receives
    the video's own path directly, while their cache/store id is the
    namespaced ``v<video_id>`` chosen by the caller.
    """
    safe = audio_id if re.fullmatch(r'[0-9a-f]{8,64}', audio_id or '') else ''
    if not safe:
        raise AudioPipelineError('Invalid audio id')
    if ext not in AUDIO_MIMES:
        raise AudioPipelineError(f'Unsupported audio extension: {ext}')
    return Path(vector_dir) / 'uploads' / 'audios' / f'{safe}{ext}'


def load_analysis(vector_dir: str, audio_id: str, name: str, size: int,
                  cfg: AudioConfig) -> AudioAnalysis | None:
    """Cached analysis iff name/size/config fingerprint all match."""
    cache = analysis_dir(vector_dir, audio_id) / _ANALYSIS_NAME
    if not cache.is_file():
        return None
    try:
        raw = json.loads(cache.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        return None
    if (raw.get('name') != name or raw.get('size') != size
            or raw.get('config') != cfg.fingerprint()):
        return None
    try:
        segments = [Segment(**seg) for seg in raw.get('segments', [])]
        return AudioAnalysis(
            audio_id=raw.get('audio_id') or audio_id,
            name=raw.get('name') or name,
            size=int(raw.get('size') or size),
            duration=float(raw.get('duration') or 0.0),
            sample_rate=int(raw.get('sample_rate') or cfg.sample_rate),
            channels=int(raw.get('channels') or 0),
            codec=str(raw.get('codec') or ''),
            config=raw.get('config') or cfg.fingerprint(),
            segments=segments,
            overview=str(raw.get('overview') or ''),
        )
    except (TypeError, ValueError, KeyError):
        return None


def save_analysis(vector_dir: str, analysis: AudioAnalysis) -> None:
    """Persist analysis.json next to the chunks (cache for re-asks)."""
    out = analysis_dir(vector_dir, analysis.audio_id)
    out.mkdir(parents=True, exist_ok=True)
    payload = asdict(analysis)
    (out / _ANALYSIS_NAME).write_text(
        json.dumps(payload, ensure_ascii=False), encoding='utf-8')


def _spread(chunks: list[Segment], max_chunks: int) -> list[Segment]:
    """Evenly sample ``max_chunks`` spans across the WHOLE track.

    Both endpoints are always kept (intro establishes the track, outro
    closes it): the stride maps i -> i*(n-1)/(m-1), so 10 chunks sampled
    to 4 pick indices 0, 3, 6, 9.
    """
    if len(chunks) <= max_chunks:
        return chunks
    if max_chunks <= 1:
        return chunks[:1]
    stride = (len(chunks) - 1) / (max_chunks - 1)
    return [chunks[round(i * stride)] for i in range(max_chunks)]


def analyze_audio(path: str | Path, vector_dir: str, *, llm=None,
                  cfg: AudioConfig | None = None, cancel: callable | None = None,
                  progress: callable | None = None,
                  audio_id: str | None = None,
                  display_name: str | None = None) -> AudioAnalysis:
    """Full blocking pipeline: probe -> mono wav -> chunks -> descriptions.

    ``display_name`` is the user-facing original filename (stored files are
    named ``<audio_id>.<ext>``). Returns the cached analysis when
    name/size/config are unchanged, so re-asks and regenerates skip
    straight to the prompt.
    """
    cfg = cfg or AudioConfig()
    meta = probe_audio(path)
    audio_id = audio_id or uuid.uuid4().hex
    size = int(meta.size)
    name = display_name or meta.name

    cached = load_analysis(vector_dir, audio_id, name, size, cfg)
    if cached is not None:
        if progress:
            progress(f'Audio analysis cached: {name}')
        return cached

    if progress:
        progress(f'Analyzing audio: {name}')
    work = analysis_dir(vector_dir, audio_id)
    work.mkdir(parents=True, exist_ok=True)
    mono = extract_mono_wav(path, work / 'mono.wav', cfg.sample_rate)
    if cancel and cancel():
        raise AudioPipelineError('Cancelled')
    all_chunks = split_chunks(mono, work, cfg.chunk_seconds, meta.duration)
    if progress and len(all_chunks) > cfg.max_chunks:
        progress(f'Audio is long: sampling {cfg.max_chunks} of '
                 f'{len(all_chunks)} segments evenly.')
    chunks = _spread(all_chunks, cfg.max_chunks)
    described: list[Segment] = []
    if llm is not None and chunks:
        described = summarize_chunks(name, chunks, llm, work, cfg=cfg,
                                     cancel=cancel, progress=progress)
    analysis = AudioAnalysis(
        audio_id=audio_id, name=name, size=size, duration=meta.duration,
        sample_rate=cfg.sample_rate, channels=meta.channels,
        codec=meta.codec, config=cfg.fingerprint(), segments=described,
        overview=make_overview(name, described, llm, cancel=cancel)
        if llm else '',
    )
    save_analysis(vector_dir, analysis)
    return analysis
