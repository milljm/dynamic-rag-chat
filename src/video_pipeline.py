"""Video attachment pipeline.

ffprobe metadata, ffmpeg frame sampling (time-bucket / every-Nth-frame /
scene-detect), faster-whisper transcript, and vision-LLM batch summaries.
Everything here runs at SEND time; attaching a video only stores bytes.
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import threading
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

from langchain_core.messages import HumanMessage

try:
    from .sd_client import vision_thumb_data_url
except ImportError:  # flat sys.path layouts (direct test runs)
    from sd_client import vision_thumb_data_url  # type: ignore

VIDEO_EXTS = ('.mp4', '.mov', '.webm')
VIDEO_MIMES = {'.mp4': 'video/mp4', '.mov': 'video/quicktime', '.webm': 'video/webm'}

# Sampling defaults; overridden by .chat.yaml ``video:`` keys.
DEFAULT_MODE = 'time'
DEFAULT_EVERY_N_SECONDS = 5.0
DEFAULT_MAX_FRAMES = 120
DEFAULT_FRAME_HEIGHT = 448
DEFAULT_BATCH_FRAMES = 10
DEFAULT_SCENE_THRESHOLD = 0.3
DEFAULT_WHISPER_MODEL = 'base.en'
MODES = ('time', 'nth', 'scene')

# Bump when extraction semantics change so cached analyses re-run.
# v2: fps filter fixed to 1/interval (was fps=interval — first-N-seconds bug).
SAMPLER_VERSION = 2

# Target seconds of video covered by ONE timeline entry (one vision summary
# line). time mode derives batch_frames from the sampling interval so the
# timeline the answering model reads stays fine-grained: at 1s sampling a
# batch holds ~3 frames (~3s span) instead of 10 frames (~10s of lost nuance).
TIMELINE_SPAN_SECONDS = 3.0

# ``[Parsed_showinfo_2 @ 0x...] n:   0 pts_time:1.24`` for every output frame.
_SHOWINFO_PTS = re.compile(r'pts_time:([0-9]+\.?[0-9]*)')
_ANALYSIS_NAME = 'analysis.json'


class VideoPipelineError(RuntimeError):
    """Raised for missing binaries, probe failures, or bad config."""


@dataclass
class VideoConfig:
    """Sampling + transcription knobs (one struct, easy to fingerprint)."""
    mode: str = DEFAULT_MODE
    every_n_seconds: float = DEFAULT_EVERY_N_SECONDS
    max_frames: int = DEFAULT_MAX_FRAMES
    frame_height: int = DEFAULT_FRAME_HEIGHT
    batch_frames: int = DEFAULT_BATCH_FRAMES
    scene_threshold: float = DEFAULT_SCENE_THRESHOLD
    whisper_model: str = DEFAULT_WHISPER_MODEL
    transcribe: bool = True
    # True when yaml/args pinned batch_frames; disables span derivation.
    batch_frames_set: bool = False

    def resolve(self) -> None:
        """Derive effective batch size for time mode when not pinned.

        The sampling slider controls frames per second; the timeline the
        answering model reads should keep a roughly constant SPAN per entry
        (~TIMELINE_SPAN_SECONDS). Denser sampling then yields finer timeline
        granularity instead of longer batch spans. Only time mode derives —
        nth/scene frames have irregular spacing. Call after every_n_seconds
        is final (yaml load AND slider override); safe to call repeatedly.
        """
        if self.mode == 'time' and not self.batch_frames_set:
            self.batch_frames = max(1, round(TIMELINE_SPAN_SECONDS
                                             / max(0.5, self.every_n_seconds)))

    @classmethod
    def from_mapping(cls, raw: dict | None) -> 'VideoConfig':
        """Yaml/args mapping -> validated config; bad values keep defaults."""
        raw = raw or {}
        cfg = cls()
        for key in ('mode', 'every_n_seconds', 'max_frames', 'frame_height',
                    'batch_frames', 'scene_threshold', 'whisper_model',
                    'transcribe'):
            if key not in raw or raw[key] is None:
                continue
            want = type(getattr(cfg, key))
            try:
                value = want(raw[key])
            except (TypeError, ValueError):
                continue
            setattr(cfg, key, value)
        if cfg.mode not in MODES:
            cfg.mode = DEFAULT_MODE
        cfg.every_n_seconds = max(0.5, float(cfg.every_n_seconds))
        cfg.max_frames = max(1, int(cfg.max_frames))
        cfg.frame_height = max(112, int(cfg.frame_height))
        cfg.batch_frames_set = raw.get('batch_frames') is not None
        if cfg.batch_frames_set:
            cfg.batch_frames = max(1, int(cfg.batch_frames))
        cfg.scene_threshold = min(1.0, max(0.01, float(cfg.scene_threshold)))
        cfg.resolve()
        return cfg

    def fingerprint(self) -> str:
        """JSON of the fields that change analysis output (cache key)."""
        return json.dumps({
            'sampler_version': SAMPLER_VERSION,
            'mode': self.mode,
            'every_n_seconds': self.every_n_seconds,
            'max_frames': self.max_frames,
            'frame_height': self.frame_height,
            'batch_frames': self.batch_frames,
            'scene_threshold': self.scene_threshold,
            'whisper_model': self.whisper_model if self.transcribe else '',
        }, sort_keys=True)


@dataclass
class VideoMeta:
    """ffprobe facts for one stored video."""

    path: str
    name: str
    size: int
    duration: float
    fps: float
    width: int
    height: int
    codec: str


@dataclass
class Frame:
    """One extracted frame: output order, source timestamp, file path."""

    index: int
    timestamp: float
    path: str


@dataclass
class Segment:
    """Timeline entry: vision summary or transcript line, in seconds."""

    start: float
    end: float
    text: str
    kind: str = 'summary'  # summary | transcript
    frame_files: list[str] = field(default_factory=list)


@dataclass
class VideoAnalysis:
    """Everything one video contributed: metadata, timeline, overview."""

    video_id: str
    name: str
    size: int
    duration: float
    fps: float
    width: int
    height: int
    codec: str
    config: str            # VideoConfig.fingerprint() the analysis was made with
    segments: list[Segment] = field(default_factory=list)
    overview: str = ''

    def has_content(self) -> bool:
        """True when the analysis produced anything prompt-worthy."""
        return bool(self.segments or self.overview)


def video_binaries() -> tuple[str, str]:
    """(ffmpeg, ffprobe) paths; static-ffmpeg fallback, else raise."""
    ffmpeg = shutil.which('ffmpeg')
    ffprobe = shutil.which('ffprobe')
    if ffmpeg and ffprobe:
        return ffmpeg, ffprobe
    try:
        # pylint: disable=import-outside-toplevel
        from static_ffmpeg import run as static_run
        ffmpeg2, ffprobe2 = static_run.get_or_fetch_platform_executables_else_raise()
        if ffmpeg and not ffprobe:
            ffprobe = ffprobe2
        elif ffprobe and not ffmpeg:
            ffmpeg = ffmpeg2
        else:
            ffmpeg, ffprobe = ffmpeg2, ffprobe2
        if ffmpeg and ffprobe:
            return ffmpeg, ffprobe
    except ImportError:
        pass
    except Exception as exc:  # pylint: disable=broad-exception-caught
        raise VideoPipelineError(f'static-ffmpeg fallback failed: {exc}') from exc
    raise VideoPipelineError(
        'ffmpeg/ffprobe not found. Install ffmpeg (brew install ffmpeg) '
        'or pip install static-ffmpeg.'
    )


def probe_video(path: str | Path) -> VideoMeta:
    """ffprobe -show_format -show_streams -> VideoMeta."""
    _, ffprobe = video_binaries()
    path = str(path)
    if not os.path.isfile(path):
        raise VideoPipelineError(f'Video file missing: {path}')
    cmd = [ffprobe, '-v', 'error', '-print_format', 'json',
           '-show_format', '-show_streams', path]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=60, check=False)
    except subprocess.TimeoutExpired as exc:
        raise VideoPipelineError('ffprobe timed out') from exc
    if proc.returncode != 0:
        raise VideoPipelineError(
            f'ffprobe failed: {proc.stderr.decode("utf-8", "replace")[:300]}')
    try:
        data = json.loads(proc.stdout.decode('utf-8', 'replace'))
    except json.JSONDecodeError as exc:
        raise VideoPipelineError('ffprobe returned unreadable JSON') from exc
    fmt = data.get('format') or {}
    streams = data.get('streams') or []
    video = next((s for s in streams if s.get('codec_type') == 'video'), None)
    if not video:
        raise VideoPipelineError('No video stream found (audio-only file?)')
    rate = str(video.get('avg_frame_rate') or video.get('r_frame_rate') or '0/1')
    num, _, den = rate.partition('/')
    try:
        fps = float(num) / float(den or 1) if float(den or 1) else 0.0
    except (ValueError, ZeroDivisionError):
        fps = 0.0
    try:
        duration = float(fmt.get('duration') or video.get('duration') or 0.0)
    except (TypeError, ValueError):
        duration = 0.0
    return VideoMeta(
        path=path,
        name=os.path.basename(path),
        size=int(fmt.get('size') or os.path.getsize(path)),
        duration=duration,
        fps=round(fps, 4),
        width=int(video.get('width') or 0),
        height=int(video.get('height') or 0),
        codec=str(video.get('codec_name') or ''),
    )


def _run_ffmpeg(cmd: list[str], timeout: float) -> str:
    """Run ffmpeg, return stderr (showinfo timestamps live there)."""
    ffmpeg, _ = video_binaries()
    cmd = [ffmpeg, '-hide_banner', '-nostdin', *cmd[1:]]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=timeout,
                              check=False)
    except subprocess.TimeoutExpired as exc:
        raise VideoPipelineError(
            f'ffmpeg timed out after {int(timeout)}s') from exc
    if proc.returncode != 0:
        tail = proc.stderr.decode('utf-8', 'replace')[-400:]
        raise VideoPipelineError(f'ffmpeg failed: {tail}')
    return proc.stderr.decode('utf-8', 'replace')


def _frame_timestamps(stderr: str) -> list[float]:
    """pts_time values in output order (one per extracted frame)."""
    return [float(match) for match in _SHOWINFO_PTS.findall(stderr)]


def _filter_chain(cfg: VideoConfig, meta: VideoMeta) -> str:
    scale = f'scale=-2:{cfg.frame_height}'
    showinfo = 'showinfo'
    if cfg.mode == 'nth':
        # mod(n,K) over SOURCE frames; escape the comma for the filtergraph.
        total = max(1, int(round(meta.duration * (meta.fps or 30))))
        step = max(1, int(math.ceil(total / cfg.max_frames)))
        return f'select=not(mod(n\\,{step})),{scale},{showinfo}'
    if cfg.mode == 'scene':
        thr = cfg.scene_threshold
        return f'select=gt(scene\\,{thr}),{scale},{showinfo}'
    # time-bucket: one frame every ``step`` SECONDS. The fps filter takes a
    # frame RATE, so the interval is its reciprocal — fps=5 would mean five
    # frames per second (the first 24s of a 2-min video at the frame cap).
    step = max(0.5, float(cfg.every_n_seconds))
    if meta.duration > 0:
        projected = meta.duration / step
        if projected > cfg.max_frames:
            # Budget guard: stretch the interval so frames still span the
            # WHOLE video instead of stopping at max_frames.
            step = meta.duration / cfg.max_frames
    return f'fps=1/{step:g},{scale},{showinfo}'


def extract_frames(path: str | Path, out_dir: str | Path, cfg: VideoConfig,
                   cancel: callable | None = None,
                   progress: callable | None = None) -> list[Frame]:
    """Sample frames into out_dir; returns Frame list with real timestamps."""
    meta = probe_video(path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob('frame_*.jpg'):
        try:
            old.unlink()
        except OSError:
            pass
    pattern = str(out_dir / 'frame_%05d.jpg')
    chain = _filter_chain(cfg, meta)
    # fps_mode replaced -vsync (removed in ffmpeg 8+). vfr keeps each
    # selected frame's own timestamp for the select-based modes.
    cmd = ['ffmpeg', '-i', meta.path, '-vf', chain, '-q:v', '3',
           '-frames:v', str(cfg.max_frames), '-y', pattern]
    if cfg.mode != 'time':
        cmd += ['-fps_mode', 'vfr']
    if progress:
        progress(f'Extracting frames ({cfg.mode} mode)…')
    timeout = max(120.0, meta.duration * 4.0 + 60.0)
    stderr = _run_ffmpeg(cmd, timeout)
    if cancel and cancel():
        raise VideoPipelineError('Cancelled')
    stamps = _frame_timestamps(stderr)
    frames: list[Frame] = []
    for i, fpath in enumerate(sorted(out_dir.glob('frame_*.jpg'))):
        ts = stamps[i] if i < len(stamps) else (i * cfg.every_n_seconds
                                                if cfg.mode == 'time' else 0.0)
        frames.append(Frame(index=i, timestamp=round(ts, 3), path=str(fpath)))
    return frames


def _fmt_ts(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    minutes, secs = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f'{hours}:{minutes:02d}:{secs:02d}'
    return f'{minutes}:{secs:02d}'


def build_timeline(analyses: list['VideoAnalysis'],
                   budget_chars: int = 60_000) -> str:
    """Chronological summary+transcript block for the prompt (budget-clipped).

    Later (newest) videos keep their tail when clipping — recent context
    beats the start of a long library dump.
    """
    blocks: list[str] = []
    for analysis in analyses:
        if not analysis.has_content():
            continue
        lines = [f"VIDEO: {analysis.name} "
                 f"({_fmt_ts(analysis.duration)}, {analysis.width}x{analysis.height})"]
        if analysis.overview:
            lines.append(f'OVERVIEW: {analysis.overview}')
        events = sorted(analysis.segments, key=lambda s: (s.start, s.kind))
        for seg in events:
            tag = 'spoken' if seg.kind == 'transcript' else 'visual'
            lines.append(f'[{_fmt_ts(seg.start)}-{_fmt_ts(seg.end)}] ({tag}) {seg.text}')
        blocks.append('\n'.join(lines))
    blob = '\n\n'.join(blocks)
    if len(blob) <= budget_chars:
        return blob
    # Keep the tail; drop whole lines from the front until under budget.
    lines = blob.split('\n')
    while lines and len('\n'.join(lines)) > budget_chars:
        lines.pop(0)
    return '\n'.join(lines)


# ------------------------------ transcription ------------------------------

_WHISPER_LOCK = threading.Lock()
_WHISPER_MODELS: dict[str, object] = {}


def _whisper_model(size: str):
    """Cached faster-whisper model (downloads weights on first use)."""
    with _WHISPER_LOCK:
        model = _WHISPER_MODELS.get(size)
        if model is None:
            try:
                # pylint: disable=import-outside-toplevel
                from faster_whisper import WhisperModel
            except ImportError as exc:
                raise VideoPipelineError(
                    'faster-whisper is not installed (pip install '
                    'faster-whisper); disable video transcription in '
                    '.chat.yaml [video] transcribe: false') from exc
            model = WhisperModel(size, device='cpu', compute_type='int8')
            _WHISPER_MODELS[size] = model
        return model


def transcribe_video(path: str | Path, model_size: str,
                     cancel: callable | None = None) -> list[Segment]:
    """Timestamped transcript segments straight from the container."""
    model = _whisper_model(model_size)
    segments_iter, _info = model.transcribe(str(path), vad_filter=True)
    out: list[Segment] = []
    for seg in segments_iter:
        if cancel and cancel():
            raise VideoPipelineError('Cancelled')
        text = str(getattr(seg, 'text', '') or '').strip()
        if text:
            out.append(Segment(start=float(seg.start), end=float(seg.end),
                               text=text, kind='transcript'))
    return out


# --------------------------- vision summarization --------------------------

_SUMMARY_INSTRUCTION = (
    'You are annotating frames sampled from one video, in chronological '
    'order. Describe what happens across these frames in 2-4 sentences: '
    'setting, people/objects, actions, on-screen text, and any change of '
    'scene. Refer to timestamps when useful. Plain prose only.'
)


def _segment_span(frames: list[Frame]) -> tuple[float, float]:
    return frames[0].timestamp, frames[-1].timestamp


def _transcript_window(transcript: list[Segment], start: float,
                       end: float) -> str:
    spoken = [seg for seg in transcript
              if seg.end >= start - 1.0 and seg.start <= end + 1.0]
    return ' '.join(seg.text for seg in spoken)


def summarize_frames(name: str, frames: list[Frame], llm,
                     transcript: list[Segment] | None = None,
                     cfg: VideoConfig | None = None,
                     cancel: callable | None = None,
                     progress: callable | None = None) -> list[Segment]:
    """Group frames chronologically into batches; one vision call per batch."""
    cfg = cfg or VideoConfig()
    transcript = transcript or []
    out: list[Segment] = []
    batches = [frames[i:i + cfg.batch_frames]
               for i in range(0, len(frames), cfg.batch_frames)]
    for bi, batch in enumerate(batches):
        if cancel and cancel():
            raise VideoPipelineError('Cancelled')
        start, end = _segment_span(batch)
        if progress:
            progress(f'Summarizing video: batch {bi + 1}/{len(batches)}…')
        content: list[dict] = [{'type': 'text', 'text': _SUMMARY_INSTRUCTION}]
        for frame in batch:
            thumb = vision_thumb_data_url(src_path=frame.path,
                                          size=cfg.frame_height)
            if thumb:
                content.append({'type': 'image_url', 'image_url': {'url': thumb}})
        spoken = _transcript_window(transcript, start, end)
        if spoken:
            content.append({'type': 'text', 'text':
                            f'Spoken audio in this span: "{spoken}"'})
        content.append({'type': 'text', 'text':
                        f'Video "{name}", frames covering '
                        f'{_fmt_ts(start)}-{_fmt_ts(end)}.'})
        try:
            reply = llm.invoke([HumanMessage(content=content)])
            text = str(getattr(reply, 'content', '') or '').strip()
        except Exception as exc:  # pylint: disable=broad-exception-caught
            text = f'(vision summary failed: {exc})'
        if text:
            out.append(Segment(start=start, end=end, text=text,
                               kind='summary',
                               frame_files=[os.path.basename(f.path)
                                            for f in batch]))
    return out


def make_overview(name: str, segments: list[Segment], llm,
                  cancel: callable | None = None) -> str:
    """One text call folding batch summaries into a whole-video overview."""
    if not llm:
        return ''
    if cancel and cancel():
        raise VideoPipelineError('Cancelled')
    body = '\n'.join(f'[{_fmt_ts(s.start)}-{_fmt_ts(s.end)}] {s.text}'
                     for s in segments if s.kind == 'summary')
    if not body.strip():
        return ''
    prompt = (f'Write a 2-3 sentence overview of the video "{name}" from '
              f'these section notes. Plain prose only.\n\n{body}')
    try:
        reply = llm.invoke([HumanMessage(content=prompt)])
        return str(getattr(reply, 'content', '') or '').strip()
    except Exception:  # pylint: disable=broad-exception-caught
        return ''


# ------------------------------- orchestration -----------------------------

def analysis_dir(vector_dir: str, video_id: str) -> Path:
    """vector_dir/uploads/videos/<id>/ — frames + analysis.json live here."""
    return Path(vector_dir) / 'uploads' / 'videos' / video_id


def video_path(vector_dir: str, video_id: str, ext: str) -> Path:
    """Stored video path; id must be hex, ext must be a known video type."""
    safe = video_id if re.fullmatch(r'[0-9a-f]{8,64}', video_id or '') else ''
    if not safe:
        raise VideoPipelineError('Invalid video id')
    if ext not in VIDEO_MIMES:
        raise VideoPipelineError(f'Unsupported video extension: {ext}')
    return Path(vector_dir) / 'uploads' / 'videos' / f'{safe}{ext}'


def load_analysis(vector_dir: str, video_id: str, name: str, size: int,
                  cfg: VideoConfig) -> VideoAnalysis | None:
    """Cached analysis iff name/size/config fingerprint all match."""
    cache = analysis_dir(vector_dir, video_id) / _ANALYSIS_NAME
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
        return VideoAnalysis(
            video_id=raw.get('video_id') or video_id,
            name=raw.get('name') or name,
            size=int(raw.get('size') or size),
            duration=float(raw.get('duration') or 0.0),
            fps=float(raw.get('fps') or 0.0),
            width=int(raw.get('width') or 0),
            height=int(raw.get('height') or 0),
            codec=str(raw.get('codec') or ''),
            config=raw.get('config') or cfg.fingerprint(),
            segments=segments,
            overview=str(raw.get('overview') or ''),
        )
    except (TypeError, ValueError, KeyError):
        return None


def save_analysis(vector_dir: str, analysis: VideoAnalysis) -> None:
    """Persist analysis.json next to the frames (cache for re-asks)."""
    out = analysis_dir(vector_dir, analysis.video_id)
    out.mkdir(parents=True, exist_ok=True)
    payload = asdict(analysis)
    (out / _ANALYSIS_NAME).write_text(
        json.dumps(payload, ensure_ascii=False), encoding='utf-8')


def analyze_video(path: str | Path, vector_dir: str, *, llm=None,
                  cfg: VideoConfig | None = None, cancel: callable | None = None,
                  progress: callable | None = None,
                  video_id: str | None = None,
                  display_name: str | None = None) -> VideoAnalysis:
    """Full blocking pipeline: probe → frames → transcript → summaries.

    ``display_name`` is the user-facing original filename (stored files are
    named ``<video_id>.<ext>``). Returns the cached analysis when
    name/size/config are unchanged, so re-asks and regenerates skip
    straight to the prompt.
    """
    cfg = cfg or VideoConfig()
    meta = probe_video(path)
    video_id = video_id or uuid.uuid4().hex
    size = int(meta.size)
    name = display_name or meta.name

    cached = load_analysis(vector_dir, video_id, name, size, cfg)
    if cached is not None:
        if progress:
            progress(f'Video analysis cached: {name}')
        return cached

    if progress:
        progress(f'Analyzing video: {name}')
    frames = extract_frames(path, analysis_dir(vector_dir, video_id), cfg,
                            cancel=cancel, progress=progress)
    transcript: list[Segment] = []
    if cfg.transcribe:
        try:
            if progress:
                progress('Transcribing audio…')
            transcript = transcribe_video(path, cfg.whisper_model,
                                          cancel=cancel)
        except VideoPipelineError as exc:
            if cancel and cancel():
                raise
            transcript = []  # no audio track / missing package: visual-only
            if progress:
                progress(f'Transcription unavailable: {exc}')

    segments: list[Segment] = list(transcript)
    if llm is not None and frames:
        visual = summarize_frames(name, frames, llm, transcript=transcript,
                                  cfg=cfg, cancel=cancel, progress=progress)
        segments.extend(visual)
    analysis = VideoAnalysis(
        video_id=video_id, name=name, size=size, duration=meta.duration,
        fps=meta.fps, width=meta.width, height=meta.height, codec=meta.codec,
        config=cfg.fingerprint(), segments=segments,
        overview=make_overview(name, [s for s in segments
                                      if s.kind == 'summary'], llm,
                               cancel=cancel) if llm else '',
    )
    save_analysis(vector_dir, analysis)
    return analysis


def poster_data_url(path: str | Path, size: int = 640) -> str:
    """Small first-frame JPEG data URL for chips and history re-render."""
    # Per-video poster name: <stem>_poster_<size>.jpg beside the file.
    meta_dir = Path(path).parent
    poster = meta_dir / f'{Path(path).stem}_poster_{size}.jpg'
    if not poster.is_file():
        try:
            _run_ffmpeg(['ffmpeg', '-i', str(path), '-frames:v', '1',
                         '-vf', f'scale=-2:{size}', '-q:v', '4', '-y',
                         str(poster)], timeout=60)
        except VideoPipelineError:
            return ''
    return vision_thumb_data_url(src_path=str(poster), size=size)


def key_frame_data_urls(analysis: VideoAnalysis, vector_dir: str,
                        count: int = 6) -> list[str]:
    """Evenly spaced frame thumbs from one analysis (for dynamic_images)."""
    frames = sorted({f for seg in analysis.segments if seg.kind == 'summary'
                     for f in seg.frame_files})
    if not frames:
        return []
    step = max(1, len(frames) // max(1, count))
    picked = frames[::step][:count]
    base = analysis_dir(vector_dir, analysis.video_id)
    out = []
    for fname in picked:
        url = vision_thumb_data_url(src_path=str(base / fname),
                                    size=DEFAULT_FRAME_HEIGHT)
        if url:
            out.append(url)
    return out
