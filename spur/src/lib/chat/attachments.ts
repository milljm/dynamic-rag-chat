import { newId } from "./id.ts";
import { uploadAudio, uploadVideo, usesChatPy } from "./remote.ts";
import type { Attachment } from "./types";

const TEXT_TYPES = new Set([
  "text/plain",
  "text/markdown",
  "text/csv",
  "text/html",
  "application/json",
  "application/javascript",
  "text/javascript",
  "text/x-python",
]);

const TEXT_EXT =
  /\.(txt|md|py|json|csv|html|htm|js|ts|tsx|jsx|css|yml|yaml|toml|xml|sh|rs|go|rb|sql|log)$/i;
const IMAGE_EXT = /\.(png|jpe?g|gif|webp|bmp|svg|heic|heif|avif)$/i;
export const VIDEO_EXT = /\.(mp4|mov|webm)$/i;
export const AUDIO_EXT = /\.(mp3|wav|flac|ogg|m4a|aac|opus)$/i;

const VIDEO_MIMES: Record<string, string> = {
  mp4: "video/mp4",
  mov: "video/quicktime",
  webm: "video/webm",
};

const AUDIO_MIMES: Record<string, string> = {
  mp3: "audio/mpeg",
  wav: "audio/x-wav",
  flac: "audio/flac",
  ogg: "audio/ogg",
  m4a: "audio/mp4",
  aac: "audio/aac",
  opus: "audio/opus",
};

export function isVideoFile(file: File): boolean {
  const mime = (file.type || "").toLowerCase();
  if (mime.startsWith("video/")) return true;
  return VIDEO_EXT.test(file.name);
}

export function isAudioFile(file: File): boolean {
  const mime = (file.type || "").toLowerCase();
  if (mime.startsWith("audio/")) return true;
  return AUDIO_EXT.test(file.name);
}

export function isImageFile(file: File): boolean {
  const mime = (file.type || "").toLowerCase();
  if (mime.startsWith("image/")) return true;
  return IMAGE_EXT.test(file.name);
}

export function isAllowedFile(file: File): boolean {
  // Videos and audio ride on the chat.py backend (upload + ffmpeg pipeline).
  if (usesChatPy() && isVideoFile(file)) return true;
  if (usesChatPy() && isAudioFile(file)) return true;
  if (isImageFile(file)) return true;
  if (TEXT_TYPES.has(file.type)) return true;
  return TEXT_EXT.test(file.name);
}

export function guessVideoMime(name: string): string {
  const ext = name.split(".").pop()?.toLowerCase() ?? "";
  return VIDEO_MIMES[ext] ?? "video/mp4";
}

export function guessAudioMime(name: string): string {
  const ext = name.split(".").pop()?.toLowerCase() ?? "";
  return AUDIO_MIMES[ext] ?? "audio/mpeg";
}

/** Browsers on LAN/drag-drop often omit File.type; Image() then refuses the blob. */
export function ensureFileType(file: File): File {
  const current = (file.type || "").toLowerCase();
  const useless =
    !current ||
    current === "application/octet-stream" ||
    current === "application/octetstream";
  if (!useless) return file;
  const mime = isVideoFile(file)
    ? guessVideoMime(file.name)
    : isAudioFile(file)
      ? guessAudioMime(file.name)
      : IMAGE_EXT.test(file.name)
        ? guessImageMime(file.name)
        : TEXT_EXT.test(file.name)
          ? "text/plain"
          : "";
  if (!mime) return file;
  return new File([file], file.name, {
    type: mime,
    lastModified: file.lastModified,
  });
}

export function guessImageMime(name: string): string {
  const ext = name.split(".").pop()?.toLowerCase();
  if (ext === "jpg" || ext === "jpeg") return "image/jpeg";
  if (ext === "svg") return "image/svg+xml";
  if (ext === "heic" || ext === "heif") return "image/heic";
  if (
    ext === "png" ||
    ext === "gif" ||
    ext === "webp" ||
    ext === "bmp" ||
    ext === "avif"
  ) {
    return `image/${ext}`;
  }
  return "image/png";
}

export async function fileToAttachment(file: File): Promise<Attachment> {
  const typed = ensureFileType(file);
  if (isAudioFile(typed)) {
    // Store bytes now (cheap transfer); ffmpeg/audio-LLM analysis waits for
    // send. Failure here skips the file with the server's reason.
    const upload = await uploadAudio(typed);
    if (!upload.ok || !upload.audioId) {
      throw new Error(upload.error || "Audio upload failed");
    }
    window.dispatchEvent(new Event("spur-audios"));
    return {
      id: newId(),
      name: typed.name,
      mime: typed.type || guessAudioMime(typed.name),
      kind: "audio",
      audioId: upload.audioId,
      localUrl: URL.createObjectURL(typed),
      size: typed.size,
    };
  }
  if (isVideoFile(typed)) {
    // Store bytes now (cheap transfer); ffmpeg/vision analysis waits for
    // send. Failure here skips the file with the server's reason.
    const upload = await uploadVideo(typed);
    if (!upload.ok || !upload.videoId) {
      throw new Error(upload.error || "Video upload failed");
    }
    window.dispatchEvent(new Event("spur-videos"));
    return {
      id: newId(),
      name: typed.name,
      mime: typed.type || guessVideoMime(typed.name),
      kind: "video",
      videoId: upload.videoId,
      localUrl: URL.createObjectURL(typed),
      size: typed.size,
    };
  }
  if (isImageFile(typed)) {
    const dataUrl = await imageDataUrl(typed);
    return {
      id: newId(),
      name: typed.name,
      mime: typed.type || guessImageMime(typed.name),
      kind: "image",
      dataUrl,
      size: typed.size,
    };
  }
  const text = await typed.text();
  return {
    id: newId(),
    name: typed.name,
    mime: typed.type || "text/plain",
    kind: "text",
    text,
    size: typed.size,
  };
}

function readAsDataUrl(file: File): Promise<string> {
  const mime = file.type || guessImageMime(file.name);
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => {
      void file
        .arrayBuffer()
        .then((buf) => resolve(stampMime(bytesToDataUrl(buf, mime), mime)))
        .catch(() => reject(reader.error ?? new Error("Could not read file")));
    };
    reader.onload = () => {
      const result = reader.result;
      if (typeof result !== "string" || !result.includes(",")) {
        reject(new Error("Could not read file"));
        return;
      }
      resolve(stampMime(result, mime));
    };
    reader.readAsDataURL(file);
  });
}

function bytesToDataUrl(buf: ArrayBuffer, mime: string): string {
  const bytes = new Uint8Array(buf);
  const chunk = 0x8000;
  let binary = "";
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return `data:${mime || "application/octet-stream"};base64,${btoa(binary)}`;
}

function stampMime(dataUrl: string, mime: string): string {
  if (!mime) return dataUrl;
  return dataUrl.replace(/^data:[^;,]*/, `data:${mime}`);
}

function loadImage(url: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    const timer = setTimeout(() => reject(new Error("timeout")), 8000);
    img.onload = () => {
      clearTimeout(timer);
      resolve(img);
    };
    img.onerror = () => {
      clearTimeout(timer);
      reject(new Error("Could not decode image"));
    };
    img.src = url;
  });
}

async function imageDataUrl(file: File): Promise<string> {
  const original = await readAsDataUrl(file);
  try {
    const img = await loadImage(original);
    const scale = Math.min(1, 1280 / Math.max(img.width, img.height));
    const w = Math.max(1, Math.round(img.width * scale));
    const h = Math.max(1, Math.round(img.height * scale));
    const canvas = document.createElement("canvas");
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d");
    if (!ctx) return original;
    ctx.drawImage(img, 0, 0, w, h);
    return canvas.toDataURL("image/jpeg", 0.86);
  } catch {
    return original;
  }
}
