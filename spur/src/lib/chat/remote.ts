import type { Attachment, Branch, ChatSnapshot, Message, Mode, StreamMetrics } from "./types";

/** Vite injects import.meta.env; node --test runs the raw module without it. */
function metaEnv(): Record<string, string | boolean | undefined> {
  return (import.meta as { env?: Record<string, string | boolean | undefined> })
    .env ?? {};
}

export function chatPyOrigin(): string {
  const raw = (metaEnv().VITE_CHAT_API as string | undefined) ?? "";
  return raw.trim().replace(/\/+$/, "");
}

export function usesChatPy(): boolean {
  // Explicit origin (split-dev) or production build served by spur-server.
  if (chatPyOrigin()) return true;
  return metaEnv().PROD === true;
}

function url(path: string): string {
  return `${chatPyOrigin()}${path}`;
}

export type RemoteOp = { ok: boolean; error?: string; id?: string };

type RemoteMessage = {
  role: "user" | "assistant";
  content: unknown;
  reasoning?: string;
  attachments?: Attachment[];
  metrics?: StreamMetrics;
  notice?: string;
  recalled?: string[];
  searched?: string[];
  scraped?: string[];
  ragIds?: string[];
  ragEntryIds?: string[];
};

type RemoteBranch = {
  id: string;
  name: string;
  mode: Mode;
  locked: boolean;
  messages: RemoteMessage[];
};

export type RemoteSession = {
  currentId: string;
  branches: Record<string, RemoteBranch>;
  needsSetup?: boolean;
  sdEnabled?: boolean;
};

export function coerceContent(value: unknown): string {
  if (typeof value === "string") return value;
  if (value == null) return "";
  if (Array.isArray(value)) {
    return value
      .map((item) => {
        if (typeof item === "string") return item;
        if (item && typeof item === "object") {
          const rec = item as { text?: unknown; content?: unknown };
          return coerceContent(rec.text ?? rec.content ?? "");
        }
        return "";
      })
      .join("");
  }
  if (typeof value === "object") {
    const rec = value as { text?: unknown; content?: unknown };
    if (rec.text != null || rec.content != null) {
      return coerceContent(rec.text ?? rec.content);
    }
  }
  return String(value);
}

function fenceScore(text: string): number {
  return (text.match(/```/g) ?? []).length + (text.match(/~~~/g) ?? []).length;
}

export function mergeMessages(local: Message[], remote: Message[]): Message[] {
  const n = Math.max(local.length, remote.length);
  const out: Message[] = [];
  for (let i = 0; i < n; i++) {
    const l = local[i];
    const r = remote[i];
    if (l && r && l.role === r.role) {
      const localWins =
        fenceScore(l.content) > fenceScore(r.content) ||
        (fenceScore(l.content) === fenceScore(r.content) &&
          l.content.length >= r.content.length);
      out.push({
        ...r,
        id: l.id,
        content: localWins ? l.content : r.content,
        reasoning: l.reasoning || r.reasoning,
        attachments: l.attachments?.length ? l.attachments : r.attachments,
        metrics: l.metrics ?? r.metrics,
        notice: l.notice || r.notice,
        flags: l.flags ?? r.flags,
        recalled: l.recalled?.length ? l.recalled : r.recalled,
        searched: l.searched?.length ? l.searched : r.searched,
        scraped: l.scraped?.length ? l.scraped : r.scraped,
        ragIds: l.ragIds?.length ? l.ragIds : r.ragIds,
        ragEntryIds: l.ragEntryIds?.length ? l.ragEntryIds : r.ragEntryIds,
      });
    } else {
      out.push(l ?? r);
    }
  }
  return out;
}

export function mergeRemoteSnapshot(
  local: Pick<ChatSnapshot, "currentId" | "branches">,
  remote: Pick<ChatSnapshot, "currentId" | "branches">,
): Pick<ChatSnapshot, "currentId" | "branches"> {
  const branches: Record<string, Branch> = {};
  for (const [id, remoteBranch] of Object.entries(remote.branches)) {
    const loc = local.branches[id];
    branches[id] = loc
      ? {
          ...remoteBranch,
          messages: mergeMessages(loc.messages, remoteBranch.messages),
          rag: loc.rag.length ? loc.rag : remoteBranch.rag,
          createdAt: loc.createdAt,
        }
      : remoteBranch;
  }
  return { currentId: remote.currentId, branches };
}

export function sessionToSnapshot(
  raw: RemoteSession,
): Pick<ChatSnapshot, "currentId" | "branches"> {
  const now = Date.now();
  const branches: Record<string, Branch> = {};
  for (const [id, b] of Object.entries(raw.branches ?? {})) {
    if (!b || typeof b !== "object" || Array.isArray(b)) continue;
    const messages: Message[] = (b.messages ?? []).map((m, i) => ({
      id: `${id}-${i}`,
      role: m.role === "user" ? "user" : "assistant",
      content: coerceContent(m.content),
      reasoning: m.reasoning || undefined,
      attachments: m.attachments?.length ? m.attachments : undefined,
      metrics: m.metrics,
      notice: m.notice || undefined,
      recalled: m.recalled?.length ? m.recalled : undefined,
      searched: m.searched?.length ? m.searched : undefined,
      scraped: m.scraped?.length ? m.scraped : undefined,
      ragIds: m.ragIds?.length ? m.ragIds : undefined,
      ragEntryIds: m.ragEntryIds?.length ? m.ragEntryIds : undefined,
      createdAt: now,
    }));
    branches[id] = {
      id,
      name: b.name || id,
      mode: b.mode === "assistant" ? "assistant" : "story",
      locked: Boolean(b.locked),
      messages,
      rag: [],
      createdAt: now,
      updatedAt: now,
    };
  }
  const currentId =
    raw.currentId && branches[raw.currentId]
      ? raw.currentId
      : Object.keys(branches)[0] || "story";
  return { currentId, branches };
}

export async function getSession(): Promise<RemoteSession> {
  const res = await fetch(url("/api/session"));
  if (!res.ok) throw new Error("chat.py is not reachable.");
  return (await res.json()) as RemoteSession;
}

export async function postOp(
  path: string,
  body: Record<string, unknown> = {},
): Promise<RemoteOp> {
  const res = await fetch(url(path), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  let json: RemoteOp = { ok: res.ok };
  try {
    json = (await res.json()) as RemoteOp;
  } catch {
    /* empty body */
  }
  if (!res.ok && !json.error) json.error = `Request failed (${res.status})`;
  json.ok = Boolean(json.ok);
  return json;
}

export type GoldDocument = { name: string; chars: number };

export async function listDocuments(): Promise<GoldDocument[]> {
  const res = await fetch(url("/api/documents"));
  if (!res.ok) return [];
  const json = (await res.json()) as { documents?: GoldDocument[] };
  return Array.isArray(json.documents) ? json.documents : [];
}

export async function deleteDocument(name: string): Promise<RemoteOp> {
  return postOp("/api/documents/delete", { name });
}

export type VideoRecord = {
  videoId: string;
  name: string;
  mime: string;
  size: number;
  duration: number;
  analyzed: boolean;
  posterUrl: string;
};

/** Raw-bytes upload; the server stores the file, analysis waits for send. */
export async function uploadVideo(
  file: File,
): Promise<{ ok: boolean; videoId?: string; error?: string }> {
  const res = await fetch(
    url(`/api/upload/video?name=${encodeURIComponent(file.name)}`),
    { method: "POST", body: await file.arrayBuffer() },
  );
  let json: { ok?: boolean; videoId?: string; error?: string } = {};
  try {
    json = (await res.json()) as typeof json;
  } catch {
    /* empty body */
  }
  if (!res.ok && !json.error) json.error = `Upload failed (${res.status})`;
  return { ok: Boolean(json.ok), videoId: json.videoId, error: json.error };
}

export async function listVideos(): Promise<VideoRecord[]> {
  const res = await fetch(url("/api/videos"));
  if (!res.ok) return [];
  const json = (await res.json()) as { videos?: VideoRecord[] };
  return Array.isArray(json.videos) ? json.videos : [];
}

export async function deleteVideo(videoId: string): Promise<RemoteOp> {
  return postOp("/api/videos/delete", { videoId });
}

export type AudioRecord = {
  audioId: string;
  name: string;
  mime: string;
  size: number;
  duration: number;
  analyzed: boolean;
};

/** Raw-bytes upload; the server stores the file, analysis waits for send. */
export async function uploadAudio(
  file: File,
): Promise<{ ok: boolean; audioId?: string; error?: string }> {
  const res = await fetch(
    url(`/api/upload/audio?name=${encodeURIComponent(file.name)}`),
    { method: "POST", body: await file.arrayBuffer() },
  );
  let json: { ok?: boolean; audioId?: string; error?: string } = {};
  try {
    json = (await res.json()) as typeof json;
  } catch {
    /* empty body */
  }
  if (!res.ok && !json.error) json.error = `Upload failed (${res.status})`;
  return { ok: Boolean(json.ok), audioId: json.audioId, error: json.error };
}

export async function listAudios(): Promise<AudioRecord[]> {
  const res = await fetch(url("/api/audios"));
  if (!res.ok) return [];
  const json = (await res.json()) as { audios?: AudioRecord[] };
  return Array.isArray(json.audios) ? json.audios : [];
}

export async function deleteAudio(audioId: string): Promise<RemoteOp> {
  return postOp("/api/audios/delete", { audioId });
}

export type PromptKind = "system" | "human";
export type PromptSlot = {
  ok: boolean;
  mode: Mode;
  kind: PromptKind;
  path: string;
  stock?: string;
  overlaid?: boolean;
  content: string;
  error?: string;
  message?: string;
};

export async function fetchPrompt(mode: Mode): Promise<PromptSlot> {
  const res = await fetch(
    url(`/api/prompts?mode=${encodeURIComponent(mode)}&kind=system`),
  );
  const json = (await res.json()) as PromptSlot;
  json.ok = Boolean(json.ok);
  if (!res.ok && !json.error) json.error = `Request failed (${res.status})`;
  return json;
}

export async function savePrompt(mode: Mode, content: string): Promise<PromptSlot> {
  const res = await fetch(url("/api/prompts"), {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ mode, kind: "system", content }),
  });
  const json = (await res.json()) as PromptSlot;
  json.ok = Boolean(json.ok);
  if (!res.ok && !json.error) json.error = `Request failed (${res.status})`;
  return json;
}

export async function restorePrompt(mode: Mode): Promise<PromptSlot> {
  const res = await fetch(url("/api/prompts/restore"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ mode, kind: "system" }),
  });
  const json = (await res.json()) as PromptSlot;
  json.ok = Boolean(json.ok);
  if (!res.ok && !json.error) json.error = `Request failed (${res.status})`;
  return json;
}
