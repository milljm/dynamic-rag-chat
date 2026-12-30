import { create } from "zustand";
import { createJSONStorage, persist } from "zustand/middleware";
import { fileToAttachment, isAllowedFile } from "./attachments";
import {
  applyAppendMessage,
  applyCreateBranch,
  applyDeleteBranch,
  applyDeleteLastTurn,
  applyPopLastAssistant,
  applyEditUserTurn,
  applyReplaceMessage,
  applyResetBranch,
  applyRewind,
  applySetForceAgent,
  applySetForceSd,
  applySetMode,
  applySwitch,
  emptySnapshot,
  isLockedBranch,
  migrateSnapshot,
  parseBranchInput,
} from "./branch-mode";
import { chunkText } from "./rag";
import {
  deleteAudio as deleteAudioRemote,
  deleteVideo as deleteVideoRemote,
  getSession,
  listAudios,
  listVideos,
  mergeRemoteSnapshot,
  postOp,
  sessionToSnapshot,
  usesChatPy,
  type AudioRecord,
  type VideoRecord,
} from "./remote";
import { seedSnapshot } from "./seed";
import type {
  Attachment,
  ChatSnapshot,
  Message,
  Mode,
  RagChunk,
} from "./types";

type ChatActions = {
  switchBranch: (id: string) => boolean;
  setMode: (mode: Mode) => boolean;
  setForceAgent: (enabled: boolean) => void;
  setForceSd: (enabled: boolean) => void;
  createBranch: (
    raw: string,
  ) => { ok: true; id: string } | { ok: false; error: string };
  deleteBranch: (id: string) => { ok: true } | { ok: false; error: string };
  resetBranch: () => { ok: true } | { ok: false; error: string };
  deleteLastTurn: () => { ok: true } | { ok: false; error: string };
  rewindTo: (n: number) => { ok: true } | { ok: false; error: string };
  popLastAssistant: () => boolean;
  editUserTurn: (
    messageId: string,
    text: string,
  ) => { ok: true } | { ok: false; error: string };
  setPendingOoc: (text: string) => void;
  addFiles: (files: File[]) => Promise<{
    added: number;
    skipped: number;
    unreadable: number;
    reason: string;
  }>;
  removePending: (id: string) => void;
  clearPending: () => void;
  appendMessage: (
    message: Message,
    ragExtra?: RagChunk[],
    branchId?: string,
  ) => void;
  replaceMessage: (
    id: string,
    patch: Partial<Message>,
    branchId?: string,
  ) => void;
  hydrateFromServer: () => Promise<boolean>;
};

export type ChatStore = ChatSnapshot & ChatActions;

const memoryStorage = {
  getItem: () => null,
  setItem: () => {},
  removeItem: () => {},
};

export const useChatStore = create<ChatStore>()(
  persist(
    (set, get) => ({
      ...(usesChatPy() ? emptySnapshot() : seedSnapshot()),

      switchBranch: (id) => {
        if (usesChatPy()) {
          set((s) => applySwitch(s, id));
          void postOp("/api/branches/switch", { id }).then(() =>
            get().hydrateFromServer(),
          );
          return get().currentId === id;
        }
        const before = get().currentId;
        set((s) => applySwitch(s, id));
        return get().currentId !== before && get().currentId === id;
      },

      setMode: (mode) => {
        if (isLockedBranch(get().currentId)) return false;
        if (usesChatPy()) {
          set((s) => applySetMode(s, mode));
          void postOp("/api/session/mode", { mode }).then(() =>
            get().hydrateFromServer(),
          );
          return get().branches[get().currentId]?.mode === mode;
        }
        set((s) => applySetMode(s, mode));
        return get().branches[get().currentId]?.mode === mode;
      },

      setForceAgent: (enabled) => set((s) => applySetForceAgent(s, enabled)),
      setForceSd: (enabled) => set((s) => applySetForceSd(s, enabled)),

      createBranch: (raw) => {
        const parsed = parseBranchInput(raw);
        if ("error" in parsed) return { ok: false, error: parsed.error };
        if (usesChatPy()) {
          const local = applyCreateBranch(get(), parsed.name, parsed.cutTurns);
          if (local.ok) set(local.state);
          void postOp("/api/branches", {
            name: parsed.name,
            cutTurns: parsed.cutTurns ?? null,
          }).then(() => get().hydrateFromServer());
          return local.ok
            ? { ok: true, id: local.id }
            : { ok: true, id: parsed.name };
        }
        const result = applyCreateBranch(get(), parsed.name, parsed.cutTurns);
        if (!result.ok) return result;
        set(result.state);
        return { ok: true, id: result.id };
      },

      deleteBranch: (id) => {
        if (usesChatPy()) {
          const result = applyDeleteBranch(get(), id);
          if (result.ok) set(result.state);
          void postOp("/api/branches/delete", { id }).then(() =>
            get().hydrateFromServer(),
          );
          return result.ok ? { ok: true } : result;
        }
        const result = applyDeleteBranch(get(), id);
        if (!result.ok) return result;
        set(result.state);
        return { ok: true };
      },

      resetBranch: () => {
        if (usesChatPy()) {
          const result = applyResetBranch(get());
          if (result.ok) set(result.state);
          void postOp("/api/history/reset").then(() => get().hydrateFromServer());
          return result.ok ? { ok: true } : result;
        }
        const result = applyResetBranch(get());
        if (!result.ok) return result;
        set(result.state);
        return { ok: true };
      },

      deleteLastTurn: () => {
        if (usesChatPy()) {
          const result = applyDeleteLastTurn(get());
          if (result.ok) set(result.state);
          void postOp("/api/history/delete-last").then(() =>
            get().hydrateFromServer(),
          );
          return result.ok ? { ok: true } : result;
        }
        const result = applyDeleteLastTurn(get());
        if (!result.ok) return result;
        set(result.state);
        return { ok: true };
      },

      rewindTo: (n) => {
        if (usesChatPy()) {
          const result = applyRewind(get(), n);
          if (result.ok) set(result.state);
          void postOp("/api/history/rewind", { n }).then(() =>
            get().hydrateFromServer(),
          );
          return result.ok ? { ok: true } : result;
        }
        const result = applyRewind(get(), n);
        if (!result.ok) return result;
        set(result.state);
        return { ok: true };
      },

      popLastAssistant: () => {
        const before = get().branches[get().currentId]?.messages.length ?? 0;
        set((s) => applyPopLastAssistant(s));
        const after = get().branches[get().currentId]?.messages.length ?? 0;
        // Server /api/chat?regenerate=true is the source of truth. A second
        // fire-and-forget pop-assistant raced persist and ate turns.
        return after < before;
      },

      editUserTurn: (messageId, text) => {
        const result = applyEditUserTurn(get(), messageId, text);
        if (!result.ok) return result;
        set(result.state);
        return { ok: true };
      },

      setPendingOoc: (text) => set({ pendingOoc: text }),

      addFiles: async (files) => {
        let added = 0;
        let skipped = 0;
        let unreadable = 0;
        let reason = "";
        const next: Attachment[] = [];
        for (const file of files) {
          if (!isAllowedFile(file)) {
            skipped += 1;
            continue;
          }
          try {
            next.push(await fileToAttachment(file));
            added += 1;
          } catch (err) {
            unreadable += 1;
            reason = err instanceof Error ? err.message : "unknown error";
          }
        }
        if (next.length) {
          set((s) => ({
            pendingAttachments: [...s.pendingAttachments, ...next],
          }));
        }
        return { added, skipped, unreadable, reason };
      },

      removePending: (id) =>
        set((s) => ({
          pendingAttachments: s.pendingAttachments.filter((a) => a.id !== id),
        })),

      clearPending: () => set({ pendingAttachments: [] }),

      appendMessage: (message, ragExtra = [], branchId) =>
        set((s) => applyAppendMessage(s, message, ragExtra, branchId)),

      replaceMessage: (id, patch, branchId) =>
        set((s) => applyReplaceMessage(s, id, patch, branchId)),

      hydrateFromServer: async () => {
        if (!usesChatPy()) return false;
        try {
          const raw = await getSession();
          const snap = sessionToSnapshot(raw);
          if (!Object.keys(snap.branches).length) return false;
          const merged = mergeRemoteSnapshot(get(), snap);
          set({
            currentId: merged.currentId,
            branches: merged.branches,
            needsSetup: Boolean(raw.needsSetup),
            sdEnabled: Boolean(raw.sdEnabled),
          });
          return true;
        } catch {
          return false;
        }
      },
    }),
    {
      name: "spur-chat-v1",
      version: 2,
      storage: createJSONStorage(() =>
        typeof window === "undefined" || usesChatPy()
          ? memoryStorage
          : localStorage,
      ),
      partialize: (s) => ({
        currentId: s.currentId,
        branches: s.branches,
      }),
      merge: (persisted, current) => {
        try {
          const p = (persisted ?? {}) as Partial<ChatSnapshot>;
          const migrated = migrateSnapshot({
            currentId: p.currentId ?? current.currentId,
            branches: p.branches ?? current.branches,
            pendingAttachments: current.pendingAttachments,
            forceAgent: false,
            forceSd: false,
            sdEnabled: current.sdEnabled ?? false,
            needsSetup: current.needsSetup ?? false,
            pendingOoc: current.pendingOoc ?? "",
          });
          return { ...current, ...migrated };
        } catch {
          return current;
        }
      },
      skipHydration: true,
    },
  ),
);

export function ragFromPending(pending: Attachment[]): RagChunk[] {
  const chunks: RagChunk[] = [];
  for (const att of pending) {
    if (att.kind === "text" && att.text) {
      chunks.push(...chunkText(att.name, att.text));
    }
  }
  return chunks;
}

type AudioLibraryStore = {
  /** Server-side uploaded audio files (uploads/audios/). */
  audios: AudioRecord[];
  /** Audio ids radio-selected as "what this turn is about". */
  selected: string[];
  loaded: boolean;
  refresh: () => Promise<void>;
  toggle: (audioId: string) => void;
  remove: (audioId: string) => Promise<void>;
};

/** Server-derived, session-only state — deliberately outside the persisted
 *  snapshot: the library lives in vector_data/uploads/audios. */
export const useAudioStore = create<AudioLibraryStore>()((set) => ({
  audios: [],
  selected: [],
  loaded: false,
  refresh: async () => {
    if (!usesChatPy()) return;
    try {
      const audios = await listAudios();
      set((s) => ({
        audios,
        loaded: true,
        selected: s.selected.filter((id) =>
          audios.some((a) => a.audioId === id),
        ),
      }));
    } catch {
      set({ loaded: true });
    }
  },
  toggle: (audioId) =>
    set((s) => ({
      selected: s.selected.includes(audioId)
        ? s.selected.filter((id) => id !== audioId)
        : [...s.selected, audioId],
    })),
  remove: async (audioId) => {
    await deleteAudioRemote(audioId);
    set((s) => ({
      audios: s.audios.filter((a) => a.audioId !== audioId),
      selected: s.selected.filter((id) => id !== audioId),
    }));
  },
}));

type VideoLibraryStore = {
  /** Server-side uploaded videos (uploads/videos/), with posters. */
  videos: VideoRecord[];
  /** Video ids radio-selected as "what this turn is about". */
  selected: string[];
  loaded: boolean;
  refresh: () => Promise<void>;
  toggle: (videoId: string) => void;
  remove: (videoId: string) => Promise<void>;
};

/** Server-derived, session-only state — deliberately outside the persisted
 *  snapshot: the library lives in vector_data/uploads/videos. */
export const useVideoStore = create<VideoLibraryStore>()((set) => ({
  videos: [],
  selected: [],
  loaded: false,
  refresh: async () => {
    if (!usesChatPy()) return;
    try {
      const videos = await listVideos();
      set((s) => ({
        videos,
        loaded: true,
        selected: s.selected.filter((id) =>
          videos.some((v) => v.videoId === id),
        ),
      }));
    } catch {
      set({ loaded: true });
    }
  },
  toggle: (videoId) =>
    set((s) => ({
      selected: s.selected.includes(videoId)
        ? s.selected.filter((id) => id !== videoId)
        : [...s.selected, videoId],
    })),
  remove: async (videoId) => {
    await deleteVideoRemote(videoId);
    set((s) => ({
      videos: s.videos.filter((v) => v.videoId !== videoId),
      selected: s.selected.filter((id) => id !== videoId),
    }));
  },
}));
