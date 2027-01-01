import { useCallback, useRef, useState } from "react";
import { toast } from "sonner";
import {
  lastUserInputs,
  lastUserMessage,
  modeOf,
  stringifyBranch,
  turnCount,
  userTurnNumber,
} from "./branch-mode";
import { parseComposerInput, parseIncludes, SLASH_HELP } from "./commands";
import { retrieve } from "./rag";
import { chatPyOrigin, postOp, usesChatPy } from "./remote";
import {
  ragFromPending,
  useAudioStore,
  useChatStore,
  useVideoStore,
} from "./store";
import { createPatchQueue } from "./patch-queue";
import { streamChat, streamSse } from "./stream";
import { feedThink } from "./think";
import type { Attachment, Message, RagChunk, StreamMetrics, TurnFlags } from "./types";

function estimateTokens(text: string): number {
  return Math.max(1, Math.round(text.length / 4));
}

export function useSend() {
  const [streaming, setStreaming] = useState(false);
  const abortRef = useRef<AbortController | null>(null);
  const inflight = useRef(false);

  const stop = useCallback(() => {
    abortRef.current?.abort();
    if (usesChatPy()) void postOp("/api/stop");
  }, []);

  const generate = useCallback(
    async (opts: {
      text: string;
      regenerate?: boolean;
      agent?: boolean;
      image?: boolean;
      illustrateScene?: boolean;
      noContext?: boolean;
      rare?: string[];
      ooc?: boolean;
      includeBranch?: string;
    }) => {
      const store = useChatStore.getState();
      const originId = store.currentId;
      const branch = store.branches[originId];
      if (!branch) return;
      if (inflight.current) return;

      if (usesChatPy()) {
        await generateViaChatPy(opts, inflight, abortRef, setStreaming);
        return;
      }

      if (opts.regenerate) {
        store.popLastAssistant();
      }

      const mode = modeOf(branch);
      const agent = Boolean(opts.agent) && mode === "assistant";
      const image = Boolean(opts.image) && mode === "assistant";
      const noContext = Boolean(opts.noContext);
      const ooc = Boolean(opts.ooc);
      const includes = parseIncludes(opts.text);
      if (includes.paths.length) {
        toast.message(
          "Filesystem includes aren't available here — attach the file instead.",
        );
      }

      const pending = opts.regenerate
        ? lastUserMessage(useChatStore.getState().branches[originId]?.messages ?? [])
            ?.attachments ?? []
        : store.pendingAttachments;
      const ragExtra: RagChunk[] = noContext ? [] : ragFromPending(pending);
      if (opts.includeBranch && !noContext) {
        const other =
          store.branches[opts.includeBranch] ??
          Object.values(store.branches).find(
            (b) => b.name === opts.includeBranch,
          );
        if (!other) {
          toast.error(`Unknown branch '${opts.includeBranch}'.`);
          return;
        }
        ragExtra.push({
          id: `include-${other.id}`,
          source: `include:${other.name}`,
          text: stringifyBranch(other),
        });
      }

      const flags: TurnFlags | undefined =
        agent || noContext || ooc || opts.includeBranch || image
          ? {
              agent,
              image,
              noContext,
              ooc,
              includeBranch: opts.includeBranch,
            }
          : undefined;

      if (!opts.regenerate) {
        const trimmed = opts.text.trim();
        if (!trimmed && pending.length === 0) return;
        store.appendMessage(
          {
            id: crypto.randomUUID(),
            role: "user",
            content: trimmed || "(attachment)",
            attachments: pending.length ? pending : undefined,
            flags,
            createdAt: Date.now(),
          },
          ragExtra,
          originId,
        );
        store.clearPending();
      }

      inflight.current = true;
      const assistantId = crypto.randomUUID();
      const latestBranch = useChatStore.getState().branches[originId];
      const collection = noContext ? [] : (latestBranch?.rag ?? []);
      const query = opts.text.trim();
      const hits = noContext ? [] : retrieve(collection, query, 4);
      const ragIds = [
        ...new Set(hits.map((h) => h.source).filter(Boolean)),
      ];
      const assistantMsg: Message = {
        id: assistantId,
        role: "assistant",
        content: "",
        status: image
          ? "Stable Diffusion…"
          : agent
            ? "Agent Web Search…"
            : "Processing Prompt… 0%",
        ragIds: ragIds.length ? ragIds : undefined,
        createdAt: Date.now(),
      };
      store.appendMessage(assistantMsg, [], originId);

      const latest = useChatStore.getState().branches[originId];
      const history = (latest?.messages ?? [])
        .filter((m) => m.id !== assistantId)
        .slice(-16)
        .map((m) => ({ role: m.role, content: m.content }));

      const images = pending
        .filter((a) => a.kind === "image" && a.dataUrl)
        .map((a) => a.dataUrl!)
        .slice(0, 3);

      const oocDiagnostics = store.pendingOoc;
      store.setPendingOoc("");

      const started = performance.now();
      let first = true;
      let ttft = 0;
      let content = "";
      let reasoning = "";
      let promptTokens = 0;
      let completionTokens = 0;
      let tokenSavings = 0;
      let agentTime = 0; // mid-turn agent ops (server-measured), excluded from gen
      let model = "grok-4.5";
      let route = "";
      let context = 0;
      let notice: string | undefined;
      const think = { inThink: false, neverThink: false };

      const ac = new AbortController();
      abortRef.current = ac;
      setStreaming(true);

      // Coalesce per-token patches into one store write per frame.
      const queue = createPatchQueue((partial) =>
        useChatStore.getState().replaceMessage(assistantId, partial, originId),
      );
      const patch = queue.push;

      try {
        await streamChat(
          {
            mode,
            branchId: originId,
            messages: history,
            rag: hits.map((h) => ({ source: h.source, text: h.text })),
            images,
            includes: includes.urls,
            useAgent: agent,
            useSd: image,
            noContext,
            rare: opts.rare,
            oocDiagnostics: oocDiagnostics || undefined,
          },
          (event) => {
            if (event.type === "status") {
              if (event.model) model = event.model;
              if (event.route) route = event.route;
              if (event.context) context = event.context;
              patch({
                status: event.message,
                streamingModel: event.model || model || undefined,
                streamingRoute: event.route || route || undefined,
                streamingContext: event.context || context || undefined,
              });
            } else if (event.type === "token") {
              if (first) {
                ttft = (performance.now() - started) / 1000;
                first = false;
              }
              const split = feedThink(event.content, think);
              content += split.content;
              reasoning += split.reasoning;
              patch({
                content,
                reasoning: reasoning || undefined,
                status: content
                  ? "Streaming…"
                  : reasoning
                    ? "Reasoning…"
                    : "Streaming…",
                streamingModel: model || undefined,
                streamingRoute: route || undefined,
                streamingContext: context || undefined,
              });
            } else if (event.type === "reasoning") {
              if (first) {
                ttft = (performance.now() - started) / 1000;
                first = false;
              }
              reasoning += event.content;
              patch({
                reasoning,
                status: content ? "Streaming…" : "Reasoning…",
                streamingModel: model || undefined,
                streamingRoute: route || undefined,
                streamingContext: context || undefined,
              });
            } else if (event.type === "usage") {
              promptTokens = event.promptTokens;
              completionTokens = event.completionTokens;
              if (event.tokenSavings != null) tokenSavings = event.tokenSavings;
              if (event.agentTime != null) agentTime = event.agentTime;
              model = event.model;
            } else if (event.type === "notice") {
              notice = event.message;
            } else if (event.type === "error") {
              content = content || event.error;
              patch({ content, status: undefined });
            }
          },
          ac.signal,
        );
      } catch (err) {
        // The authoritative write happens in finally — sync the locals
        // instead of patching so a queued frame can't clobber them.
        if ((err as Error).name === "AbortError") {
          if (!content) content = "Generation stopped.";
        } else {
          const message =
            err instanceof Error ? err.message : "Something went wrong.";
          content = content || message;
        }
      } finally {
        // Land any pending frame, then write the authoritative final state.
        queue.flush();
        // Subtract server-measured agent time (NEED_SEARCH/NEED_URL/gold
        // fetches) so Tok/s measures pure token-streaming time.
        const generationTime =
          (performance.now() - started) / 1000 - agentTime;
        const tokenCount = completionTokens || estimateTokens(content);
        const metrics: StreamMetrics = {
          model,
          tokenCount,
          generationTime,
          promptTokens: promptTokens || context,
          tokenSavings,
          ttft,
        };
        useChatStore.getState().replaceMessage(
          assistantId,
          {
            content,
            reasoning: reasoning || undefined,
            metrics,
            notice,
            status: undefined,
          },
          originId,
        );
        if (ooc || /^\s*(?:OOC:|SYSTEM:|OOC>)/i.test(content)) {
          useChatStore.getState().setPendingOoc(content);
        }
        setStreaming(false);
        abortRef.current = null;
        inflight.current = false;
      }
    },
    [],
  );

  const send = useCallback(
    async (text: string) => {
      const parsed = parseComposerInput(text);
      const store = useChatStore.getState();
      const branch = store.branches[store.currentId];
      if (!branch) return;

      if (parsed.kind === "command") {
        handleLocalCommand(parsed.command, parsed.args, generate);
        return;
      }

      if (parsed.kind === "include") {
        if (!parsed.branch) {
          toast.message("Usage: \\include BRANCH your question");
          return;
        }
        if (!parsed.text && store.pendingAttachments.length === 0) {
          toast.message("Usage: \\include BRANCH your question");
          return;
        }
        await generate({
          text: parsed.text,
          includeBranch: parsed.branch,
          rare: parsed.rare,
          ooc: parsed.ooc,
        });
        return;
      }

      if (parsed.kind === "inline") {
        if (!parsed.text && store.pendingAttachments.length === 0) {
          toast.message(
            parsed.agent
              ? "Usage: \\agent your question"
              : parsed.image
                ? "Usage: \\image what to draw"
                : "Usage: \\no-context your question",
          );
          return;
        }
        if ((parsed.agent || parsed.image) && modeOf(branch) !== "assistant") {
          toast.message("Only available in assistant mode.");
          return;
        }
        await generate({
          text: parsed.text,
          agent: parsed.agent,
          image: parsed.image,
          noContext: parsed.noContext,
          rare: parsed.rare,
          ooc: parsed.ooc,
        });
        return;
      }

      await generate({
        text: parsed.text,
        agent: store.forceAgent,
        image: store.forceSd,
        noContext: false,
        rare: parsed.rare,
        ooc: parsed.ooc,
      });
    },
    [generate],
  );

  const regenerate = useCallback(async () => {
    if (inflight.current) return;
    const store = useChatStore.getState();
    const branch = store.branches[store.currentId];
    if (!branch) return;
    const last = lastUserMessage(branch.messages);
    if (!last || (!last.content && !last.attachments?.length)) {
      toast.message("Nothing to regenerate.");
      return;
    }
    const flags = last.flags;
    await generate({
      text: last.content,
      regenerate: true,
      agent: Boolean(flags?.agent || store.forceAgent),
      image: Boolean(flags?.image || store.forceSd),
      noContext: Boolean(flags?.noContext),
      includeBranch: flags?.includeBranch,
      ooc: Boolean(flags?.ooc),
    });
  }, [generate]);

  const editUser = useCallback(
    async (messageId: string, text: string) => {
      const store = useChatStore.getState();
      const branch = store.branches[store.currentId];
      if (!branch) return;
      const msg = branch.messages.find((m) => m.id === messageId);
      if (!msg || msg.role !== "user") return;
      const trimmed = text.trim();
      if (!trimmed && !msg.attachments?.length) {
        toast.message("Nothing to send.");
        return;
      }
      const nextText = trimmed || msg.content;
      const idx = branch.messages.findIndex((m) => m.id === messageId);
      const laterUsers =
        idx >= 0
          ? branch.messages.slice(idx + 1).filter((m) => m.role === "user").length
          : 0;
      if (
        laterUsers > 0 &&
        !window.confirm("Drop later turns and re-run from this message?")
      ) {
        return;
      }
      // Edit always re-runs. Abort a stuck/in-flight stream so generate()
      // cannot no-op on inflight.current after the bubble already closed.
      if (inflight.current) {
        abortRef.current?.abort();
        if (usesChatPy()) void postOp("/api/stop");
        inflight.current = false;
      }
      const n = userTurnNumber(branch.messages, messageId);
      if (n < 1) {
        toast.error("Could not find that turn.");
        return;
      }
      const flags = msg.flags;
      const result = store.editUserTurn(messageId, nextText);
      if (!result.ok) {
        toast.error(result.error);
        return;
      }
      try {
        if (usesChatPy()) {
          const op = await postOp("/api/history/edit-user", { n, text: nextText });
          if (!op.ok) {
            toast.error(op.error || "Could not edit that turn.");
            await store.hydrateFromServer();
            return;
          }
        }
        await generate({
          text: nextText,
          regenerate: true,
          agent: Boolean(flags?.agent || store.forceAgent),
          image: Boolean(flags?.image || store.forceSd),
          noContext: Boolean(flags?.noContext),
          includeBranch: flags?.includeBranch,
          ooc: Boolean(flags?.ooc),
        });
      } catch (err) {
        inflight.current = false;
        setStreaming(false);
        toast.error(
          err instanceof Error ? err.message : "Could not re-run that turn.",
        );
      }
    },
    [generate],
  );

  const illustrate = useCallback(async () => {
    const store = useChatStore.getState();
    const branch = store.branches[store.currentId];
    if (!branch || modeOf(branch) !== "story") {
      toast.message("Scene illustrate is for story mode.");
      return;
    }
    const hasBeat = [...branch.messages]
      .reverse()
      .some((m) => m.role === "assistant" && Boolean(m.content?.trim()));
    if (!hasBeat) {
      toast.message("Play a beat first.");
      return;
    }
    await generate({
      text: "Illustrate the current scene.",
      image: true,
      illustrateScene: true,
      noContext: true,
    });
  }, [generate]);

  return { send, stop, regenerate, editUser, illustrate, streaming };
}

function handleLocalCommand(
  command: string,
  args: string,
  generate: (opts: GenerateOpts) => Promise<void>,
) {
  const store = useChatStore.getState();
  const branch = store.branches[store.currentId];

  switch (command) {
    case "help":
      toast.message(SLASH_HELP.map((row) => `${row.cmd} — ${row.hint}`).join("\n"));
      return;
    case "turn":
      toast.message(`Turn ${turnCount(branch?.messages ?? [])}`);
      return;
    case "history": {
      const n = Math.max(1, Number.parseInt(args, 10) || 5);
      const lines = lastUserInputs(branch?.messages ?? [], n);
      toast.message(
        lines.length
          ? lines.map((t, i) => `${i + 1}. ${t}`).join("\n")
          : "No user turns yet.",
      );
      return;
    }
    case "branch": {
      if (!args.trim()) {
        toast.message(
          `Branches: ${Object.keys(store.branches).sort().join(", ")}`,
        );
        return;
      }
      const result = store.createBranch(args.trim());
      if (result.ok) toast.success(`Branched to ${result.id}`);
      else toast.error(result.error);
      return;
    }
    case "reset": {
      const result = store.resetBranch();
      if (result.ok) toast.success(`Reset '${store.currentId}'.`);
      else toast.error(result.error);
      return;
    }
    case "delete-last": {
      const result = store.deleteLastTurn();
      if (result.ok) toast.success("Deleted last turn.");
      else toast.message(result.error);
      return;
    }
    case "rewind": {
      const n = Number.parseInt(args, 10);
      const result = store.rewindTo(n);
      if (result.ok) toast.success(`Rewound to turn ${n}.`);
      else toast.error(result.error);
      return;
    }
    case "dbranch": {
      const result = store.deleteBranch(args.trim());
      if (result.ok) toast.success(`Deleted '${args.trim()}'.`);
      else toast.error(result.error);
      return;
    }
    case "regenerate": {
      const last = lastUserMessage(branch?.messages ?? []);
      if (!last || (!last.content && !last.attachments?.length)) {
        toast.message("Nothing to regenerate.");
        return;
      }
      const flags = last.flags;
      void generate({
        text: last.content,
        regenerate: true,
        agent: Boolean(flags?.agent || store.forceAgent),
        image: Boolean(flags?.image || store.forceSd),
        noContext: Boolean(flags?.noContext),
        includeBranch: flags?.includeBranch,
        ooc: Boolean(flags?.ooc),
      });
      return;
    }
    default:
      return;
  }
}

type GenerateOpts = {
  text: string;
  regenerate?: boolean;
  agent?: boolean;
  image?: boolean;
  illustrateScene?: boolean;
  noContext?: boolean;
  rare?: string[];
  ooc?: boolean;
  includeBranch?: string;
};

async function generateViaChatPy(
  opts: GenerateOpts,
  inflight: { current: boolean },
  abortRef: { current: AbortController | null },
  setStreaming: (v: boolean) => void,
) {
  const store = useChatStore.getState();
  const originId = store.currentId;
  const branch = store.branches[originId];
  if (!branch) return;

  if (opts.regenerate) store.popLastAssistant();

  const mode = modeOf(branch);
  const agent = Boolean(opts.agent) && mode === "assistant";
  const useSd =
    Boolean(opts.image) &&
    (mode === "assistant" || Boolean(opts.illustrateScene));
  const noContext = Boolean(opts.noContext);
  const pending = opts.regenerate
    ? lastUserMessage(useChatStore.getState().branches[originId]?.messages ?? [])
        ?.attachments ?? []
    : store.pendingAttachments;
  // Videos and audio radio-selected in the sidebar library ride along as
  // attachment records; fresh drops win dedupe so nothing is sent twice.
  // Regenerate replays the recorded turn attachments, selection excluded.
  const videoState = useVideoStore.getState();
  const pendingVideoIds = new Set(
    pending.filter((a) => a.kind === "video").map((a) => a.videoId),
  );
  const libraryVideos: Attachment[] = videoState.videos
    .filter((v) => videoState.selected.includes(v.videoId))
    .filter((v) => !pendingVideoIds.has(v.videoId))
    .map((v) => ({
      id: `lib-${v.videoId}`,
      name: v.name,
      mime: v.mime,
      kind: "video" as const,
      videoId: v.videoId,
      size: v.size,
    }));
  const audioState = useAudioStore.getState();
  const pendingAudioIds = new Set(
    pending.filter((a) => a.kind === "audio").map((a) => a.audioId),
  );
  const libraryAudios: Attachment[] = audioState.audios
    .filter((a) => audioState.selected.includes(a.audioId))
    .filter((a) => !pendingAudioIds.has(a.audioId))
    .map((a) => ({
      id: `lib-${a.audioId}`,
      name: a.name,
      mime: a.mime,
      kind: "audio" as const,
      audioId: a.audioId,
      size: a.size,
    }));
  const turnAttachments: Attachment[] = [
    ...pending,
    ...libraryVideos,
    ...libraryAudios,
  ];
  const flags: TurnFlags | undefined =
    agent || useSd || noContext || opts.ooc || opts.includeBranch
      ? {
          agent,
          image: useSd,
          noContext,
          ooc: opts.ooc,
          includeBranch: opts.includeBranch,
        }
      : undefined;

  if (!opts.regenerate) {
    const trimmed = opts.text.trim();
    if (!trimmed && turnAttachments.length === 0) return;
    store.appendMessage(
      {
        id: crypto.randomUUID(),
        role: "user",
        content: trimmed || "(attachment)",
        attachments: turnAttachments.length ? turnAttachments : undefined,
        flags,
        createdAt: Date.now(),
      },
      [],
      originId,
    );
    store.clearPending();
  }

  inflight.current = true;
  const assistantId = crypto.randomUUID();
  store.appendMessage(
    {
      id: assistantId,
      role: "assistant",
      content: "",
      status: useSd
        ? "Stable Diffusion…"
        : agent
          ? "Agent Web Search…"
          : "RAG Processing…",
      createdAt: Date.now(),
    },
    [],
    originId,
  );

  const images = pending
    .filter((a) => a.kind === "image" && a.dataUrl)
    .map((a) => a.dataUrl!)
    .slice(0, 3);
  const files = pending
    .filter((a) => a.kind === "text" && a.text)
    .map((a) => ({ name: a.name, text: a.text! }));

  const started = performance.now();
  let first = true;
  let ttft = 0;
  let content = "";
  let reasoning = "";
  let promptTokens = 0;
  let completionTokens = 0;
  let tokenSavings = 0;
  let agentTime = 0; // mid-turn agent ops (server-measured), excluded from gen
  let model = "";
  let route = "";
  let context = 0;
  let notice: string | undefined;
  let recalling = false;
  let recalled: string[] = [];
  let searched: string[] = [];
  let scraped: string[] = [];
  let ragIds: string[] = [];
  let attachments: Attachment[] = [];
  const think = { inThink: false, neverThink: false };

  const ac = new AbortController();
  abortRef.current = ac;
  setStreaming(true);
  // Coalesce per-token patches into one store write per frame.
  const queue = createPatchQueue((partial) =>
    useChatStore.getState().replaceMessage(assistantId, partial, originId),
  );
  const patch = queue.push;

  try {
    await streamSse(
      `${chatPyOrigin()}/api/chat`,
      {
        text: opts.text,
        regenerate: Boolean(opts.regenerate),
        useAgent: agent,
        useSd,
        illustrateScene: Boolean(opts.illustrateScene),
        noContext,
        rare: opts.rare,
        includeBranch: opts.includeBranch,
        images,
        files,
        attachments: turnAttachments.map((a) => ({
          id: a.id,
          name: a.name,
          mime: a.mime,
          kind: a.kind,
          size: a.size,
          videoId: a.kind === "video" ? a.videoId : undefined,
          audioId: a.kind === "audio" ? a.audioId : undefined,
          text: a.kind === "text" ? a.text : undefined,
          // dataUrl stays in `images` for vision; pickling it truncates history.
          dataUrl: a.kind === "image" ? a.dataUrl : undefined,
        })),
      },
      (event) => {
        if (event.type === "documents") {
          window.dispatchEvent(new Event("spur-documents"));
        } else if (event.type === "rag") {
          if (event.ids?.length) {
            ragIds = event.ids;
            patch({ ragIds });
          }
        } else if (event.type === "status") {
          if (event.model) model = event.model;
          if (event.route) route = event.route;
          if (event.context) context = event.context;
          recalling = /Recalling Documents?/i.test(event.message || "");
          if (event.recalled?.length) recalled = event.recalled;
          if (event.searched?.length) searched = event.searched;
          if (event.scraped?.length) scraped = event.scraped;
          patch({
            status: event.message,
            streamingModel: recalling ? undefined : event.model || model || undefined,
            streamingRoute: recalling ? undefined : event.route || route || undefined,
            streamingContext: recalling ? undefined : event.context || context || undefined,
            recalled: recalled.length ? recalled : undefined,
            searched: searched.length ? searched : undefined,
            scraped: scraped.length ? scraped : undefined,
          });
        } else if (event.type === "token") {
          if (first) {
            ttft = (performance.now() - started) / 1000;
            first = false;
          }
          const split = feedThink(event.content, think);
          content += split.content;
          reasoning += split.reasoning;
          patch({
            content,
            reasoning: reasoning || undefined,
            ...(recalling
              ? {}
              : {
                  status: content
                    ? "Streaming…"
                    : reasoning
                      ? "Reasoning…"
                      : "Streaming…",
                  streamingModel: model || undefined,
                  streamingRoute: route || undefined,
                  streamingContext: context || undefined,
                }),
          });
        } else if (event.type === "reasoning") {
          if (first) {
            ttft = (performance.now() - started) / 1000;
            first = false;
          }
          reasoning += event.content;
          patch({
            reasoning,
            ...(recalling
              ? {}
              : {
                  status: content ? "Streaming…" : "Reasoning…",
                  streamingModel: model || undefined,
                  streamingRoute: route || undefined,
                  streamingContext: context || undefined,
                }),
          });
        } else if (event.type === "image") {
          if (event.dataUrl) {
            attachments = [
              ...attachments.filter((a) => a.name !== event.name),
              {
                id: crypto.randomUUID(),
                name: event.name || "image.png",
                mime: event.mime || "image/png",
                kind: "image" as const,
                dataUrl: event.dataUrl,
                size: event.size || 0,
                prompt: event.prompt || undefined,
                negative: event.negative || undefined,
              },
            ];
            patch({ attachments });
          }
        } else if (event.type === "usage") {
          promptTokens = event.promptTokens;
          completionTokens = event.completionTokens;
          if (event.tokenSavings != null) tokenSavings = event.tokenSavings;
          if (event.agentTime != null) agentTime = event.agentTime;
          model = event.model;
        } else if (event.type === "notice") {
          notice = event.message;
        } else if (event.type === "error") {
          content = content || event.error;
          patch({ content, status: undefined });
        }
      },
      ac.signal,
    );
  } catch (err) {
    // The authoritative write happens in finally — sync the locals
    // instead of patching so a queued frame can't clobber them.
    if ((err as Error).name === "AbortError") {
      if (!content) content = "Generation stopped.";
    } else {
      const message = err instanceof Error ? err.message : "Something went wrong.";
      content = content || message;
    }
  } finally {
    // Land any pending frame, then write the authoritative final state.
    queue.flush();
    // Subtract server-measured agent time (NEED_SEARCH/NEED_URL/gold
    // fetches) so Tok/s measures pure token-streaming time.
    const generationTime = (performance.now() - started) / 1000 - agentTime;
    const tokenCount = completionTokens || estimateTokens(content);
    const ids = [...new Set([...ragIds, ...recalled])];
    useChatStore.getState().replaceMessage(
      assistantId,
      {
        content,
        reasoning: reasoning || undefined,
        metrics: {
          model,
          tokenCount,
          generationTime,
          promptTokens: promptTokens || context,
          tokenSavings,
          ttft,
        },
        ...(recalled.length ? { recalled } : {}),
        ...(searched.length ? { searched } : {}),
        ...(scraped.length ? { scraped } : {}),
        ...(ids.length ? { ragIds: ids } : {}),
        ...(attachments.length ? { attachments } : {}),
        notice,
        status: undefined,
      },
      originId,
    );
    setStreaming(false);
    abortRef.current = null;
    inflight.current = false;
  }
}
