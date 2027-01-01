export type Mode = "assistant" | "story";
export type Role = "user" | "assistant";

export type Attachment = {
  id: string;
  name: string;
  mime: string;
  kind: "image" | "text" | "video" | "audio";
  text?: string;
  dataUrl?: string;
  /** Server-stored video reference (kind: "video"); bytes never travel. */
  videoId?: string;
  /** Server-stored audio reference (kind: "audio"); bytes never travel. */
  audioId?: string;
  /** Runtime object URL for the composer chip preview; never persisted. */
  localUrl?: string;
  size: number;
  prompt?: string;
  negative?: string;
};

export type StreamMetrics = {
  model: string;
  tokenCount: number;
  generationTime: number;
  promptTokens: number;
  tokenSavings: number;
  ttft: number;
};

export type TurnFlags = {
  agent?: boolean;
  image?: boolean;
  noContext?: boolean;
  ooc?: boolean;
  includeBranch?: string;
};

export type Message = {
  id: string;
  role: Role;
  content: string;
  reasoning?: string;
  attachments?: Attachment[];
  metrics?: StreamMetrics;
  /** Server-side annotation: reply stopped at the completion-token cap. */
  notice?: string;
  flags?: TurnFlags;
  status?: string;
  /** Quiet model label next to Processing Prompt / Streaming once picked. */
  streamingModel?: string;
  /** Orchestrator role: story, nsfw, coding, agent, … */
  streamingRoute?: string;
  /** Packed prompt size (tokens) next to Processing Prompt / Streaming. */
  streamingContext?: number;
  /** Basenames fetched via NEED_GOLD this turn. */
  recalled?: string[];
  /** Web queries run via NEED_SEARCH this turn. */
  searched?: string[];
  /** Page URLs scraped via NEED_URL this turn. */
  scraped?: string[];
  /** Gold/cabinet filenames used as RAG this turn (deletable from Documents). */
  ragIds?: string[];
  /** Turn-collection parent ids (`collection:id`) so rewind can purge them. */
  ragEntryIds?: string[];
  createdAt: number;
};

export type RagChunk = {
  id: string;
  source: string;
  text: string;
};

export type Branch = {
  id: string;
  name: string;
  mode: Mode;
  locked: boolean;
  messages: Message[];
  rag: RagChunk[];
  createdAt: number;
  updatedAt: number;
};

export type ChatSnapshot = {
  currentId: string;
  branches: Record<string, Branch>;
  pendingAttachments: Attachment[];
  forceAgent: boolean;
  forceSd: boolean;
  sdEnabled: boolean;
  needsSetup: boolean;
  pendingOoc: string;
};
