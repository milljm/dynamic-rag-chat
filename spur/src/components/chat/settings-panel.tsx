import { useEffect, useRef, useState } from "react";
import { RefreshCw, Settings2, X } from "lucide-react";
import { toast } from "sonner";
import {
  canonicalModelId,
  dedupeModelRows,
  fetchSettings,
  hostForRole,
  normalizeHost,
  pingSettings,
  pingSd,
  saveSettings,
  uniqueRoleHosts,
  ROUTE_GROUPS,
  GENERATOR_TUNING,
  PRE_TUNING,
  ROUTE_TUNING,
  type ModelInfo,
  type PingResult,
  type SettingsKey,
  type SettingsValues,
  type TuningKeys,
} from "@/lib/chat/settings";
import {
  REASONING_LEVELS,
  isReasoningLevel,
  reasoningIndex,
} from "@/lib/chat/settings-hosts";
import { Slider } from "@/components/ui/slider";
import { useBehaviors } from "@/lib/chat/behaviors";
import { SETTINGS_SAVED_EVENT } from "@/lib/chat/character-sheet";
import { usesChatPy } from "@/lib/chat/remote";
import { useChatStore } from "@/lib/chat/store";
import { cn } from "@/lib/utils";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Switch } from "@/components/ui/switch";

const fieldClass =
  "flex h-10 w-full rounded-sm bg-secondary px-3 text-sm text-foreground shadow-[var(--shadow-border)] transition-[box-shadow] duration-150 placeholder:text-muted-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/70 disabled:cursor-not-allowed disabled:opacity-50";

const fieldLabelClass =
  "text-[11px] font-medium uppercase tracking-wide text-muted-foreground";

const fieldLabelAccentClass =
  "text-[11px] font-medium uppercase tracking-wide text-route";

const modelLabelClass =
  "font-display text-[11px] font-semibold uppercase tracking-[0.32em] text-route";

type Catalog = {
  models: string[];
  details: ModelInfo[];
  note: string;
  ok: boolean;
};

const EMPTY_CATALOG: Catalog = {
  models: [],
  details: [],
  note: "",
  ok: false,
};

function catalogFromPing(ping: PingResult): Catalog {
  const rows = dedupeModelRows(
    ping.details?.length
      ? ping.details
      : ping.models.map((id) => ({ id, loaded: null as boolean | null })),
  )
    .slice()
    .sort((a, b) => {
      if (Boolean(a.loaded) !== Boolean(b.loaded)) return a.loaded ? -1 : 1;
      return a.id.localeCompare(b.id);
    });
  const hot = rows.filter((row) => row.loaded).length;
  return {
    models: rows.map((row) => row.id),
    details: rows,
    note: ping.knows_loaded
      ? `${hot} loaded · ${rows.length} downloaded`
      : `${rows.length} models`,
    ok: true,
  };
}

function failedCatalog(error: string): Catalog {
  return { models: [], details: [], note: error, ok: false };
}

function Field({
  label,
  labelClass = fieldLabelClass,
  hint,
  children,
}: {
  label: string;
  labelClass?: string;
  hint?: string;
  children: React.ReactNode;
}) {
  return (
    <label className="grid gap-1">
      <span className={labelClass}>
        {label}
      </span>
      {children}
      {hint ? (
        <span className="text-[11px] text-muted-foreground">{hint}</span>
      ) : null}
    </label>
  );
}

function BehaviorRow({
  id,
  label,
  hint,
  checked,
  onCheckedChange,
}: {
  id: string;
  label: string;
  hint: string;
  checked: boolean;
  onCheckedChange: (checked: boolean) => void;
}) {
  return (
    <div className="flex items-start justify-between gap-4">
      <label htmlFor={id} className="grid cursor-pointer gap-1">
        <span className="text-xs font-medium text-foreground">{label}</span>
        <span className="text-[11px] leading-snug text-muted-foreground">
          {hint}
        </span>
      </label>
      <Switch id={id} checked={checked} onCheckedChange={onCheckedChange} />
    </div>
  );
}

function ModelSelect({
  value,
  onChange,
  models,
  details,
  emptyLabel,
  required,
}: {
  value: string;
  onChange: (next: string) => void;
  models: string[];
  details: ModelInfo[];
  emptyLabel?: string;
  required?: boolean;
}) {
  const raw: ModelInfo[] = details.length
    ? details
    : models.map((id) => ({ id, loaded: null }));
  const info = dedupeModelRows(raw);
  const ids = info.map((row) => row.id);
  const selectValue = canonicalModelId(value, ids);
  if (selectValue && !ids.some((id) => id.toLowerCase() === selectValue.toLowerCase())) {
    info.unshift({ id: selectValue, loaded: null });
  }
  const onChangeRef = useRef(onChange);
  onChangeRef.current = onChange;
  useEffect(() => {
    if (selectValue && selectValue !== value) onChangeRef.current(selectValue);
  }, [selectValue, value]);
  if (info.length === 0) {
    return (
      <Input
        value={value}
        onChange={(e) => onChange(e.target.value)}
        placeholder={emptyLabel}
        spellCheck={false}
      />
    );
  }
  const knows = info.some((row) => row.loaded === true || row.loaded === false);
  const hot = info.filter((row) => row.loaded);
  const rest = info.filter((row) => !row.loaded);
  const renderOption = (row: ModelInfo) => (
    <option key={row.id} value={row.id}>
      {row.loaded ? `● ${row.id}` : row.id}
    </option>
  );
  return (
    <select
      className={cn(fieldClass, "appearance-auto")}
      value={selectValue}
      onChange={(e) => onChange(e.target.value)}
    >
      {emptyLabel ? <option value="">{emptyLabel}</option> : null}
      {required && !value ? (
        <option value="" disabled>
          Select a model…
        </option>
      ) : null}
      {knows ? (
        <>
          {hot.length ? (
            <optgroup label="Loaded">{hot.map(renderOption)}</optgroup>
          ) : null}
          {rest.length ? (
            <optgroup label="Downloaded">{rest.map(renderOption)}</optgroup>
          ) : null}
        </>
      ) : (
        info.map(renderOption)
      )}
    </select>
  );
}

function fmtKnob(value: number): string {
  return (Math.round(value * 100) / 100).toFixed(2);
}

function numFrom(raw: string | undefined, fallback: number): number {
  const parsed = Number(raw);
  return Number.isFinite(parsed) ? parsed : fallback;
}

function SliderRow({
  label,
  display,
  min,
  max,
  step,
  value,
  onChange,
  ticks,
}: {
  label: string;
  display: string;
  min: number;
  max: number;
  step: number;
  value: number;
  onChange: (next: number) => void;
  ticks?: string[];
}) {
  return (
    <div className="grid gap-1">
      <div className="flex items-baseline justify-between gap-2">
        <span className={fieldLabelClass}>{label}</span>
        <span className="font-mono text-[11px] text-muted-foreground">
          {display}
        </span>
      </div>
      <Slider
        aria-label={label}
        value={[value]}
        min={min}
        max={max}
        step={step}
        onValueChange={(next) => {
          const first = next[0];
          if (typeof first === "number") onChange(first);
        }}
      />
      {ticks ? (
        <div className="flex justify-between text-[10px] uppercase tracking-wide text-muted-foreground">
          {ticks.map((tick) => (
            <span key={tick}>{tick}</span>
          ))}
        </div>
      ) : null}
    </div>
  );
}

/** One-frame-every-N-seconds slider for video analysis (vision route).
 *  Density is bounded server-side by the max_frames budget, which always
 *  stretches the interval to keep coverage over the WHOLE video. */
function VideoSamplingSlider({
  values,
  patch,
}: {
  values: SettingsValues;
  patch: (key: SettingsKey, value: string) => void;
}) {
  const seconds = Math.min(
    10,
    Math.max(1, Math.round(numFrom(values.video_every_n_seconds, 5))),
  );
  return (
    <SliderRow
      label="Video sampling"
      display={`every ${seconds}s · ${(1 / seconds).toFixed(2)} fps`}
      min={1}
      max={10}
      step={1}
      value={seconds}
      onChange={(v) => patch("video_every_n_seconds", String(v))}
    />
  );
}

/** Seconds-per-chunk slider for audio analysis (audio route).
 *  30 s is Qwen2-Audio's native Whisper-encoder window: longer chunks are
 *  truncated by the encoder, shorter ones starve the model of context.
 *  The server re-clamps to [5, 30] regardless of what is sent. */
function AudioChunkingSlider({
  values,
  patch,
}: {
  values: SettingsValues;
  patch: (key: SettingsKey, value: string) => void;
}) {
  const seconds = Math.min(
    30,
    Math.max(5, Math.round(numFrom(values.audio_chunk_seconds, 30))),
  );
  return (
    <SliderRow
      label="Audio chunking"
      display={`${seconds}s per chunk`}
      min={5}
      max={30}
      step={5}
      value={seconds}
      onChange={(v) => patch("audio_chunk_seconds", String(v))}
    />
  );
}

/** Temperature / top_p / reasoning-effort sliders below one model. */
function ModelTuning({
  keys,
  values,
  effective,
  patch,
}: {
  keys: TuningKeys;
  values: SettingsValues;
  effective: SettingsValues | null;
  patch: (key: SettingsKey, value: string) => void;
}) {
  const temp = numFrom(values[keys.temp], numFrom(effective?.[keys.temp], 1));
  const topp = numFrom(values[keys.topp], numFrom(effective?.[keys.topp], 0.95));
  const effort = (values[keys.effort] ?? "").trim().toLowerCase();
  const known = isReasoningLevel(effort);
  const stop = reasoningIndex(effort);
  return (
    <div className="grid gap-2.5 rounded-sm bg-secondary/60 p-2.5 shadow-[var(--shadow-border)]">
      <div className="grid grid-cols-2 gap-3">
        <SliderRow
          label="Temp"
          display={fmtKnob(temp)}
          min={0}
          max={2}
          step={0.05}
          value={temp}
          onChange={(v) => patch(keys.temp, fmtKnob(v))}
        />
        <SliderRow
          label="Top P"
          display={fmtKnob(topp)}
          min={0}
          max={1}
          step={0.01}
          value={topp}
          onChange={(v) => patch(keys.topp, fmtKnob(v))}
        />
      </div>
      <SliderRow
        label="Reasoning"
        display={`${REASONING_LEVELS[stop] ?? "max"}${known ? "" : " · default"}`}
        min={0}
        max={2}
        step={1}
        value={stop}
        onChange={(next) =>
          patch(keys.effort, REASONING_LEVELS[next] ?? "max")
        }
        ticks={[...REASONING_LEVELS]}
      />
    </div>
  );
}

export function SettingsButton({ streaming }: { streaming: boolean }) {
  const needsSetup = useChatStore((s) => s.needsSetup);
  const [open, setOpen] = useState(false);
  const openedOnce = useRef(false);
  useEffect(() => {
    if (needsSetup && !openedOnce.current) {
      openedOnce.current = true;
      setOpen(true);
    }
  }, [needsSetup]);
  if (!usesChatPy()) return null;
  return (
    <>
      <Button
        type="button"
        variant="ghost"
        size="icon-sm"
        aria-label="Settings"
        title="Settings"
        onClick={() => setOpen(true)}
      >
        <Settings2 className="size-4" />
      </Button>
      {open ? (
        <SettingsPanel streaming={streaming} onClose={() => setOpen(false)} />
      ) : null}
    </>
  );
}

function SettingsPanel({
  streaming,
  onClose,
}: {
  streaming: boolean;
  onClose: () => void;
}) {
  const [values, setValues] = useState<SettingsValues | null>(null);
  const [effective, setEffective] = useState<SettingsValues | null>(null);
  const [catalogs, setCatalogs] = useState<Record<string, Catalog>>({});
  const [pingNote, setPingNote] = useState("");
  const [sdNote, setSdNote] = useState("");
  const [sdModels, setSdModels] = useState<string[]>([]);
  const [saving, setSaving] = useState(false);
  const [pinging, setPinging] = useState(false);
  const [sdPinging, setSdPinging] = useState(false);

  function patch(key: SettingsKey, value: string) {
    setValues((prev) => (prev ? { ...prev, [key]: value } : prev));
  }

  function catalogFor(roleServer: string): Catalog {
    const host = hostForRole(roleServer, values?.llm_server || "");
    return (host && catalogs[host]) || EMPTY_CATALOG;
  }

  function storeCatalog(host: string, catalog: Catalog) {
    const key = normalizeHost(host);
    if (!key) return;
    setCatalogs((prev) => ({ ...prev, [key]: catalog }));
    if (key === normalizeHost(values?.llm_server || host)) {
      setPingNote(catalog.note);
    }
  }

  const [behaviors, setBehaviors] = useBehaviors();

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const payload = await fetchSettings();
        if (cancelled) return;
        const merged = { ...payload.effective, ...payload.values };
        merged.llm_server = payload.values.llm_server || payload.effective.llm_server;
        merged.api_key = payload.values.api_key || payload.effective.api_key || "none";
        merged.model = payload.values.model || payload.effective.model;
        merged.pre_llm = payload.values.pre_llm || payload.effective.pre_llm;
        merged.embedding_llm =
          payload.values.embedding_llm || payload.effective.embedding_llm;
        setValues(merged);
        setEffective(payload.effective);
        const hosts = uniqueRoleHosts(merged);
        const results = await Promise.all(
          hosts.map(async (host) => {
            const ping = await pingSettings(host, merged.api_key);
            return { host, ping };
          }),
        );
        if (cancelled) return;
        const next: Record<string, Catalog> = {};
        for (const { host, ping } of results) {
          next[normalizeHost(host)] = ping.ok
            ? catalogFromPing(ping)
            : failedCatalog(ping.error || "unreachable");
        }
        setCatalogs(next);
        const main = next[normalizeHost(merged.llm_server)];
        if (main) setPingNote(main.note);
        if (merged.sd_server) {
          const sd = await pingSd(merged.sd_server);
          if (cancelled) return;
          if (sd.ok) {
            setSdModels(sd.models);
            setSdNote(
              sd.current
                ? `${sd.models.length} checkpoints · loaded`
                : `${sd.models.length} checkpoints`,
            );
            if (sd.current && !merged.sd_model) {
              setValues((prev) =>
                prev ? { ...prev, sd_model: sd.current || "" } : prev,
              );
            }
          } else {
            setSdNote(sd.error || "unreachable");
          }
        }
      } catch (err) {
        if (!cancelled) toast.error(String(err));
      }
    })();
    return () => {
      cancelled = true;
    };
  }, []);

  async function onPing(
    host = values?.llm_server,
    key = values?.api_key,
    noisy = true,
  ) {
    if (!host) return;
    const isMain = normalizeHost(host) === normalizeHost(values?.llm_server || host);
    if (isMain) setPinging(true);
    try {
      const ping = await pingSettings(host, key || "none");
      if (ping.ok) {
        storeCatalog(host, catalogFromPing(ping));
        if (noisy) {
          const hot = (ping.loaded || []).length;
          toast.success(
            ping.knows_loaded
              ? `Reachable — ${hot} loaded · ${ping.models.length} downloaded`
              : `Reachable — ${ping.models.length} models`,
          );
        }
      } else {
        storeCatalog(host, failedCatalog(ping.error || "unreachable"));
        if (noisy) toast.error(ping.error || "Server did not answer");
      }
    } finally {
      if (isMain) setPinging(false);
    }
  }

  function onRoleServerBlur(host: string) {
    const trimmed = host.trim();
    if (!trimmed) return;
    void onPing(trimmed, values?.api_key, false);
  }

  async function onSdPing() {
    if (!values?.sd_server) return;
    setSdPinging(true);
    try {
      const ping = await pingSd(values.sd_server);
      if (ping.ok) {
        setSdModels(ping.models);
        setSdNote(
          ping.current
            ? `${ping.models.length} checkpoints · loaded`
            : `${ping.models.length} checkpoints`,
        );
        if (ping.current && !values.sd_model) {
          patch("sd_model", ping.current);
        }
        toast.success(`Automatic1111 — ${ping.models.length} checkpoints`);
      } else {
        setSdNote(ping.error || "unreachable");
        toast.error(ping.error || "Stable Diffusion did not answer");
      }
    } finally {
      setSdPinging(false);
    }
  }

  async function onSave() {
    if (!values) return;
    if (streaming) {
      toast.error("Wait for the current turn to finish.");
      return;
    }
    setSaving(true);
    try {
      const result = await saveSettings(values);
      if (!result.ok) {
        toast.error(result.error || "Save failed");
        return;
      }
      setValues({ ...result.effective, ...result.values });
      setEffective(result.effective);
      toast.success(result.message || "Saved. Next turn uses these models.");
      await useChatStore.getState().hydrateFromServer();
      window.dispatchEvent(new Event(SETTINGS_SAVED_EVENT));
      onClose();
    } catch (err) {
      toast.error(String(err));
    } finally {
      setSaving(false);
    }
  }

  const mainCat = catalogFor("");
  const preCat = catalogFor(values?.pre_server || "");
  const embedCat = catalogFor(values?.embedding_server || "");

  return (
    <div className="fixed inset-0 z-[60] flex justify-end">
      <button
        type="button"
        className="absolute inset-0 bg-background/50"
        aria-label="Close settings"
        onClick={onClose}
      />
      <aside
        role="dialog"
        aria-labelledby="spur-settings-title"
        className="relative flex h-full w-full max-w-md flex-col border-l border-border bg-card paper shadow-[var(--shadow-border)]"
      >
        <header className="flex items-center gap-2 border-b border-border px-4 py-3">
          <h2 id="spur-settings-title" className="flex-1 text-sm font-medium">
            Settings
          </h2>
          <Button
            type="button"
            variant="ghost"
            size="icon-sm"
            aria-label="Close"
            onClick={onClose}
          >
            <X className="size-4" />
          </Button>
        </header>

        <div className="min-h-0 flex-1 overflow-y-auto px-4 py-4">
          <div className="grid gap-5">
            <details>
              <summary className="spur-sep cursor-pointer text-[11px] font-medium uppercase tracking-wide">
                Behaviors
              </summary>
              <div className="mt-3 grid gap-3">
                <BehaviorRow
                  id="spur-behavior-clear-screen"
                  label="Clear Screen"
                  hint="When I send, push my message to the top of the thread."
                  checked={behaviors.clearScreen}
                  onCheckedChange={(checked) =>
                    setBehaviors({ clearScreen: checked })
                  }
                />
                <BehaviorRow
                  id="spur-behavior-auto-scroll"
                  label="Auto Scroll"
                  hint="Follow the assistant's reply while it generates."
                  checked={behaviors.autoScroll}
                  onCheckedChange={(checked) =>
                    setBehaviors({ autoScroll: checked })
                  }
                />
              </div>
            </details>

            {!values ? (
              <p className="text-xs text-muted-foreground">Loading…</p>
            ) : (
              <>
                <details className="border-t border-border pt-3">
                  <summary className="spur-sep cursor-pointer text-[11px] font-medium uppercase tracking-wide">
                    Required Models
                  </summary>
                  <div className="mt-3 grid gap-3">
                    <div className="grid gap-1">
                      <div className="flex items-center justify-between gap-2">
                        <span className={fieldLabelAccentClass}>
                          Server URL
                        </span>
                        <Button
                          type="button"
                          variant="ghost"
                          size="icon-sm"
                          className="-mr-1.5"
                          aria-label="Refresh models"
                          title="Refresh models"
                          disabled={pinging || !values.llm_server}
                          onClick={() => void onPing()}
                        >
                          <RefreshCw
                            className={cn(pinging && "animate-spin")}
                          />
                        </Button>
                      </div>
                      <Input
                        value={values.llm_server}
                        onChange={(e) => patch("llm_server", e.target.value)}
                        onBlur={(e) => {
                          if (e.target.value)
                            void onPing(
                              e.target.value,
                              values.api_key,
                              false,
                            );
                        }}
                        placeholder="http://127.0.0.1:1234/v1"
                        autoComplete="off"
                        spellCheck={false}
                      />
                      <span className="text-[11px] text-muted-foreground">
                        {pingNote || "OpenAI-compatible (LM Studio / Ollama)"}
                      </span>
                    </div>
                    <Field
                      label="API key"
                      labelClass={fieldLabelAccentClass}
                    >
                      <Input
                        type="password"
                        value={values.api_key}
                        onChange={(e) => patch("api_key", e.target.value)}
                        autoComplete="off"
                      />
                    </Field>
                  </div>

              <div className="grid gap-3">
                <Field
                  label="Generator"
                  labelClass={fieldLabelAccentClass}
                  hint="Uses the server above"
                >
                  <ModelSelect
                    required
                    value={values.model}
                    onChange={(v) => patch("model", v)}
                    models={mainCat.models}
                    details={mainCat.details}
                  />
                </Field>
                <ModelTuning
                  keys={GENERATOR_TUNING}
                  values={values}
                  effective={effective}
                  patch={patch}
                />
                <div className="grid gap-1.5">
                  <span className={fieldLabelAccentClass}>Pre-conditioner</span>
                  <ModelSelect
                    required
                    value={values.pre_llm}
                    onChange={(v) => patch("pre_llm", v)}
                    models={preCat.models}
                    details={preCat.details}
                  />
                  <Input
                    value={values.pre_server}
                    onChange={(e) => patch("pre_server", e.target.value)}
                    onBlur={(e) => onRoleServerBlur(e.target.value)}
                    placeholder="same server"
                    spellCheck={false}
                  />
                  {values.pre_server && preCat.note ? (
                    <span className="text-[11px] text-muted-foreground">
                      {preCat.note}
                    </span>
                  ) : (
                    <span className="text-[11px] text-muted-foreground">
                      Blank server inherits the generator server
                    </span>
                  )}
                </div>
                <ModelTuning
                  keys={PRE_TUNING}
                  values={values}
                  effective={effective}
                  patch={patch}
                />
                <div className="grid gap-1.5">
                  <span className={fieldLabelAccentClass}>Embeddings</span>
                  <ModelSelect
                    required
                    value={values.embedding_llm}
                    onChange={(v) => patch("embedding_llm", v)}
                    models={embedCat.models}
                    details={embedCat.details}
                  />
                  <Input
                    value={values.embedding_server}
                    onChange={(e) => patch("embedding_server", e.target.value)}
                    onBlur={(e) => onRoleServerBlur(e.target.value)}
                    placeholder="same server"
                    spellCheck={false}
                  />
                  {values.embedding_server && embedCat.note ? (
                    <span className="text-[11px] text-muted-foreground">
                      {embedCat.note}
                    </span>
                  ) : (
                    <span className="text-[11px] text-muted-foreground">
                      Blank server inherits the generator server
                    </span>
                  )}
                </div>
              </div>
              </details>

              <details className="border-t border-border pt-3">
                <summary className="spur-sep cursor-pointer text-[11px] font-medium uppercase tracking-wide">
                  Route Models
                </summary>
                <p className="mt-2 text-[11px] text-muted-foreground">
                  Blank inherits the generator. Vision, agent, and polisher stay
                  unset unless you pick one. Unset polisher skips the extra
                  generation pass. Each dropdown lists models from that row's
                  server.
                </p>
                <div className="mt-3 grid gap-4">
                  {ROUTE_GROUPS.map((group, gi) => (
                    <div
                      key={group.title}
                      className={
                        gi > 0
                          ? "mt-1 border-t border-border pt-4"
                          : undefined
                      }
                    >
                      <h4 className="mb-3 text-[11px] font-medium text-muted-foreground">
                        {group.title}
                      </h4>
                      <div className="grid gap-4">
                  {group.rows.map((row) => {
                    const cat = catalogFor(values[row.server]);
                    const tuning = ROUTE_TUNING[row.id];
                    return (
                    <div key={row.id} className="grid gap-1.5">
                      <span className={modelLabelClass}>
                        {row.label}
                      </span>
                      <ModelSelect
                        value={values[row.llm]}
                        onChange={(v) => patch(row.llm, v)}
                        models={cat.models}
                        details={cat.details}
                        emptyLabel={
                          row.id === "vision" ||
                          row.id === "agent" ||
                          row.id === "polisher"
                            ? "unset"
                            : effective?.model
                              ? `inherits ${effective.model}`
                              : "inherits generator"
                        }
                      />
                      <Input
                        value={values[row.server]}
                        onChange={(e) => patch(row.server, e.target.value)}
                        onBlur={(e) => onRoleServerBlur(e.target.value)}
                        placeholder="same server"
                        spellCheck={false}
                      />
                      {values[row.server] && cat.note ? (
                        <span className="text-[11px] text-muted-foreground">
                          {cat.note}
                        </span>
                      ) : null}
                      {tuning ? (
                        <ModelTuning
                          keys={tuning}
                          values={values}
                          effective={effective}
                          patch={patch}
                        />
                      ) : null}
                      {row.id === "vision" ? (
                        <VideoSamplingSlider values={values} patch={patch} />
                      ) : null}
                      {row.id === "audio" ? (
                        <AudioChunkingSlider values={values} patch={patch} />
                      ) : null}
                      {row.id === "agent" ? (
                        <Field
                          label="Tavily"
                          hint="Tavily API Key or blank for DuckDuckGo"
                        >
                          <Input
                            type="password"
                            value={values.tavily_key}
                            onChange={(e) => patch("tavily_key", e.target.value)}
                            autoComplete="off"
                          />
                        </Field>
                      ) : null}
                    </div>
                    );
                  })}
                      </div>
                    </div>
                  ))}
                </div>
              </details>
              <details className="border-t border-border pt-3">
                <summary className="spur-sep cursor-pointer text-[11px] font-medium uppercase tracking-wide">
                  Stable Diffusion
                </summary>
                  <p className="mt-2 text-[11px] text-muted-foreground">
                    Needs a model that can call tools (set Agent, or it uses
                    the generator). Vision is not used — the picture lands in
                    the chat. The agent writes the prompt; it does not look
                    at the pixels.
                  </p>
                  <div className="mt-3 grid gap-3">
                    <Field
                      label="Automatic1111"
                      hint="http://host:7860 with --api. Blank disables."
                    >
                      <Input
                        value={values.sd_server}
                        onChange={(e) => patch("sd_server", e.target.value)}
                        placeholder="http://127.0.0.1:7860"
                        autoComplete="off"
                        spellCheck={false}
                      />
                    </Field>
                    <Field
                      label="Checkpoint"
                      hint="Swaps the A1111 model on the next generate. Blank keeps whatever is loaded."
                    >
                      <ModelSelect
                        value={values.sd_model}
                        onChange={(v) => patch("sd_model", v)}
                        models={sdModels}
                        details={[]}
                        emptyLabel="A1111 default"
                      />
                    </Field>
                    <div className="flex items-center gap-2">
                      <Button
                        type="button"
                        variant="secondary"
                        size="sm"
                        disabled={sdPinging || !values.sd_server}
                        onClick={() => void onSdPing()}
                      >
                        {sdPinging ? "Pinging…" : "Ping"}
                      </Button>
                      <span className="text-[11px] text-muted-foreground">
                        {sdNote}
                      </span>
                    </div>
                  </div>
                </details>
              </>
            )}
          </div>
        </div>

        <footer className="border-t border-border px-4 py-3">
          <Button
            type="button"
            className="w-full"
            disabled={!values || saving || streaming}
            onClick={() => void onSave()}
          >
            {saving ? "Saving…" : "Save"}
          </Button>
          <p className="mt-2 text-[11px] text-muted-foreground">
            Writes <span className="font-mono">.chat.yaml</span>. Next turn uses
            these models.
          </p>
        </footer>
      </aside>
    </div>
  );
}
