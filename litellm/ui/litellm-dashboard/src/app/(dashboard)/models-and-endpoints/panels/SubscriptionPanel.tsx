"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { createApiClient, ApiError } from "@/lib/http/client";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Switch } from "@/components/ui/switch";

interface Subscription {
  id: string;
  usage: { seconds: number; used: number | null; limit: number }[];
  usage_updated: number | null;
  usage_failed: boolean;
  usage_state: "ok" | "limited" | "paused";
  name: string;
  models: string[];
  detail: string;
  expires: number | null;
  last_used: number | null;
}

interface ApiCredit {
  name: string;
  plan: string;
  revision: string | null;
  total: string | null;
  initial: string | null;
  spent: string | null;
  remaining: string | null;
  pending: number;
}

function CreditRow({
  item,
  busy,
  onSave,
}: {
  item: ApiCredit;
  busy: boolean;
  onSave: (total: string, initial: string) => void;
}) {
  const { t } = useTranslation("translation", { keyPrefix: "subscriptionLimits" });
  const [editing, setEditing] = useState(false);
  const [total, setTotal] = useState(item.total ?? "");
  const [initial, setInitial] = useState("");
  const configured = item.total !== null;
  const exhausted = configured && Number(item.remaining) === 0;
  const valid =
    [total, initial].every((value) => /^[0-9]{1,12}(\.[0-9]{1,9})?$/.test(value)) && Number(initial) <= Number(total);
  const label = configured ? t("resetCredit") : t("setCredit");
  const invalid = total && initial && !valid;
  function cancelEdit() {
    setEditing(false);
    setInitial("");
    setTotal(item.total ?? "");
  }

  return (
    <li className="flex flex-col gap-2 py-3">
      <div className="flex flex-wrap items-center gap-x-5 gap-y-2">
        <div className="min-w-0 flex-1 basis-48 break-words">
          <strong>{item.name}</strong> · {item.plan}
          <p className="text-muted-foreground tabular-nums">
            {configured
              ? t("breakdown", { total: item.total, initial: item.initial, spent: item.spent })
              : t("unlimited")}
          </p>
        </div>
        {configured && (
          <div className="tabular-nums">
            <strong className={exhausted ? "text-amber-800 dark:text-amber-300" : ""}>
              {exhausted ? t("exhausted") : t("balance", { value: item.remaining })}
            </strong>
            {item.pending > 0 && <p className="text-muted-foreground">{t("unsettled", { value: item.pending })}</p>}
          </div>
        )}
        {!item.revision
          ? t("missingKey")
          : !editing && (
              <Button variant="outline" disabled={busy} onClick={() => setEditing(true)}>
                {label}
              </Button>
            )}
      </div>
      {editing && (
        <form
          aria-label={item.name + " " + label}
          className="flex flex-wrap items-end gap-2"
          onSubmit={(event) => {
            event.preventDefault();
            if (valid && !busy) onSave(total, initial);
          }}
        >
          <label className="flex min-w-0 flex-col gap-1">
            {t("freeCredit")}
            <Input
              className="w-40"
              inputMode="decimal"
              required
              readOnly={busy}
              value={total}
              onChange={(event) => setTotal(event.target.value)}
            />
          </label>
          <label className="flex min-w-0 flex-col gap-1">
            {t("opening")}
            <Input
              className="w-40"
              inputMode="decimal"
              required
              readOnly={busy}
              value={initial}
              onChange={(event) => setInitial(event.target.value)}
            />
          </label>
          <Button type="submit" disabled={busy || !valid}>
            {configured ? t("confirmReset") : t("saveCredit")}
          </Button>
          <Button type="button" variant="outline" disabled={busy} onClick={cancelEdit}>
            {t("dismiss")}
          </Button>
          {invalid && (
            <p role="alert" className="w-full text-destructive">
              {t("invalidCredit")}
            </p>
          )}
          {configured && <p className="w-full text-muted-foreground">{t("resetNote")}</p>}
        </form>
      )}
    </li>
  );
}

interface Status {
  api_credits: ApiCredit[];
  reserve_available: boolean;
  reserve_on_limit: boolean;
  subscriptions: Subscription[];
  job: { id: string; state: string; detail: string; code?: string; alias?: string; name: string } | null;
}

function timestamp(seconds: number | null) {
  return seconds ? new Date(seconds * 1000).toLocaleString() : "—";
}

const client = createApiClient({ getBaseUrl: () => "", fetchImpl: globalThis.fetch });

function LimitForm({
  item,
  busy,
  onEdit,
  onSave,
}: {
  item: Subscription;
  busy: boolean;
  onEdit: () => void;
  onSave: (limits: Record<string, number>, previous: Record<string, number>) => void;
}) {
  const { t } = useTranslation("translation", { keyPrefix: "subscriptionLimits" });
  const [draft, setDraft] = useState<Record<number, string>>({});
  const previous = Object.fromEntries(item.usage.map(({ seconds, limit }) => [seconds, limit]));
  const limits = Object.fromEntries(item.usage.map(({ seconds, limit }) => [seconds, Number(draft[seconds] ?? limit)]));
  const changed = item.usage.some(({ seconds, limit }) => limits[seconds] !== limit);
  const valid = Object.values(limits).every((value) => Number.isInteger(value) && value >= 1 && value <= 100);

  function duration(seconds: number) {
    if (seconds === 604800) return t("week");
    if (seconds % 3600 === 0) return t("hours", { value: seconds / 3600 });
    if (seconds % 60 === 0) return t("minutes", { value: seconds / 60 });
    return t("seconds", { value: seconds });
  }

  return (
    <form
      className="flex flex-wrap items-end gap-x-6 gap-y-2 pb-2"
      aria-label={t("form", { name: item.name })}
      onChange={onEdit}
      onSubmit={(event) => {
        event.preventDefault();
        if (changed && valid && !busy) onSave(limits, previous);
      }}
    >
      {item.usage.map(({ seconds, used, limit }) => (
        <div key={seconds} className="flex min-w-0 flex-wrap items-center gap-x-4 gap-y-1 tabular-nums">
          <div>
            <span className="font-medium">{duration(seconds)}</span>{" "}
            {t("used", { value: used === null ? "—" : used + "%" })}
            {used !== null && !item.usage_failed && (
              <p>{t("officialLeft", { value: Number((100 - used).toPrecision(12)) })}</p>
            )}
            {used !== null && !item.usage_failed && (
              <p className="text-muted-foreground">
                {used >= limit
                  ? t("reached", { limit })
                  : t("available", { value: Number((limit - used).toPrecision(12)) })}
              </p>
            )}
          </div>
          <label className="flex items-center gap-1">
            {t("limit")}
            <Input
              type="number"
              inputMode="numeric"
              min={1}
              max={100}
              required
              readOnly={busy}
              name={String(seconds)}
              value={draft[seconds] ?? limit}
              onChange={(event) => setDraft({ ...draft, [seconds]: event.target.value })}
              className="w-20"
              aria-label={item.name + " " + duration(seconds) + " " + t("limit")}
            />
            %
          </label>
        </div>
      ))}
      <Button type="submit" variant="outline" disabled={busy || !changed || !valid}>
        {t("save")}
      </Button>
      {!valid && (
        <span role="alert" className="text-destructive">
          {t("invalid")}
        </span>
      )}
    </form>
  );
}

export default function SubscriptionPanel() {
  const { t } = useTranslation("translation", { keyPrefix: "subscriptionLimits" });
  const [status, setStatus] = useState<Status>();
  const [name, setName] = useState("");
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");
  const active = useRef<AbortController | null>(null);

  const request = useCallback(
    async (action = "", body?: object) => {
      if (window.location.hostname !== "127.0.0.1" || active.current) return;
      const controller = new AbortController();
      active.current = controller;
      setBusy(true);
      try {
        const options = {
          headers: { "X-Gateway-View": "dashboard", "Cache-Control": "no-store" },
          body,
          redirect: "error" as const,
          signal: controller.signal,
        };
        const result = await client.request<Status>(action ? "POST" : "GET", "/local/subscriptions" + action, options);
        if (controller.signal.aborted) return;
        setStatus(result);
        if (action === "/start") setName("");
        if (action === "/sync") setMessage(t("synced"));
        else if (["/limits", "/reserve", "/credit"].includes(action)) setMessage(t("saved"));
        else setMessage("");
      } catch (error) {
        if (controller.signal.aborted) return;
        if (error instanceof ApiError && [401, 403, 404].includes(error.status)) {
          setMessage("");
          setStatus(undefined);
          return;
        }
        if (error instanceof ApiError && error.status === 409) {
          const conflicts: Record<string, string> = { "/limits": t("conflict"), "/credit": t("creditConflict") };
          setMessage(conflicts[action] ?? error.message);
        } else {
          setMessage(t("failed"));
        }
      } finally {
        if (active.current === controller) {
          active.current = null;
          setBusy(false);
        }
      }
    },
    [t],
  );

  useEffect(() => {
    const initial = window.setTimeout(() => void request(), 0);
    return () => {
      window.clearTimeout(initial);
      active.current?.abort();
      active.current = null;
    };
  }, [request]);

  const job = status?.job;
  const jobState = job?.state;
  const waiting = jobState === "waiting" || jobState === "starting";
  const publishing = jobState === "publishing";
  useEffect(() => {
    const timer = window.setInterval(() => void request(), waiting || publishing ? 2000 : 300000);
    return () => window.clearInterval(timer);
  }, [request, waiting, publishing]);

  const canAdd = !waiting && !publishing && jobState !== "retry";
  if (!status) {
    return message ? (
      <div role="alert" className="flex flex-wrap items-center gap-2 p-2 text-sm">
        {message}
        <Button variant="outline" disabled={busy} onClick={() => void request()}>
          {t("refresh")}
        </Button>
      </div>
    ) : null;
  }
  return (
    <section aria-label={t("title")} className="flex min-w-0 flex-col gap-3 p-2 text-sm">
      <div className="flex flex-wrap items-center gap-2">
        <h2 className="mr-auto text-base font-semibold">{t("title")}</h2>
        <Button variant="outline" disabled={busy} onClick={() => request("/refresh")}>
          {t("refresh")}
        </Button>
        <Button variant="outline" disabled={busy || publishing} onClick={() => request("/sync")}>
          {t("sync")}
        </Button>
      </div>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="text-muted-foreground">{t("info")}</span>
        {status.reserve_available && (
          <label className="flex items-center gap-2">
            <Switch
              checked={status.reserve_on_limit}
              disabled={busy}
              onCheckedChange={(enabled) => void request("/reserve", { enabled })}
            />
            {t("paid")}
          </label>
        )}
      </div>
      {message && <p role="status">{message}</p>}
      <ul className="divide-y border-y">
        {status.subscriptions.map((item) => (
          <li key={item.id} className="flex flex-wrap justify-between gap-2 py-3">
            <div className="min-w-0 break-words">
              <strong>{item.name}</strong> · {item.detail}
              {item.usage_state !== "ok" && (
                <strong className="ml-2 text-amber-800 dark:text-amber-300">
                  {item.usage_state === "limited" ? t("limited") : t("paused")}
                </strong>
              )}
              <p className="text-muted-foreground">{item.models.join(" · ") || t("noModels")}</p>
            </div>
            <div className="text-muted-foreground tabular-nums">
              <p>
                {t("expire")} {timestamp(item.expires)}
              </p>
              <p>
                {t("last")} {timestamp(item.last_used)}
              </p>
            </div>
            <div className="w-full">
              {item.usage.length > 0 && (
                <LimitForm
                  key={item.usage.map(({ seconds, limit }) => `${seconds}=${limit}`).join(",")}
                  item={item}
                  busy={busy}
                  onEdit={() => setMessage("")}
                  onSave={(limits, previous) => void request("/limits", { id: item.id, limits, previous })}
                />
              )}
              <p className="text-muted-foreground">
                {item.usage_updated ? t("updated", { time: timestamp(item.usage_updated) }) : t("pending")}
                {item.usage_failed && " · " + t("error")}
              </p>
            </div>
          </li>
        ))}
      </ul>
      {job && (
        <div className="flex flex-wrap items-center gap-3 break-all" role="status">
          <span>
            {job.name} · {job.detail} {job.alias}
          </span>
          {job.code && (
            <>
              <code className="font-semibold">{job.code}</code>
              <a
                className="underline underline-offset-4"
                href="https://auth.openai.com/codex/device"
                target="_blank"
                rel="noreferrer"
              >
                {t("open")}
              </a>
            </>
          )}
          {waiting && (
            <Button variant="outline" disabled={busy} onClick={() => request("/cancel", { id: job.id })}>
              {t("cancel")}
            </Button>
          )}
          {job.state === "retry" && (
            <Button disabled={busy} onClick={() => request("/retry", { id: job.id })}>
              {t("retry")}
            </Button>
          )}
        </div>
      )}
      {canAdd && (
        <form
          className="flex flex-wrap gap-2"
          onSubmit={(event) => {
            event.preventDefault();
            void request("/start", { name: name.trim() });
          }}
        >
          <Input
            className="max-w-xs"
            aria-label={t("name")}
            placeholder={t("placeholder")}
            maxLength={48}
            value={name}
            onChange={(event) => setName(event.target.value)}
          />
          <Button type="submit" disabled={busy || !name.trim()}>
            {t("add")}
          </Button>
        </form>
      )}
      {status.api_credits?.length > 0 && (
        <div className="mt-3">
          <h2 className="text-base font-semibold">{t("credits")}</h2>
          <p className="mt-1 text-muted-foreground">{t("creditInfo")}</p>
          <ul className="mt-3 divide-y border-y">
            {status.api_credits.map((item) => (
              <CreditRow
                key={item.name + ":" + item.revision}
                item={item}
                busy={busy}
                onSave={(total, initial) => {
                  const update = { name: item.name, revision: item.revision, total, initial };
                  void request("/credit", update);
                }}
              />
            ))}
          </ul>
        </div>
      )}
    </section>
  );
}
