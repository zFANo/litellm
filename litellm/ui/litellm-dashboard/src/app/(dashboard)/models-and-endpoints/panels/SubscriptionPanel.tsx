"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";

interface Subscription {
  name: string;
  models: string[];
  detail: string;
  expires: number | null;
  last_used: number | null;
}

interface Status {
  subscriptions: Subscription[];
  job: { id: string; state: string; detail: string; code?: string; alias?: string; name: string } | null;
}

function timestamp(seconds: number | null) {
  return seconds ? new Date(seconds * 1000).toLocaleString() : "—";
}

export default function SubscriptionPanel() {
  const [status, setStatus] = useState<Status>();
  const [name, setName] = useState("");
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");
  const active = useRef<AbortController | null>(null);

  const request = useCallback(async (action = "", body?: object) => {
    if (window.location.hostname !== "127.0.0.1" || active.current) return;
    const controller = new AbortController();
    active.current = controller;
    if (action) setBusy(true);
    try {
      const response = await fetch("/local/subscriptions" + action, {
        method: action ? "POST" : "GET",
        headers: { "X-Gateway-View": "dashboard", "Content-Type": "application/json" },
        body: JSON.stringify(body),
        cache: "no-store",
        redirect: "error",
        signal: controller.signal,
      });
      if ([401, 403, 404].includes(response.status)) {
        setStatus(undefined);
        return;
      }
      const result = await response.json();
      if (!response.ok) {
        setMessage(response.status === 409 ? result.detail : "操作失败，请检查网关后刷新状态。");
        return;
      }
      setStatus(result);
      if (action === "/start") setName("");
      setMessage(action === "/sync" ? "模型已同步" : "");
    } catch {
      if (!controller.signal.aborted) setMessage("无法连接本机网关，请刷新状态。");
    } finally {
      if (active.current === controller) {
        active.current = null;
        setBusy(false);
      }
    }
  }, []);

  useEffect(() => {
    void request();
    return () => {
      active.current?.abort();
      active.current = null;
    };
  }, [request]);

  const job = status?.job;
  const waiting = job?.state === "waiting" || job?.state === "starting";
  const publishing = job?.state === "publishing";
  useEffect(() => {
    if (!waiting && !publishing) return;
    const timer = window.setInterval(() => void request(), 2000);
    return () => window.clearInterval(timer);
  }, [request, waiting, publishing]);

  if (!status) return null;
  return (
    <section aria-label="订阅授权" className="flex min-w-0 flex-col gap-3 p-2 text-sm">
      <div className="flex flex-wrap items-center gap-2">
        <h2 className="mr-auto text-base font-semibold">订阅授权</h2>
        <Button variant="outline" disabled={busy} onClick={() => request("/refresh")}>
          刷新状态
        </Button>
        <Button variant="outline" disabled={busy || publishing} onClick={() => request("/sync")}>
          同步模型
        </Button>
      </div>
      <ul className="divide-y border-y">
        {status.subscriptions.map((item) => (
          <li key={item.models.join(",") + item.name} className="flex flex-wrap justify-between gap-2 py-3">
            <div className="min-w-0 break-words">
              <strong>{item.name}</strong> · {item.detail}
              <p className="text-muted-foreground">{item.models.join(" · ")}</p>
            </div>
            <div className="text-muted-foreground tabular-nums">
              <p>到期时间 {timestamp(item.expires)}</p>
              <p>最近使用 {timestamp(item.last_used)}</p>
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
                打开设备授权页
              </a>
            </>
          )}
          {waiting && (
            <Button variant="outline" disabled={busy} onClick={() => request("/cancel", { id: job.id })}>
              取消授权
            </Button>
          )}
          {job.state === "retry" && (
            <Button disabled={busy} onClick={() => request("/retry", { id: job.id })}>
              重试注册
            </Button>
          )}
        </div>
      )}
      {!waiting && !publishing && job?.state !== "retry" && (
        <form
          className="flex flex-wrap gap-2"
          onSubmit={(event) => {
            event.preventDefault();
            void request("/start", { name: name.trim() });
          }}
        >
          <Input
            className="max-w-xs"
            aria-label="订阅名称"
            placeholder="ChatGPT 订阅名称"
            maxLength={48}
            value={name}
            onChange={(event) => setName(event.target.value)}
          />
          <Button type="submit" disabled={busy || !name.trim()}>
            新增订阅
          </Button>
        </form>
      )}
      {message && <p role="status">{message}</p>}
    </section>
  );
}
