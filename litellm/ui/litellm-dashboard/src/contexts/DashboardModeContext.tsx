"use client";

import { createContext, useContext, useState, type ReactNode } from "react";
import { parseAsStringLiteral, useQueryState } from "nuqs";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import { usePluginMode } from "@/contexts/PluginModeContext";
import { useControlPlane } from "@/contexts/ControlPlaneContext";
import { isProxyAdminRole } from "@/utils/roles";
import { uiHref } from "@/utils/uiHref";

const modelTab = parseAsStringLiteral(["llm-credentials", "health"] as const);

interface DashboardMode {
  compact: boolean;
  modelTab?: "llm-credentials" | "health" | null;
  toggle?: () => void;
}

const ModeContext = createContext<DashboardMode>({ compact: false });
export const useDashboardMode = () => useContext(ModeContext);

function readCompact(storageKey: string) {
  try {
    return localStorage.getItem(storageKey) !== "full";
  } catch {
    return true;
  }
}

export function DashboardModeProvider({ children }: { children: ReactNode }) {
  const { userId, userRole, isViewOnly } = useAuthorized();
  const { mode } = usePluginMode();
  const controlPlane = useControlPlane();
  const [tab] = useQueryState("tab", modelTab);
  const local = typeof window !== "undefined" && ["localhost", "127.0.0.1", "[::1]"].includes(window.location.hostname);
  const admin = userId && !isViewOnly && isProxyAdminRole(userRole ?? "");
  const localGateway = local && !controlPlane && mode === "ai-gateway";
  const enabled = localGateway && admin;
  const storageKey = enabled ? `litellm:dashboard-mode:${uiHref("")}:${userId}` : null;
  const [preference, setPreference] = useState<{ key: string; compact: boolean } | null>(null);
  const compact =
    storageKey !== null && (preference?.key === storageKey ? preference.compact : readCompact(storageKey));
  const toggle = () => {
    if (!storageKey) return;
    setPreference({ key: storageKey, compact: !compact });
    try {
      localStorage.setItem(storageKey, compact ? "full" : "compact");
    } catch {
      // Storage may be blocked. Keep the selection for this session.
    }
  };
  return (
    <ModeContext.Provider value={{ compact, toggle: enabled ? toggle : undefined, modelTab: tab }}>
      {children}
    </ModeContext.Provider>
  );
}
