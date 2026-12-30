import { Activity, BarChart3, KeyRound, Network, Settings2, HeartPulse } from "lucide-react";
import type { MenuGroup, MenuItem } from "./LeftNav";

const compareRoute = "playground?tab=compare";
export function compactRoute(route: string, tab?: string | null) {
  if (route === "playground") return compareRoute;
  if (route === "models-and-endpoints" && tab) return `${route}?tab=${tab}`;
  return route;
}

const icon = { strokeWidth: 1.75 };

// Only project destinations that survived the native permission checks.
export function compactMenuGroups(groups: readonly MenuGroup[]): MenuGroup[] {
  const leaves = groups.flatMap(({ items }) => items.flatMap((item) => item.children ?? [item]));
  const byKey = new Map(leaves.map((item) => [item.key, item]));
  const models = byKey.get("models");
  const home = byKey.get("home");
  const playground = byKey.get("llm-playground");
  const items: MenuItem[] = [];

  function section(key: string, symbol: React.ReactNode, candidates: (MenuItem | undefined)[]) {
    const children = candidates.filter((item) => item !== undefined);
    const group = { key, page: key, label: `shell.nav.compact.${key}`, icon: symbol, children };
    if (children.length) items.push(group);
  }

  if (home) items.push({ ...home, label: "shell.nav.compact.overview" });
  section("catalog", <Network {...icon} />, [
    models,
    models && {
      ...models,
      key: "credentials",
      label: "shell.nav.compact.credentials",
      route: "models-and-endpoints?tab=llm-credentials",
      icon: <KeyRound {...icon} />,
    },
    byKey.get("api-keys"),
  ]);
  section("analytics", <BarChart3 {...icon} />, [
    byKey.get("new_usage"),
    byKey.get("logs"),
    byKey.get("cost-optimization"),
    byKey.get("tag-management"),
  ]);
  if (playground) {
    const compare = {
      ...playground,
      label: "shell.nav.compact.compare",
      untranslatedLabel: undefined,
      route: compareRoute,
    };
    items.push(compare);
  }
  section("monitoring", <Activity {...icon} />, [
    models && {
      ...models,
      key: "health",
      label: "modelsAndEndpoints.page.tabs.health",
      route: "models-and-endpoints?tab=health",
      icon: <HeartPulse {...icon} />,
    },
    byKey.get("alerts"),
  ]);
  section("advanced", <Settings2 {...icon} />, [
    byKey.get("router-settings"),
    byKey.get("logging-and-alerts"),
    byKey.get("admin-panel"),
  ]);
  return [{ groupLabel: "", items }];
}
