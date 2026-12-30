import type { MenuGroup, MenuItem } from "./LeftNav";

export const routeOf = (item: MenuItem): string => item.route ?? item.page;

export const findParentKey = (route: string, groups: readonly MenuGroup[]): string | null =>
  groups.flatMap((g) => g.items).find((item) => item.children?.some((c) => routeOf(c) === route))?.key ?? null;

export const findMenuItemKeys = (
  route: string,
  groups: readonly MenuGroup[],
  fallback: readonly string[],
): readonly string[] => {
  const keys = groups
    .flatMap((group) => group.items.flatMap((item) => [item, ...(item.children ?? [])]))
    .filter((item) => routeOf(item) === route)
    .map((item) => item.key);
  return keys.length > 0 ? keys : fallback;
};

export const groupsOpenFor = (route: string, groups: readonly MenuGroup[]) => {
  const parent = findParentKey(route, groups);
  return new Set(parent ? [parent] : []);
};
