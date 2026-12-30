"use client";

import { useDashboardMode } from "@/contexts/DashboardModeContext";
import { compactMenuGroups } from "@/components/CompactMenuGroups";
import { useMemo } from "react";
import { useTeams } from "@/app/(dashboard)/hooks/teams/useTeams";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import { useUISettings } from "@/app/(dashboard)/hooks/uiSettings/useUISettings";
import useIsOrgAdmin from "@/app/(dashboard)/hooks/useIsOrgAdmin";
import { isAdminRole, isUserTeamAdminForAnyTeam } from "@/utils/roles";
import { useLensService } from "@/components/lens/useLensService";
import { menuGroups, visibleMenuGroups, type MenuVisibilityContext } from "@/components/LeftNav";

export const useVisibleMenuGroups = () => {
  const { userId, userRole, isViewOnly } = useAuthorized();
  const { compact } = useDashboardMode();
  const isOrgAdmin = useIsOrgAdmin();
  const { data: teams } = useTeams({ enabled: false });
  const { data: settings } = useUISettings();
  const values = settings?.values;
  const { data: lensService } = useLensService(!isAdminRole(userRole));
  const lensConnected = lensService?.connected === true;
  const isTeamAdmin = useMemo(() => isUserTeamAdminForAnyTeam(teams ?? null, userId ?? ""), [teams, userId]);

  return useMemo(() => {
    const context: MenuVisibilityContext = {
      userRole,
      isViewOnly,
      isOrgAdmin,
      isTeamAdmin,
      lensConnected,
      enabledPagesInternalUsers: values?.enabled_ui_pages_internal_users ?? null,
      disableAgentsForInternalUsers: Boolean(values?.disable_agents_for_internal_users),
      allowAgentsForTeamAdmins: Boolean(values?.allow_agents_for_team_admins),
      disableVectorStoresForInternalUsers: Boolean(values?.disable_vector_stores_for_internal_users),
      allowVectorStoresForTeamAdmins: Boolean(values?.allow_vector_stores_for_team_admins),
    };
    const allowed = visibleMenuGroups(menuGroups, context);
    return compact ? compactMenuGroups(allowed) : allowed;
  }, [compact, isOrgAdmin, isTeamAdmin, isViewOnly, lensConnected, userRole, values]);
};
