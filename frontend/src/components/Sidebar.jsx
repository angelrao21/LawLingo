import React from "react";
import { useTranslation } from "react-i18next";
import {
  LayoutDashboard,
  Search,
  FileText,
  FlaskConical,
  Cpu,
  BarChart3,
  GitBranch,
  Library,
  PanelLeftClose,
  PanelLeftOpen,
  X,
} from "lucide-react";
import LawLingoLogo from "./LawLingoLogo";

export const NAV_ITEMS = [
  { id: "overview", key: "nav.overview", icon: LayoutDashboard },
  { id: "search", key: "nav.search", icon: Search },
  { id: "intelligence", key: "nav.intelligence", icon: FileText },
  { id: "lab", key: "nav.lab", icon: FlaskConical },
  { id: "training", key: "nav.training", icon: Cpu },
  { id: "evaluation", key: "nav.evaluation", icon: BarChart3 },
  { id: "citations", key: "nav.citations", icon: GitBranch },
  { id: "cases", key: "nav.cases", icon: Library },
];

export default function Sidebar({
  activePage,
  onSelectPage,
  collapsed,
  onToggleCollapse,
  mobileOpen,
  onCloseMobile,
}) {
  const { t } = useTranslation();

  return (
    <>
      {mobileOpen && (
        <div
          onClick={onCloseMobile}
          className="fixed inset-0 z-30 bg-navy-950/60 backdrop-blur-[1px] md:hidden"
        />
      )}
      <aside
        className={`fixed inset-y-0 left-0 z-40 flex flex-col bg-navy-900 text-ivory-100 border-r border-brass-500/20 transition-all duration-200 ${
          collapsed ? "md:w-16" : "md:w-64"
        } w-64 ${mobileOpen ? "translate-x-0" : "-translate-x-full md:translate-x-0"}`}
      >
        <div className="h-16 flex items-center justify-between px-3.5 border-b border-navy-800">
          {(!collapsed || mobileOpen) && (
            <div className="flex items-center gap-2.5 min-w-0">
              <LawLingoLogo className="w-9 h-9 shrink-0" />
              <div className="truncate">
                <span className="font-serif font-semibold text-base text-ivory-50 tracking-tight block leading-tight">
                  {t("app.brand")}
                </span>
                <span className="text-[10px] font-mono text-brass-400 uppercase tracking-wider">
                  {t("app.brandSub")}
                </span>
              </div>
            </div>
          )}
          <button
            onClick={onToggleCollapse}
            title={collapsed ? t("app.expandSidebar") : t("app.collapseSidebar")}
            className="hidden md:inline-flex p-1.5 rounded-md text-navy-200 hover:text-brass-400 hover:bg-navy-800 transition-colors mx-auto"
          >
            {collapsed ? <PanelLeftOpen className="w-4 h-4" /> : <PanelLeftClose className="w-4 h-4" />}
          </button>
          <button
            onClick={onCloseMobile}
            className="md:hidden p-1.5 rounded-md text-navy-200 hover:text-white"
            aria-label={t("app.closeNav")}
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <nav className="flex-1 py-4 px-2.5 space-y-1 overflow-y-auto">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const isActive = activePage === item.id;
            const label = t(item.key);
            return (
              <button
                key={item.id}
                onClick={() => {
                  onSelectPage(item.id);
                  if (onCloseMobile) onCloseMobile();
                }}
                title={collapsed ? label : undefined}
                className={`w-full flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm font-medium transition-all ${
                  isActive
                    ? "bg-brass-500/15 text-brass-200 border border-brass-400/40 shadow-sm"
                    : "text-navy-100/85 hover:bg-navy-800/80 hover:text-ivory-50 border border-transparent"
                }`}
              >
                <Icon className={`w-4 h-4 shrink-0 ${isActive ? "text-brass-400" : "text-navy-200"}`} />
                {(!collapsed || mobileOpen) && <span className="truncate">{label}</span>}
              </button>
            );
          })}
        </nav>

        {(!collapsed || mobileOpen) && (
          <div className="p-4 border-t border-navy-800 text-[11px] text-navy-200 space-y-1.5 bg-navy-950/40">
            <div className="flex items-center justify-between">
              <span>{t("app.corpus")}</span>
              <span className="font-mono text-brass-200">2,488 INSC</span>
            </div>
            <div className="flex items-center justify-between">
              <span>{t("app.passages")}</span>
              <span className="font-mono text-ivory-100">70,711</span>
            </div>
          </div>
        )}
      </aside>
    </>
  );
}
