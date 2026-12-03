import React from "react";
import { useTranslation } from "react-i18next";
import { Activity, BookOpen, Code2, Globe, Menu, Sparkles, WifiOff } from "lucide-react";
import { NAV_ITEMS } from "./Sidebar";
import { usePreferences } from "../context/PreferencesContext";

const LANGUAGES = [
  { code: "en", label: "EN", name: "English" },
  { code: "hi", label: "हिन्दी", name: "हिन्दी" },
  { code: "es", label: "ES", name: "Español" },
];

export default function TopBar({ activePage, health, onOpenMobile }) {
  const { t } = useTranslation();
  const { mode, setMode, language, setLanguage } = usePreferences();

  const item = NAV_ITEMS.find((n) => n.id === activePage) || NAV_ITEMS[0];
  const isHealthy = health?.initialized;
  const defaultProvider = health?.llm_pipeline?.default_provider || "gemini";
  const hasAnyKey = Object.values(health?.llm_pipeline?.configured_providers || {}).some(Boolean);

  return (
    <header className="h-16 bg-ivory-50/95 backdrop-blur-sm border-b border-ivory-300 px-3 sm:px-6 flex items-center justify-between gap-2 sticky top-0 z-20">
      <div className="flex items-center gap-2.5 min-w-0">
        <button
          onClick={onOpenMobile}
          className="md:hidden p-1.5 rounded-md text-navy-700 hover:bg-ivory-200"
          aria-label={t("app.openNav")}
        >
          <Menu className="w-5 h-5" />
        </button>
        <h1 className="font-serif text-base sm:text-lg font-semibold text-navy-900 tracking-tight truncate">
          {t(item.key)}
        </h1>
        <span className="hidden xl:inline-block text-xs text-brass-500">•</span>
        <span className="hidden xl:inline-block text-xs text-navy-600 truncate">
          {t("app.subtitle")}
        </span>
      </div>

      <div className="flex items-center gap-2 text-xs shrink-0">
        {/* Simple / Technical Mode Toggle */}
        <div
          title={t("app.modeTooltip")}
          className="inline-flex items-center bg-ivory-200/80 border border-ivory-300 rounded-lg p-0.5"
          role="group"
          aria-label="Explanation mode"
        >
          <button
            type="button"
            onClick={() => setMode("simple")}
            data-testid="mode-simple"
            className={`inline-flex items-center gap-1 px-2 py-1 rounded-md text-[11px] font-medium transition-all ${
              mode === "simple"
                ? "bg-navy-900 text-brass-200 shadow-sm"
                : "text-navy-700 hover:text-navy-900"
            }`}
          >
            <BookOpen className="w-3 h-3" />
            <span>{t("app.simpleMode")}</span>
          </button>
          <button
            type="button"
            onClick={() => setMode("technical")}
            data-testid="mode-technical"
            className={`inline-flex items-center gap-1 px-2 py-1 rounded-md text-[11px] font-medium transition-all ${
              mode === "technical"
                ? "bg-navy-900 text-brass-200 shadow-sm"
                : "text-navy-700 hover:text-navy-900"
            }`}
          >
            <Code2 className="w-3 h-3" />
            <span>{t("app.technicalMode")}</span>
          </button>
        </div>

        {/* Multilingual Selector */}
        <div className="inline-flex items-center gap-1 bg-white border border-ivory-300 rounded-lg px-2 py-1">
          <Globe className="w-3.5 h-3.5 text-brass-600 hidden sm:inline" />
          <select
            value={language}
            onChange={(e) => setLanguage(e.target.value)}
            aria-label="Language"
            data-testid="language-select"
            className="bg-transparent text-[11px] font-medium text-navy-900 focus:outline-none cursor-pointer"
          >
            {LANGUAGES.map((l) => (
              <option key={l.code} value={l.code}>
                {l.label}
              </option>
            ))}
          </select>
        </div>

        {/* Engine Status */}
        <span
          className={`hidden md:inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full border font-medium text-[11px] ${
            isHealthy
              ? "bg-teal-50 text-teal-800 border-teal-200"
              : "bg-amber-50 text-amber-800 border-amber-200"
          }`}
        >
          <Activity className="w-3 h-3" />
          <span>{isHealthy ? t("app.engineReady") : t("app.initializing")}</span>
        </span>

        {/* LLM Badge */}
        <span
          className={`hidden lg:inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full border font-mono text-[11px] ${
            hasAnyKey
              ? "bg-navy-50 text-navy-800 border-navy-200"
              : "bg-ivory-200 text-navy-700 border-ivory-300"
          }`}
        >
          {hasAnyKey ? <Sparkles className="w-3 h-3 text-brass-600" /> : <WifiOff className="w-3 h-3" />}
          <span>{defaultProvider}</span>
        </span>
      </div>
    </header>
  );
}
