import React, { useState } from "react";
import { useTranslation } from "react-i18next";
import { BookOpen, Code2, Globe, Menu, X } from "lucide-react";
import LawLingoLogo from "./LawLingoLogo";
import { usePreferences } from "../context/PreferencesContext";

const LANGUAGES = [
  { code: "en", label: "EN" },
  { code: "hi", label: "हिन्दी" },
  { code: "es", label: "ES" },
];

export default function TopNav({ activeSection, onSelectSection, health }) {
  const { t } = useTranslation();
  const { mode, setMode, language, setLanguage } = usePreferences();
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const sections = [
    { id: "home", label: t("nav3.home") },
    { id: "workspace", label: t("nav3.workspace") },
    { id: "behind", label: t("nav3.behind") },
  ];

  const isHealthy = health?.initialized;

  return (
    <header className="sticky top-0 z-40 bg-obsidian/95 text-ivory-100 backdrop-blur-md border-b border-gold/25">
      <div className="max-w-7xl mx-auto px-3 sm:px-6 lg:px-8 h-16 flex items-center justify-between gap-2 sm:gap-4">
        {/* Brand */}
        <button
          type="button"
          onClick={() => onSelectSection("home")}
          className="flex items-center gap-2 sm:gap-3 text-left group shrink-0"
        >
          <LawLingoLogo className="w-8 h-8 sm:w-9 sm:h-9 transition-transform duration-300 group-hover:scale-105" />
          <div>
            <span className="font-serif text-base sm:text-lg font-semibold tracking-tight text-ivory-50 block leading-none">
              LawLingo
            </span>
            <span className="hidden sm:block text-[10px] font-mono uppercase tracking-[0.18em] text-gold">
              {t("nav3.tagline")}
            </span>
          </div>
        </button>

        {/* 3 Primary Navigation Links (Desktop) */}
        <nav className="hidden md:flex items-center gap-1" aria-label="Primary">
          {sections.map((sec) => {
            const active = activeSection === sec.id;
            return (
              <button
                key={sec.id}
                type="button"
                data-testid={`nav-${sec.id}`}
                onClick={() => onSelectSection(sec.id)}
                className={`px-4 py-2 rounded-lg text-sm font-medium transition-all ${
                  active
                    ? "bg-gold/15 text-gold border border-gold/40"
                    : "text-ivory-200/80 hover:text-ivory-50 hover:bg-forest/70 border border-transparent"
                }`}
              >
                {sec.label}
              </button>
            );
          })}
        </nav>

        {/* Right Controls: Simple/Technical + Language + Status */}
        <div className="flex items-center gap-2 shrink-0">
          {/* Simple / Technical Toggle */}
          <div
            title={t("app.modeTooltip")}
            className="inline-flex items-center bg-forest border border-gold/25 rounded-lg p-0.5"
            role="group"
            aria-label="Explanation mode"
          >
            <button
              type="button"
              onClick={() => setMode("simple")}
              data-testid="mode-simple"
              className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-md text-[11px] font-medium transition-all ${
                mode === "simple" ? "bg-gold text-obsidian font-semibold" : "text-ivory-200 hover:text-white"
              }`}
            >
              <BookOpen className="w-3 h-3" />
              <span>{t("app.simpleMode")}</span>
            </button>
            <button
              type="button"
              onClick={() => setMode("technical")}
              data-testid="mode-technical"
              className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-md text-[11px] font-medium transition-all ${
                mode === "technical" ? "bg-gold text-obsidian font-semibold" : "text-ivory-200 hover:text-white"
              }`}
            >
              <Code2 className="w-3 h-3" />
              <span>{t("app.technicalMode")}</span>
            </button>
          </div>

          {/* Language Selector */}
          <div className="inline-flex items-center gap-1 bg-forest border border-gold/25 rounded-lg px-2 py-1">
            <Globe className="w-3.5 h-3.5 text-gold hidden sm:inline" />
            <select
              value={language}
              onChange={(e) => setLanguage(e.target.value)}
              aria-label="Language"
              data-testid="language-select"
              className="bg-transparent text-[11px] font-medium text-ivory-100 focus:outline-none cursor-pointer"
            >
              {LANGUAGES.map((l) => (
                <option key={l.code} value={l.code} className="bg-obsidian text-ivory-100">
                  {l.label}
                </option>
              ))}
            </select>
          </div>

          {/* Live Engine Dot */}
          <span
            title={isHealthy ? t("app.engineReady") : t("app.initializing")}
            className="hidden lg:inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-forest border border-gold/25 text-[11px] text-ivory-200"
          >
            <span className={`w-2 h-2 rounded-full ${isHealthy ? "bg-emerald-400" : "bg-amber-400"}`} />
            <span>{isHealthy ? t("app.engineReady") : t("app.initializing")}</span>
          </span>

          {/* Mobile Menu Toggle */}
          <button
            type="button"
            onClick={() => setMobileMenuOpen((o) => !o)}
            aria-label="Open navigation"
            className="md:hidden p-1.5 rounded-lg border border-gold/25 text-ivory-100 hover:bg-forest"
          >
            {mobileMenuOpen ? <X className="w-5 h-5" /> : <Menu className="w-5 h-5" />}
          </button>
        </div>
      </div>

      {/* Mobile Dropdown Navigation */}
      {mobileMenuOpen && (
        <div className="md:hidden border-t border-gold/20 bg-obsidian px-4 py-3 space-y-1.5">
          {sections.map((sec) => (
            <button
              key={sec.id}
              type="button"
              onClick={() => {
                onSelectSection(sec.id);
                setMobileMenuOpen(false);
              }}
              className={`w-full text-left px-3 py-2 rounded-lg text-sm font-medium ${
                activeSection === sec.id
                  ? "bg-gold/15 text-gold border border-gold/30"
                  : "text-ivory-200 hover:bg-forest"
              }`}
            >
              {sec.label}
            </button>
          ))}
        </div>
      )}
    </header>
  );
}
