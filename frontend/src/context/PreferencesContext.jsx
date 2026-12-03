import React, { createContext, useContext, useEffect, useState } from "react";
import i18n from "../i18n";

const PreferencesContext = createContext({
  mode: "simple",
  setMode: () => {},
  isSimple: true,
  isTechnical: false,
  language: "en",
  setLanguage: () => {},
});

export function PreferencesProvider({ children }) {
  const [mode, setModeState] = useState(() => localStorage.getItem("lawlingo_mode") || "simple");
  const [language, setLanguageState] = useState(() => localStorage.getItem("lawlingo_lang") || "en");

  const setMode = (next) => {
    const clean = next === "technical" ? "technical" : "simple";
    setModeState(clean);
    localStorage.setItem("lawlingo_mode", clean);
  };

  const setLanguage = (next) => {
    const clean = ["en", "hi", "es"].includes(next) ? next : "en";
    setLanguageState(clean);
    localStorage.setItem("lawlingo_lang", clean);
    i18n.changeLanguage(clean);
    document.documentElement.lang = clean;
  };

  useEffect(() => {
    i18n.changeLanguage(language);
    document.documentElement.lang = language;
  }, [language]);

  return (
    <PreferencesContext.Provider
      value={{
        mode,
        setMode,
        isSimple: mode === "simple",
        isTechnical: mode === "technical",
        language,
        setLanguage,
      }}
    >
      {children}
    </PreferencesContext.Provider>
  );
}

export function usePreferences() {
  return useContext(PreferencesContext);
}
