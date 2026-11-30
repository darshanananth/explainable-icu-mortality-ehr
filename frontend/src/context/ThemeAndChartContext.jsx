import React, { createContext, useContext, useEffect, useState } from "react";

const DEFAULT_CHART_PALETTE = [
  "#3b82f6",
  "#10b981",
  "#f59e0b",
  "#ef4444",
  "#8b5cf6",
  "#ec4899",
  "#06b6d4",
  "#84cc16",
  "#f97316",
  "#6366f1",
];

const ThemeAndChartContext = createContext(null);

function resolveRenderedScheme() {
  if (typeof window === "undefined") return "dark";
  try {
    const stored = localStorage.getItem("color-scheme");
    if (stored === "dark" || stored === "light") return stored;
  } catch (e) {}
  return window.matchMedia && window.matchMedia("(prefers-color-scheme: light)").matches
    ? "light"
    : "dark";
}

export function ThemeAndChartProvider({ children }) {
  const [theme, setTheme] = useState(resolveRenderedScheme);
  const [chartPalette, setChartPalette] = useState(DEFAULT_CHART_PALETTE);
  const [triageDecisions, setTriageDecisions] = useState({});

  const applyScheme = (nextScheme) => {
    setTheme(nextScheme);
    if (typeof document === "undefined") return;
    document.documentElement.classList.toggle("dark", nextScheme === "dark");
    const meta = document.querySelector('meta[name="color-scheme"]');
    const sysDark =
      window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
    const sysScheme = sysDark ? "dark" : "light";

    try {
      // Per modern-web-guidance dark-mode-toggle: if target matches current system preference,
      // remove stored override so future OS changes are respected.
      if (nextScheme === sysScheme) {
        localStorage.removeItem("color-scheme");
        if (meta) meta.content = "light dark";
      } else {
        localStorage.setItem("color-scheme", nextScheme);
        if (meta) meta.content = nextScheme;
      }
    } catch (e) {
      if (meta) meta.content = nextScheme;
    }
  };

  const toggleTheme = () => {
    applyScheme(theme === "dark" ? "light" : "dark");
  };

  useEffect(() => {
    document.documentElement.classList.toggle("dark", theme === "dark");
    const onStorage = (e) => {
      if (e.key === "color-scheme") {
        const resolved = resolveRenderedScheme();
        setTheme(resolved);
        document.documentElement.classList.toggle("dark", resolved === "dark");
        const meta = document.querySelector('meta[name="color-scheme"]');
        if (meta) meta.content = e.newValue ?? "light dark";
      }
    };
    window.addEventListener("storage", onStorage);
    return () => window.removeEventListener("storage", onStorage);
  }, [theme]);

  const setPatientTriageStatus = (hadmId, status) => {
    setTriageDecisions((prev) => ({ ...prev, [hadmId]: status }));
  };

  return (
    <ThemeAndChartContext.Provider
      value={{
        theme,
        isDark: theme === "dark",
        toggleTheme,
        chartPalette,
        setChartPalette,
        triageDecisions,
        setPatientTriageStatus,
      }}
    >
      {children}
    </ThemeAndChartContext.Provider>
  );
}

export function useAppTheme() {
  const ctx = useContext(ThemeAndChartContext);
  if (!ctx) throw new Error("useAppTheme must be used inside ThemeAndChartProvider");
  return ctx;
}
