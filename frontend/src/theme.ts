export type Theme = "night" | "day";
const KEY = "pitch-theme";

/** Night is the default; storage can be blocked or empty, so every access is guarded. */
export function readTheme(): Theme {
  try {
    return localStorage.getItem(KEY) === "day" ? "day" : "night";
  } catch {
    return "night";
  }
}

export function applyTheme(theme: Theme): void {
  document.documentElement.dataset.theme = theme;
  try {
    localStorage.setItem(KEY, theme);
  } catch {
    /* a remembered theme is a convenience, not a requirement */
  }
}
