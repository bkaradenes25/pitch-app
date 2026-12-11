import { afterEach, describe, expect, it, vi } from "vitest";
import { applyTheme, readTheme } from "./theme";

afterEach(() => {
  vi.unstubAllGlobals();
  localStorage.clear();
});

describe("theme", () => {
  it("defaults to night and remembers day", () => {
    expect(readTheme()).toBe("night");
    applyTheme("day");
    expect(document.documentElement.dataset.theme).toBe("day");
    expect(readTheme()).toBe("day");
    applyTheme("night");
    expect(readTheme()).toBe("night");
  });
  it("ignores junk in storage", () => {
    localStorage.setItem("pitch-theme", "purple");
    expect(readTheme()).toBe("night");
  });
  it("still works when storage throws", () => {
    vi.stubGlobal("localStorage", {
      getItem: () => { throw new Error("blocked"); },
      setItem: () => { throw new Error("blocked"); },
    });
    expect(readTheme()).toBe("night");
    expect(() => applyTheme("day")).not.toThrow();
    expect(document.documentElement.dataset.theme).toBe("day");
  });
});
