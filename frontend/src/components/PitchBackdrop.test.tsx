import { afterEach, describe, expect, it, vi } from "vitest";
import { render } from "@testing-library/react";
import { PitchBackdrop } from "./PitchBackdrop";

afterEach(() => vi.restoreAllMocks());

describe("PitchBackdrop", () => {
  it("renders a decorative canvas that screen readers skip, and survives having no canvas support", () => {
    const { container } = render(<PitchBackdrop theme="night" />);
    const canvas = container.querySelector("canvas.backdrop");
    expect(canvas).toBeInTheDocument();
    expect(canvas).toHaveAttribute("aria-hidden", "true");
  });

  it("draws one frozen frame and starts no animation when reduced motion is requested", () => {
    const calls: string[] = [];
    const ctx = new Proxy({}, { get: (_t, k) => (typeof k === "string" && k !== "then" ? (..._a: unknown[]) => void calls.push(k) : undefined), set: () => true });
    vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(ctx as never);
    vi.stubGlobal("matchMedia", () => ({ matches: true }));
    const raf = vi.spyOn(window, "requestAnimationFrame");
    render(<PitchBackdrop theme="day" />);
    expect(raf).not.toHaveBeenCalled();
    expect(calls).toContain("stroke");
    vi.unstubAllGlobals();
  });

  it("animates otherwise, and stops its loop on unmount", () => {
    const ctx = new Proxy({}, { get: (_t, k) => (k === "then" ? undefined : () => undefined), set: () => true });
    vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(ctx as never);
    const raf = vi.spyOn(window, "requestAnimationFrame").mockReturnValue(7);
    const cancel = vi.spyOn(window, "cancelAnimationFrame");
    const { unmount } = render(<PitchBackdrop theme="night" />);
    expect(raf).toHaveBeenCalled();
    unmount();
    expect(cancel).toHaveBeenCalledWith(7);
  });
});
