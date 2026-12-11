import "@testing-library/jest-dom/vitest";

// jsdom has no canvas; make that explicit (and quiet) instead of logging "not implemented" errors.
HTMLCanvasElement.prototype.getContext = (() => null) as unknown as HTMLCanvasElement["getContext"];
