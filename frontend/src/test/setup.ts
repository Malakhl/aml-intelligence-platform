import "@testing-library/jest-dom";

class MockResizeObserver {
  observe(): void {}
  unobserve(): void {}
  disconnect(): void {}
}

if (typeof globalThis.ResizeObserver === "undefined") {
  globalThis.ResizeObserver = MockResizeObserver as unknown as typeof ResizeObserver;
}

if (typeof URL.createObjectURL !== "function") {
  URL.createObjectURL = () => "blob:mock-url";
}
if (typeof URL.revokeObjectURL !== "function") {
  URL.revokeObjectURL = () => {};
}

// Prevent jsdom "Not implemented: navigation" stderr when testing <a download> clicks
if (typeof HTMLAnchorElement !== "undefined") {
  HTMLAnchorElement.prototype.click = function () {};
}
