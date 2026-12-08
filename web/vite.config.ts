/// <reference types="vitest/config" />
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// The production build is written into the Python package so that `python -m rag` serves the
// interface with no Node.js needed. In development, /api is proxied to the running backend.
export default defineConfig({
  plugins: [react()],
  build: { outDir: "../src/rag/web", emptyOutDir: true },
  server: { proxy: { "/api": "http://127.0.0.1:8000" } },
  test: { environment: "jsdom", globals: true, setupFiles: ["./src/setupTests.ts"] },
});
