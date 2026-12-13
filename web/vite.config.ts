/// <reference types="vitest" />
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import { fileURLToPath } from "node:url";

// The streaming maths lives in one file, shared with the legacy site and checked against
// Python by tests/unit/test_web_app_parity.py: docs/assets/pipeline.js.
const pipeline = fileURLToPath(new URL("../docs/assets/pipeline.js", import.meta.url));

export default defineConfig({
  base: "./",
  plugins: [react()],
  resolve: { alias: { "@pipeline": pipeline } },
  server: { fs: { allow: [".."] } },
  build: { outDir: "dist", assetsInlineLimit: 0, chunkSizeWarningLimit: 900 },
  test: { environment: "node" },
});
