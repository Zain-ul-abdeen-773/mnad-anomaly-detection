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
  // ONNX Runtime Web finds its .wasm files next to its own module. Pre-bundled into Vite's dependency
  // cache it looks in the wrong folder, gets the HTML page instead ("expected magic word 00 61 73 6d")
  // and both backends fail. Serving it from node_modules as is keeps the files where it expects them.
  optimizeDeps: { exclude: ["onnxruntime-web"] },
  build: { outDir: "dist", assetsInlineLimit: 0, chunkSizeWarningLimit: 900 },
  test: { environment: "node" },
});
