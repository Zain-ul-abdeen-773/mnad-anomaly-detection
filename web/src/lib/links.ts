export const REPO = "https://github.com/Zain-ul-abdeen-773/mnad-anomaly-detection";
export const IMAGE = "ghcr.io/zain-ul-abdeen-773/mnad-api:latest";

/** Where the in-browser engine finds each production model's ONNX graph (copied next to the site at build time). */
export const ONNX: Record<string, string> = {
  ped2: "models/ped2_pred_mem_e20.onnx",
  avenue: "models/avenue_pred_mem_e2.onnx",
};
