/**
 * @fileoverview Public package exports for UI and non-Python API consumers.
 *
 * The barrel exposes the stable TinySecClient plus canonical request, response,
 * assessment, evidence, and metadata types while keeping internal file paths
 * out of downstream applications.
 */

export { TinySecClient } from "./client.js";
export type { TinySecClientOptions } from "./client.js";
export type {
  AnalysisRequest,
  AnalysisResponse,
  EvidenceSpan,
  Message,
  MessageRole,
  ModelMetadata,
  SecurityAssessment,
  SecurityLabel,
} from "./types.js";
