/**
 * @fileoverview Public package exports for UI and non-Python API consumers.
 *
 * The barrel exposes the stable TinySecApiWrapper plus canonical request, response,
 * assessment, evidence, and metadata types while keeping internal file paths
 * out of downstream applications.
 */

export { TinySecApiWrapper } from "./client.js";
export type { TinySecApiWrapperOptions } from "./client.js";
export type {
  EvaluationExperimentMetrics,
  EvaluationExperimentSummary,
  EvidenceSpan,
  InferenceModelMetadata,
  Message,
  MessageRole,
  SecurityAnalysisRequest,
  SecurityAnalysisResponse,
  SecurityAssessment,
  SecurityLabel,
} from "./types.js";
