/**
 * @fileoverview Hand-maintained TypeScript mirrors of the FastAPI contracts.
 *
 * These types let thin clients consume canonical requests and assessments
 * without carrying model logic. Their schema names are guarded against the
 * generated FastAPI OpenAPI document by Python contract tests.
 */

export type MessageRole = "sender" | "recipient" | "system" | "unknown";
export type SecurityLabel = "benign" | "phishing";

/**
 * One message from the untrusted content being analyzed.
 *
 * This mirrors the Python canonical `Message` contract used by datasets and the
 * API. `role` describes a participant in the analyzed conversation rather than
 * a model-provider chat role, and `text` stores the original message content.
 */
export interface Message {
  role: MessageRole;
  text: string;
}

/**
 * Exact quoted evidence supporting an assessment.
 *
 * UIs use `message_index` to find the containing request message and may use the
 * optional character offsets to highlight `quoted_text`. `tactic` records the
 * suspicious behavior the quote demonstrates. The server validates offsets
 * before returning this contract.
 */
export interface EvidenceSpan {
  message_index: number;
  quoted_text: string;
  tactic: string;
  start?: number | null;
  end?: number | null;
}

/**
 * Non-secret runtime and parsing details for a model-generated assessment.
 *
 * Developer views and experiment tooling use these fields to identify the
 * backend/model, inspect latency and token usage, preserve the raw response, and
 * surface format-recovery warnings. Application code should not interpret these
 * fields as part of the phishing verdict itself.
 */
export interface InferenceModelMetadata {
  backend: string;
  model_name: string;
  model_revision?: string | null;
  quantization?: string | null;
  latency_ms?: number | null;
  input_token_count?: number | null;
  output_token_count?: number | null;
  raw_output?: string | null;
  parsing_warnings: string[];
}

/**
 * Runtime-independent phishing assessment returned by TinySecLM.
 *
 * `label` and `risk_score` are the primary binary result. The remaining fields
 * optionally explain detected tactics, point to supporting message passages,
 * recommend a user action, and describe how the backend produced the result.
 */
export interface SecurityAssessment {
  label: SecurityLabel;
  risk_score: number;
  tactics: string[];
  evidence: EvidenceSpan[];
  recommended_action?: string | null;
  model_metadata?: InferenceModelMetadata | null;
}

/**
 * Stable input contract for `POST /v1/analyze`.
 *
 * Clients provide one or more messages and may supply a correlation ID. Model
 * selection and prompt construction are intentionally absent because the API,
 * not the UI, owns those concerns.
 */
export interface SecurityAnalysisRequest {
  messages: Message[];
  request_id?: string;
}

/**
 * Stable response envelope returned by `POST /v1/analyze`.
 *
 * It contains the parsed assessment, the request correlation ID when available,
 * and non-sensitive response-level warnings. Backend details live within the
 * nested assessment metadata rather than changing the client API.
 */
export interface SecurityAnalysisResponse {
  assessment: SecurityAssessment;
  request_id?: string | null;
  warnings: string[];
}

/** Metrics from one completed held-out run. All rates are between 0 and 1. */
export interface EvaluationExperimentMetrics {
  precision: number;
  recall: number;
  f1: number;
  false_positive_rate: number;
  valid_structured_output_rate: number;
  average_latency_ms?: number | null;
  total_records: number;
}

/** Non-sensitive row shown in the local model-evaluation inventory. */
export interface EvaluationExperimentSummary {
  run_id: string;
  model_name: string;
  backend: string;
  adapter_label?: string | null;
  dataset?: string | null;
  dataset_version?: string | null;
  dataset_split?: string | null;
  completed_at?: string | null;
  metrics: EvaluationExperimentMetrics;
}
