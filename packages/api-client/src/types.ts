export type MessageRole = "sender" | "recipient" | "system" | "unknown";
export type SecurityLabel = "benign" | "phishing";

export interface Message {
  role: MessageRole;
  text: string;
}

export interface EvidenceSpan {
  message_index: number;
  quoted_text: string;
  tactic: string;
  start?: number | null;
  end?: number | null;
}

export interface ModelMetadata {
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

export interface SecurityAssessment {
  label: SecurityLabel;
  risk_score: number;
  tactics: string[];
  evidence: EvidenceSpan[];
  recommended_action?: string | null;
  model_metadata?: ModelMetadata | null;
}

export interface AnalysisRequest {
  messages: Message[];
  request_id?: string;
}

export interface AnalysisResponse {
  assessment: SecurityAssessment;
  request_id?: string | null;
  warnings: string[];
}
