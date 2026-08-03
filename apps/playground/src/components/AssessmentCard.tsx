/**
 * @fileoverview User-facing rendering of one canonical security assessment.
 *
 * The component displays verdict, risk, tactics, action, and evidence returned
 * by the API, then delegates diagnostic metadata to DeveloperDetails. It does
 * not calculate risk or reinterpret labels in the browser.
 */

import type { SecurityAnalysisResponse } from "@tinyseclm/api-wrapper";

import { DeveloperDetails } from "./DeveloperDetails";

/**
 * Data needed to render one completed API assessment in the playground.
 *
 * `response` supplies the canonical verdict, evidence, tactics, action, and
 * developer metadata. `message` is the original text shown in the form and is
 * used only to highlight server-validated evidence; the component performs no
 * classification or scoring of its own.
 */
interface AssessmentCardProps {
  response: SecurityAnalysisResponse;
  message: string;
}

export function AssessmentCard({ response, message }: AssessmentCardProps) {
  const { assessment } = response;
  const evidence = assessment.evidence.filter(
    (span) => span.message_index === 0,
  );
  return (
    <article className={`assessment ${assessment.label}`}>
      <div className="verdict-row">
        <div>
          <p className="eyebrow">Assessment</p>
          <h2>
            {assessment.label === "phishing"
              ? "Likely phishing"
              : "Likely benign"}
          </h2>
        </div>
        <div
          className="score"
          aria-label={`Risk score ${Math.round(assessment.risk_score * 100)} percent`}
        >
          {Math.round(assessment.risk_score * 100)}%<small>risk</small>
        </div>
      </div>
      <div className="risk-track">
        <span style={{ width: `${assessment.risk_score * 100}%` }} />
      </div>
      {evidence.length ? (
        <div>
          <h3>Evidence</h3>
          <p className="message-preview">
            {highlightEvidence(
              message,
              evidence.map((item) => item.quoted_text),
            )}
          </p>
        </div>
      ) : null}
      {assessment.tactics.length ? (
        <div className="tags">
          {assessment.tactics.map((tactic) => (
            <span key={tactic}>{tactic}</span>
          ))}
        </div>
      ) : null}
      {assessment.recommended_action ? (
        <p>
          <strong>Recommended action:</strong> {assessment.recommended_action}
        </p>
      ) : null}
      <DeveloperDetails response={response} />
    </article>
  );
}

function highlightEvidence(message: string, quotes: string[]) {
  const quote = quotes.find((candidate) => message.includes(candidate));
  if (!quote) return message;
  const start = message.indexOf(quote);
  return (
    <>
      {message.slice(0, start)}
      <mark>{quote}</mark>
      {message.slice(start + quote.length)}
    </>
  );
}
