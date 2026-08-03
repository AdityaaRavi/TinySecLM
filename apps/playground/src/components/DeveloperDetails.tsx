/**
 * @fileoverview Collapsible diagnostic view for backend response metadata.
 *
 * This presentational component exposes model identity, latency, and parsing
 * warnings to developers without mixing those details into the primary verdict
 * or making any inference decisions itself.
 */

import type { SecurityAnalysisResponse } from "@tinyseclm/api-wrapper";

export function DeveloperDetails({
  response,
}: {
  response: SecurityAnalysisResponse;
}) {
  const metadata = response.assessment.model_metadata;
  return (
    <details>
      <summary>Developer details</summary>
      <dl>
        <dt>Backend</dt>
        <dd>{metadata?.backend ?? "unknown"}</dd>
        <dt>Model</dt>
        <dd>{metadata?.model_name ?? "unknown"}</dd>
        <dt>Latency</dt>
        <dd>
          {metadata?.latency_ms == null
            ? "unknown"
            : `${metadata.latency_ms.toFixed(2)} ms`}
        </dd>
      </dl>
      {[...(metadata?.parsing_warnings ?? []), ...response.warnings].map(
        (warning) => (
          <p className="warning" key={warning}>
            {warning}
          </p>
        ),
      )}
    </details>
  );
}
