/** Display completed local model runs from the versioned API experiment inventory. */

import type { EvaluationExperimentSummary } from "@tinyseclm/api-wrapper";

interface ExperimentResultsTableProps {
  experiments: EvaluationExperimentSummary[];
  loading: boolean;
  error: string | null;
}

function percentage(value: number): string {
  return `${(value * 100).toFixed(1)}%`;
}

function MetricHeader({ label, meaning }: { label: string; meaning: string }) {
  return (
    <th scope="col">
      <abbr title={meaning}>{label}</abbr>
    </th>
  );
}

export function ExperimentResultsTable({
  experiments,
  loading,
  error,
}: ExperimentResultsTableProps) {
  return (
    <section
      className="experiment-results"
      aria-labelledby="experiment-results-heading"
    >
      <div>
        <p className="eyebrow">Completed evaluations</p>
        <h2 id="experiment-results-heading">Model comparison</h2>
        <p className="results-intro">
          Metrics are from saved held-out runs only. Hover a metric heading for
          what it means.
        </p>
      </div>
      {loading ? <p className="empty">Loading completed runs…</p> : null}
      {error ? <p className="error">{error}</p> : null}
      {!loading && !error && experiments.length === 0 ? (
        <p className="empty">
          No completed evaluations yet. Once a base model or adapter is
          evaluated, its metrics will appear here.
        </p>
      ) : null}
      {!loading && !error && experiments.length > 0 ? (
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                <th scope="col">Run</th>
                <th scope="col">Model</th>
                <th scope="col">Data</th>
                <MetricHeader
                  label="Precision"
                  meaning="Of messages this model flagged as phishing, the share that truly were phishing. Higher precision means fewer false alarms."
                />
                <MetricHeader
                  label="Recall"
                  meaning="Of the phishing messages present, the share this model caught. Higher recall means fewer missed attacks."
                />
                <MetricHeader
                  label="F1"
                  meaning="One balanced score combining precision and recall. It is useful when neither false alarms nor missed phishing should dominate the decision."
                />
                <MetricHeader
                  label="False-positive rate"
                  meaning="Of legitimate messages, the share incorrectly flagged as phishing. For TinySecLM, lower is especially important to avoid disrupting normal communication."
                />
                <MetricHeader
                  label="Valid output"
                  meaning="The share of responses that followed the required structured JSON format and could be scored automatically. Higher means the model is more reliable to integrate."
                />
                <MetricHeader
                  label="Mean latency"
                  meaning="Average time to analyze one example on the recorded hardware. Lower is better for responsive on-device use; compare only like-for-like hardware."
                />
              </tr>
            </thead>
            <tbody>
              {experiments.map((experiment) => (
                <tr key={experiment.run_id}>
                  <td>{experiment.run_id}</td>
                  <td>
                    {experiment.model_name}
                    {experiment.adapter_label
                      ? ` + ${experiment.adapter_label}`
                      : ""}
                    <small>{experiment.backend}</small>
                  </td>
                  <td>
                    {experiment.dataset ?? "Unknown"} ·{" "}
                    {experiment.dataset_split ?? "Unknown"}
                    <small>{experiment.metrics.total_records} examples</small>
                  </td>
                  <td>{percentage(experiment.metrics.precision)}</td>
                  <td>{percentage(experiment.metrics.recall)}</td>
                  <td>{percentage(experiment.metrics.f1)}</td>
                  <td>{percentage(experiment.metrics.false_positive_rate)}</td>
                  <td>
                    {percentage(
                      experiment.metrics.valid_structured_output_rate,
                    )}
                  </td>
                  <td>
                    {experiment.metrics.average_latency_ms == null
                      ? "—"
                      : `${experiment.metrics.average_latency_ms.toFixed(0)} ms`}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : null}
    </section>
  );
}
