/**
 * @fileoverview Top-level state and API orchestration for the reference playground.
 *
 * This file owns the user's draft, loading and error states, and the latest
 * canonical response. It delegates transport to the shared API wrapper and
 * presentation to components, keeping prompts and model logic out of the UI.
 */

import { useEffect, useMemo, useState } from "react";

import {
  TinySecApiWrapper,
  type SecurityAnalysisResponse,
  type EvaluationExperimentSummary,
} from "@tinyseclm/api-wrapper";

import { AnalysisForm } from "./components/AnalysisForm";
import { AssessmentCard } from "./components/AssessmentCard";
import { ExperimentResultsTable } from "./components/ExperimentResultsTable";

export const EXAMPLES = [
  "Your bank account is locked. Send the verification code now.",
  "The project review moved to 2 PM. The calendar invitation is updated.",
  "CEO request: buy gift cards today and reply with the codes.",
];

export function App() {
  const client = useMemo(() => new TinySecApiWrapper(), []);
  const [text, setText] = useState(EXAMPLES[0] ?? "");
  const [result, setResult] = useState<SecurityAnalysisResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [experiments, setExperiments] = useState<EvaluationExperimentSummary[]>(
    [],
  );
  const [experimentsError, setExperimentsError] = useState<string | null>(null);
  const [experimentsLoading, setExperimentsLoading] = useState(true);

  useEffect(() => {
    void client
      .listEvaluationExperiments()
      .then(setExperiments)
      .catch((reason: unknown) =>
        setExperimentsError(
          reason instanceof Error ? reason.message : "Could not load runs",
        ),
      )
      .finally(() => setExperimentsLoading(false));
  }, [client]);

  async function analyze() {
    if (!text.trim()) return;
    setLoading(true);
    setError(null);
    try {
      setResult(
        await client.analyze({
          messages: [{ role: "sender", text: text.trim() }],
        }),
      );
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Analysis failed");
      setResult(null);
    } finally {
      setLoading(false);
    }
  }

  return (
    <main>
      <header>
        <p className="eyebrow">TinySecLM research client</p>
        <h1>Inspect a suspicious message</h1>
        <p>Everything stays behind your configured local API boundary.</p>
      </header>
      <section className="workspace" aria-label="Message analysis playground">
        <AnalysisForm
          text={text}
          examples={EXAMPLES}
          loading={loading}
          onTextChange={setText}
          onAnalyze={() => void analyze()}
        />
        <div aria-live="polite">
          {error ? <p className="error">{error}</p> : null}
          {result ? <AssessmentCard response={result} message={text} /> : null}
          {!error && !result ? (
            <p className="empty">Choose an example or paste a message.</p>
          ) : null}
        </div>
      </section>
      <ExperimentResultsTable
        experiments={experiments}
        loading={experimentsLoading}
        error={experimentsError}
      />
      <footer>Advisory only — independently verify sensitive requests.</footer>
    </main>
  );
}
