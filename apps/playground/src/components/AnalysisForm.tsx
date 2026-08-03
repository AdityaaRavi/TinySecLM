/**
 * @fileoverview Controlled message-entry form for the local playground.
 *
 * The component renders the multiline input, fixture example buttons, and
 * submit state supplied by its parent. It contains no HTTP, prompt, label, or
 * inference behavior.
 */

/**
 * State and callbacks supplied by the playground container to the input form.
 *
 * The form is deliberately controlled: `text`, examples, and loading state come
 * from `App`, while callbacks report edits and analysis requests. Keeping the
 * interface free of API or model types prevents this presentational component
 * from acquiring inference logic.
 */
interface AnalysisFormProps {
  text: string;
  examples: string[];
  loading: boolean;
  onTextChange: (value: string) => void;
  onAnalyze: () => void;
}

export function AnalysisForm({
  text,
  examples,
  loading,
  onTextChange,
  onAnalyze,
}: AnalysisFormProps) {
  return (
    <div className="form-card">
      <label htmlFor="message">Message or conversation</label>
      <textarea
        id="message"
        rows={10}
        value={text}
        onChange={(event) => onTextChange(event.target.value)}
        placeholder="Paste untrusted content here…"
      />
      <div className="examples" aria-label="Example messages">
        {examples.map((example, index) => (
          <button
            className="example"
            type="button"
            key={example}
            onClick={() => onTextChange(example)}
          >
            Example {index + 1}
          </button>
        ))}
      </div>
      <button
        className="analyze"
        type="button"
        disabled={loading || !text.trim()}
        onClick={onAnalyze}
      >
        {loading ? "Analyzing…" : "Analyze message"}
      </button>
    </div>
  );
}
