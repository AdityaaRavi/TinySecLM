interface Props {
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
}: Props) {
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
