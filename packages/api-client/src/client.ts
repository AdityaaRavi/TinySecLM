import type { AnalysisRequest, AnalysisResponse } from "./types.js";

export interface TinySecClientOptions {
  baseUrl?: string;
  fetch?: typeof globalThis.fetch;
}

export class TinySecClient {
  readonly #baseUrl: string;
  readonly #fetch: typeof globalThis.fetch;

  public constructor(options: TinySecClientOptions = {}) {
    this.#baseUrl = (options.baseUrl ?? "").replace(/\/$/, "");
    this.#fetch = options.fetch ?? globalThis.fetch.bind(globalThis);
  }

  public async analyze(request: AnalysisRequest): Promise<AnalysisResponse> {
    const response = await this.#fetch(`${this.#baseUrl}/v1/analyze`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(request),
    });
    if (!response.ok) {
      const detail = await response.text();
      throw new Error(`TinySecLM API returned ${response.status}: ${detail}`);
    }
    return (await response.json()) as AnalysisResponse;
  }
}
