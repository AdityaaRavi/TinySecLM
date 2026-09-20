/**
 * @fileoverview Stable TypeScript wrapper for TinySecLM's local analysis API.
 *
 * TinySecApiWrapper accepts canonical typed requests, performs the versioned HTTP
 * call, validates transport success, and returns typed responses. It is the only
 * API access layer needed by the playground and future UI clients.
 */

import type {
  EvaluationExperimentSummary,
  SecurityAnalysisRequest,
  SecurityAnalysisResponse,
} from "./types.js";

/**
 * Construction options for the stable TinySecLM API wrapper.
 *
 * Applications set `baseUrl` when the API is hosted on a different origin and
 * may inject a compatible `fetch` implementation for tests or non-browser
 * runtimes. The options intentionally contain no model, prompt, or label logic;
 * those concerns remain behind the HTTP API.
 */
export interface TinySecApiWrapperOptions {
  baseUrl?: string;
  fetch?: typeof globalThis.fetch;
}

/**
 * Thin client for TinySecLM's versioned local analysis API.
 *
 * Web, extension, native-wrapper, and command-line frontends can use this class
 * without knowing which inference backend is active. An instance stores only a
 * normalized API base URL and the fetch function used for transport. `analyze`
 * posts the shared request contract, returns the shared response contract, and
 * converts non-success HTTP responses into actionable JavaScript errors.
 */
export class TinySecApiWrapper {
  readonly #baseUrl: string;
  readonly #fetch: typeof globalThis.fetch;

  public constructor(options: TinySecApiWrapperOptions = {}) {
    this.#baseUrl = (options.baseUrl ?? "").replace(/\/$/, "");
    this.#fetch = options.fetch ?? globalThis.fetch.bind(globalThis);
  }

  public async analyze(
    request: SecurityAnalysisRequest,
  ): Promise<SecurityAnalysisResponse> {
    const response = await this.#fetch(`${this.#baseUrl}/v1/analyze`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(request),
    });
    if (!response.ok) {
      const detail = await response.text();
      throw new Error(`TinySecLM API returned ${response.status}: ${detail}`);
    }
    return (await response.json()) as SecurityAnalysisResponse;
  }

  /** List completed local evaluation runs without transferring predictions or messages. */
  public async listEvaluationExperiments(): Promise<
    EvaluationExperimentSummary[]
  > {
    const response = await this.#fetch(`${this.#baseUrl}/v1/experiments`);
    if (!response.ok) {
      const detail = await response.text();
      throw new Error(`TinySecLM API returned ${response.status}: ${detail}`);
    }
    return (await response.json()) as EvaluationExperimentSummary[];
  }
}
