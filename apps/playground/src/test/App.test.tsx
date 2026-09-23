/**
 * @fileoverview Smoke tests for the playground's API-driven user flow.
 *
 * The suite stubs browser fetch, submits a message through the rendered app,
 * and verifies that loading completes and the canonical verdict is displayed.
 */

import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { App } from "../App";

afterEach(() => vi.restoreAllMocks());

describe("App", () => {
  it("analyzes through the API wrapper and shows a verdict", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation((request) => {
      const url =
        typeof request === "string"
          ? request
          : request instanceof URL
            ? request.href
            : request.url;
      if (url.endsWith("/v1/experiments")) {
        return Promise.resolve(
          new Response(JSON.stringify([]), { status: 200 }),
        );
      }
      return Promise.resolve(
        new Response(
          JSON.stringify({
            assessment: {
              label: "phishing",
              risk_score: 0.92,
              tactics: ["urgency"],
              evidence: [],
              model_metadata: {
                backend: "mock",
                model_name: "mock-security-model",
                parsing_warnings: [],
              },
            },
            warnings: [],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
      );
    });
    render(<App />);
    fireEvent.click(screen.getByRole("button", { name: "Analyze message" }));
    await waitFor(() =>
      expect(screen.getByText("Likely phishing")).toBeInTheDocument(),
    );
    expect(screen.getByText("92%")).toBeInTheDocument();
    expect(screen.getByText("Model comparison")).toBeInTheDocument();
  });

  it("shows saved model metrics with hoverable metric explanations", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation((request) => {
      const url =
        typeof request === "string"
          ? request
          : request instanceof URL
            ? request.href
            : request.url;
      if (url.endsWith("/v1/experiments")) {
        return Promise.resolve(
          new Response(
            JSON.stringify([
              {
                run_id: "qwen-lora-validation",
                model_name: "Qwen2.5-1.5B-Instruct",
                backend: "local-mlx",
                adapter_label: "MeAJOR LoRA, 600 steps",
                dataset: "MeAJOR",
                dataset_split: "validation",
                metrics: {
                  precision: 0.8,
                  recall: 0.9,
                  f1: 0.85,
                  false_positive_rate: 0.1,
                  valid_structured_output_rate: 1,
                  average_latency_ms: 120,
                  total_records: 50,
                },
              },
            ]),
            { status: 200 },
          ),
        );
      }
      return Promise.resolve(new Response(JSON.stringify({}), { status: 200 }));
    });
    render(<App />);
    expect(await screen.findByText("qwen-lora-validation")).toBeInTheDocument();
    expect(screen.getByText("85.0%")).toBeInTheDocument();
    expect(
      screen.getByTitle(/share that truly were phishing/i),
    ).toBeInTheDocument();
  });
});
