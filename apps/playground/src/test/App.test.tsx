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
  it("analyzes through the HTTP client and shows a verdict", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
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
    render(<App />);
    fireEvent.click(screen.getByRole("button", { name: "Analyze message" }));
    await waitFor(() =>
      expect(screen.getByText("Likely phishing")).toBeInTheDocument(),
    );
    expect(screen.getByText("92%")).toBeInTheDocument();
  });
});
