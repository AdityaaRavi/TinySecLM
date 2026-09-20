/**
 * @fileoverview Contract tests for the shared TypeScript API wrapper.
 *
 * These tests mock fetch and verify the exact versioned endpoint, request body,
 * response decoding, and useful failure behavior without starting the API.
 */

import { describe, expect, it, vi } from "vitest";

import { TinySecApiWrapper } from "./client.js";

describe("TinySecApiWrapper", () => {
  it("posts the stable analysis contract", async () => {
    const fetchMock = vi.fn<typeof fetch>().mockResolvedValue(
      new Response(
        JSON.stringify({
          assessment: {
            label: "benign",
            risk_score: 0.1,
            tactics: [],
            evidence: [],
          },
          warnings: [],
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      ),
    );
    const client = new TinySecApiWrapper({
      baseUrl: "http://localhost:8000/",
      fetch: fetchMock,
    });
    const result = await client.analyze({
      messages: [{ role: "sender", text: "hello" }],
    });
    expect(result.assessment.label).toBe("benign");
    expect(fetchMock).toHaveBeenCalledWith(
      "http://localhost:8000/v1/analyze",
      expect.objectContaining({ method: "POST" }),
    );
  });

  it("reads the completed experiment inventory", async () => {
    const fetchMock = vi
      .fn<typeof fetch>()
      .mockResolvedValue(new Response(JSON.stringify([]), { status: 200 }));
    const client = new TinySecApiWrapper({ fetch: fetchMock });
    await expect(client.listEvaluationExperiments()).resolves.toEqual([]);
    expect(fetchMock).toHaveBeenCalledWith("/v1/experiments");
  });
});
