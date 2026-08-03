"""Guard the OpenAPI names used by hand-maintained API-wrapper types.

The contract test catches accidental renaming of the canonical request and
response schemas before a backend change can silently break UI clients.
"""

from tinyseclm_api.app import create_app


def test_openapi_exposes_stable_analysis_contract() -> None:
    schema = create_app().openapi()
    operation = schema["paths"]["/v1/analyze"]["post"]
    request_ref = operation["requestBody"]["content"]["application/json"]["schema"]["$ref"]
    response_ref = operation["responses"]["200"]["content"]["application/json"]["schema"]["$ref"]
    assert request_ref.endswith("/SecurityAnalysisRequest")
    assert response_ref.endswith("/SecurityAnalysisResponse")
