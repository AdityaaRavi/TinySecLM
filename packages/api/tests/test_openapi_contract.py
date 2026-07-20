from tinyseclm_api.app import create_app


def test_openapi_exposes_stable_analysis_contract() -> None:
    schema = create_app().openapi()
    operation = schema["paths"]["/v1/analyze"]["post"]
    request_ref = operation["requestBody"]["content"]["application/json"]["schema"]["$ref"]
    response_ref = operation["responses"]["200"]["content"]["application/json"]["schema"]["$ref"]
    assert request_ref.endswith("/AnalysisRequest")
    assert response_ref.endswith("/AnalysisResponse")
