"""Contract tests for the dashboard's read-only platform evidence."""


def test_platform_summary_exposes_safe_operational_evidence(client):
    response = client.get("/platform/summary")

    assert response.status_code == 200
    payload = response.json()
    assert payload["service"] == "ready"
    assert payload["canary_fraction"] == 0.10
    assert {model["stage"] for model in payload["models"]} == {"production", "canary"}
    assert payload["batch"]["rows"] > 0
    assert payload["controls"]["approval_boundary"] == "draft only; human release"
    assert "deepseek_api_key" not in payload
