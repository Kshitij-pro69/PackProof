from fastapi.testclient import TestClient

from src.labellens.api import app

client = TestClient(app)


def test_health_endpoint():
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "tagger_available" in body


def test_check_endpoint_no_added_sugar_with_sugar():
    resp = client.post(
        "/api/check",
        json={
            "claims": ["No added sugar"],
            "ingredients_text": "sugar, oats",
            "is_beverage": False,
            "is_juice": False,
            "product_type": "breakfast_cereals",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["verdicts"]) == 1
    assert body["verdicts"][0]["claim"] == "no_added_sugar"
    assert body["verdicts"][0]["verdict"] == "does_not_match"
    assert len(body["ingredients"]) == 2
    assert isinstance(body["estimates"], dict)
