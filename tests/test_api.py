VALID_PAYLOAD = {
    "Pclass": 1,
    "Sex": "female",
    "Age": 29,
    "SibSp": 0,
    "Parch": 0,
    "Fare": 100.0,
    "Embarked": "S",
}


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_version(client):
    response = client.get("/version")
    assert response.status_code == 200
    assert response.json()["model_name"] == "titanic-survival"


def test_ui_serves_html(client):
    response = client.get("/ui")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]


def test_predict_returns_a_probability(client):
    response = client.post("/predict", json=VALID_PAYLOAD)
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["probability"] <= 1.0
    assert isinstance(body["survived"], bool)
    assert body["model_version"] == "test"


def test_predict_rejects_invalid_sex(client):
    payload = {**VALID_PAYLOAD, "Sex": "unknown"}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_rejects_invalid_embarked(client):
    payload = {**VALID_PAYLOAD, "Embarked": "X"}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
