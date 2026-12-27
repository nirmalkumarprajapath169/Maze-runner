from web_app import app, state, configure


def test_browser_dashboard_and_demo_api():
    client = app.test_client()
    page = client.get("/")
    assert page.status_code == 200 and b"Maze Runner" in page.data

    state["env"], state["agent"] = configure("easy", 17, load_model=False)
    state["training"] = False
    state["run"] = None
    status = client.get("/api/state")
    assert status.status_code == 200 and status.json["rows"] == 7

    started = client.post("/api/run/start", json={"mode": "random"})
    assert started.status_code == 200 and started.json["run"]["mode"] == "random"
    stepped = client.post("/api/run/step", json={})
    assert stepped.status_code == 200 and stepped.json["run"]["steps"] == 1


def test_browser_rejects_invalid_training_settings():
    client = app.test_client()
    response = client.post("/api/train", json={"difficulty": "impossible", "episodes": 5})
    assert response.status_code == 400
