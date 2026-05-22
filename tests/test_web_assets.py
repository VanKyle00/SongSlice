from fastapi.testclient import TestClient

from songslice.api import create_app


def test_web_homepage_served(tmp_path):
    client = TestClient(create_app(work_dir=tmp_path / "work"))

    response = client.get("/")

    assert response.status_code == 200
    assert "SongSlice" in response.text
    assert 'id="upload-form"' in response.text
