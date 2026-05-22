from fastapi.testclient import TestClient

from songslice.api import create_app


def test_api_creates_job_and_returns_timeline(tmp_path, sine_wave, write_wav):
    input_path = tmp_path / "song.wav"
    write_wav(input_path, sine_wave(220, 2.5), 22050)
    client = TestClient(create_app(work_dir=tmp_path / "work"))

    with input_path.open("rb") as handle:
        response = client.post(
            "/api/jobs",
            files={"file": ("song.wav", handle, "audio/wav")},
            data={"min_section_seconds": "1.0", "max_sections": "4"},
        )

    assert response.status_code == 200
    job = response.json()
    assert job["status"] == "complete"
    assert job["timeline"]["sections"]
    assert "sections.json" in job["files"]


def test_api_downloads_exported_file(tmp_path, sine_wave, write_wav):
    input_path = tmp_path / "song.wav"
    write_wav(input_path, sine_wave(220, 2.5), 22050)
    client = TestClient(create_app(work_dir=tmp_path / "work"))

    with input_path.open("rb") as handle:
        job = client.post(
            "/api/jobs",
            files={"file": ("song.wav", handle, "audio/wav")},
            data={"min_section_seconds": "1.0", "max_sections": "4"},
        ).json()

    filename = job["files"][0]
    response = client.get(f"/api/jobs/{job['id']}/files/{filename}")

    assert response.status_code == 200
    assert response.content
