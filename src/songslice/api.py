from __future__ import annotations

import shutil
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from songslice.pipeline import AnalysisResult, analyze_file


def _package_web_dir() -> Path:
    return Path(__file__).parent / "web"


def _job_payload(
    job_id: str,
    status: str,
    result: AnalysisResult | None,
    error: str | None,
) -> dict[str, Any]:
    files: list[str] = []
    timeline: dict[str, Any] | None = None
    if result is not None:
        files = sorted(path.name for path in result.output_dir.iterdir() if path.is_file())
        timeline = result.timeline.to_dict()
    return {
        "id": job_id,
        "status": status,
        "progress": 1.0 if status == "complete" else 0.0,
        "timeline": timeline,
        "files": files,
        "error": error,
    }


def _resolve_output_file(output_dir: Path, filename: str) -> Path:
    output_root = output_dir.resolve()
    file_path = (output_root / filename).resolve()
    if file_path.parent != output_root:
        raise HTTPException(status_code=404, detail="file not found")
    return file_path


def create_app(work_dir: str | Path | None = None) -> FastAPI:
    app = FastAPI(title="SongSlice")
    base_dir = Path(work_dir) if work_dir is not None else Path.cwd() / ".songslice"
    uploads_dir = base_dir / "uploads"
    exports_dir = base_dir / "exports"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    exports_dir.mkdir(parents=True, exist_ok=True)

    jobs: dict[str, dict[str, Any]] = {}

    @app.post("/api/jobs")
    async def create_job(
        file: UploadFile = File(...),
        min_section_seconds: float = Form(8.0),
        max_sections: int = Form(16),
    ) -> dict[str, Any]:
        job_id = uuid.uuid4().hex
        job_upload_dir = uploads_dir / job_id
        job_output_dir = exports_dir / job_id
        job_upload_dir.mkdir(parents=True, exist_ok=True)
        job_output_dir.mkdir(parents=True, exist_ok=True)
        upload_name = Path(file.filename or "upload").name
        input_path = job_upload_dir / upload_name

        with input_path.open("wb") as handle:
            shutil.copyfileobj(file.file, handle)

        jobs[job_id] = {
            "status": "running",
            "result": None,
            "error": None,
            "output_dir": job_output_dir,
        }
        try:
            result = analyze_file(
                input_path,
                job_output_dir,
                min_section_seconds=min_section_seconds,
                max_sections=max_sections,
            )
            jobs[job_id].update({"status": "complete", "result": result})
        except Exception as exc:
            jobs[job_id].update({"status": "error", "error": str(exc)})

        return _job_payload(
            job_id,
            jobs[job_id]["status"],
            jobs[job_id]["result"],
            jobs[job_id]["error"],
        )

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str) -> dict[str, Any]:
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="job not found")
        return _job_payload(job_id, job["status"], job["result"], job["error"])

    @app.get("/api/jobs/{job_id}/files/{filename}")
    def get_job_file(job_id: str, filename: str) -> FileResponse:
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="job not found")
        file_path = _resolve_output_file(Path(job["output_dir"]), filename)
        if not file_path.exists() or not file_path.is_file():
            raise HTTPException(status_code=404, detail="file not found")
        return FileResponse(file_path, filename=filename)

    web_dir = _package_web_dir()
    if web_dir.exists():
        app.mount("/", StaticFiles(directory=web_dir, html=True), name="web")

    return app


app = create_app()
