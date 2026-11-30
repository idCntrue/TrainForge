import io
import json
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient

from yolo_factory.api.app import create_app
from tests.integration.test_model_api import PassingGates, _storage


def _model_with_gates(client: TestClient) -> str:
    created = client.post(
        "/api/model-versions",
        json={"training_run_id": "training-001", "name": "lights", "version": "1.0.0"},
    )
    assert created.status_code == 201
    model_id = created.json()["id"]
    gated = client.post(f"/api/model-versions/{model_id}/gates")
    assert gated.status_code == 200
    return model_id


def test_delivery_report_serves_summary_document_and_package(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    with TestClient(create_app(storage_root=storage, training_engine="simulation", model_gate_executor=PassingGates())) as client:
        model_id = _model_with_gates(client)
        query = {"release_id": "dataset-lights-1.0.0", "model_id": model_id}

        summary = client.get("/api/delivery-reports/summary", params=query)
        assert summary.status_code == 200
        body = summary.json()
        assert body["selection"] == {
            "release_id": "dataset-lights-1.0.0",
            "training_run_id": "training-001",
            "model_id": model_id,
            "evaluation_id": None,
        }
        assert body["verdict"]["status"] == "trial"
        assert body["verdict"]["headline"]
        assert isinstance(body["warnings"], list)
        assert body["model"]["model_id"] == model_id
        assert body["filename"].endswith(".zip")
        assert body["report_id"] in body["filename"]

        document = client.get("/api/delivery-reports/document", params=query)
        assert document.status_code == 200
        assert document.headers["content-type"].startswith("text/html")
        assert document.headers["x-frame-options"] == "SAMEORIGIN"
        assert document.headers["cache-control"] == "no-store"
        assert body["report_id"] in document.text

        package = client.get("/api/delivery-reports/package", params=query)
        assert package.status_code == 200
        assert package.headers["content-type"] == "application/zip"
        assert package.headers["content-disposition"].startswith("attachment;")
        assert "filename*" in package.headers["content-disposition"]
        with zipfile.ZipFile(io.BytesIO(package.content)) as archive:
            names = set(archive.namelist())
            assert "report.html" in names
            assert "交付清单.md" in names
            manifest = json.loads(archive.read("证据/test-metrics.json").decode("utf-8"))
            assert manifest["overall"]["map50_95_box"] == 0.6


def test_delivery_report_rejects_unknown_scope(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    with TestClient(create_app(storage_root=storage, training_engine="simulation", model_gate_executor=PassingGates())) as client:
        _model_with_gates(client)

        missing = client.get("/api/delivery-reports/summary", params={"release_id": "does-not-exist"})
        assert missing.status_code == 404

        no_release = client.get("/api/delivery-reports/summary")
        assert no_release.status_code == 422

        wrong_run = client.get(
            "/api/delivery-reports/summary",
            params={"release_id": "dataset-lights-1.0.0", "training_run_id": "unknown-run"},
        )
        assert wrong_run.status_code == 404

        unknown_model = client.get(
            "/api/delivery-reports/summary",
            params={"release_id": "dataset-lights-1.0.0", "model_id": "unknown-model"},
        )
        assert unknown_model.status_code == 404
