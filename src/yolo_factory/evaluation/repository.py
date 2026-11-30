from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import datetime, timezone

from sqlalchemy import delete, func, select

from yolo_factory.registry.database import Registry, session_scope
from yolo_factory.registry.models import EvaluationRunRecord


class ActiveEvaluationRunDeletion(ValueError):
    pass


class EvaluationRunRepository:
    def __init__(self, registry: Registry) -> None:
        self._registry = registry

    def create(
        self,
        *,
        run_id: str,
        kind: str,
        config: dict,
        model_version_id: str | None = None,
        inference_run_id: str | None = None,
        dataset_release_id: str | None = None,
    ) -> dict:
        with session_scope(self._registry) as session:
            session.add(EvaluationRunRecord(
                id=run_id,
                kind=kind,
                model_version_id=model_version_id,
                inference_run_id=inference_run_id,
                dataset_release_id=dataset_release_id,
                config_json=json.dumps(config, sort_keys=True),
                status="queued",
                progress=0,
                message="Queued",
            ))
        return self.get_required(run_id)

    def get_required(self, run_id: str) -> dict:
        with session_scope(self._registry) as session:
            record = session.get(EvaluationRunRecord, run_id)
            if record is None:
                raise KeyError(run_id)
            return _to_dict(record)

    def list(
        self,
        *,
        kind: str | None = None,
        status: str | None = None,
        statuses: Sequence[str] | None = None,
        model_version_id: str | None = None,
        inference_run_id: str | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[dict]:
        statement = select(EvaluationRunRecord)
        if kind is not None:
            statement = statement.where(EvaluationRunRecord.kind == kind)
        if statuses:
            statement = statement.where(EvaluationRunRecord.status.in_(list(statuses)))
        elif status is not None:
            statement = statement.where(EvaluationRunRecord.status == status)
        if model_version_id is not None:
            statement = statement.where(EvaluationRunRecord.model_version_id == model_version_id)
        if inference_run_id is not None:
            statement = statement.where(EvaluationRunRecord.inference_run_id == inference_run_id)
        statement = statement.order_by(
            EvaluationRunRecord.created_at.desc(),
            EvaluationRunRecord.id.desc(),
        )
        if offset:
            statement = statement.offset(offset)
        if limit is not None:
            statement = statement.limit(limit)
        with session_scope(self._registry) as session:
            return [_to_dict(record) for record in session.scalars(statement)]

    def update(
        self,
        run_id: str,
        status: str,
        *,
        progress: float,
        message: str,
        pid: int | None = None,
        run_directory: str | None = None,
        output_directory: str | None = None,
        result_path: str | None = None,
    ) -> dict:
        with session_scope(self._registry) as session:
            record = session.get(EvaluationRunRecord, run_id)
            if record is None:
                raise KeyError(run_id)
            record.status = status
            record.progress = progress
            record.message = message
            if pid is not None:
                record.pid = pid
            if run_directory is not None:
                record.run_directory = run_directory
            if output_directory:
                record.output_directory = output_directory
            if result_path:
                record.result_path = result_path
            if status in {"completed", "failed", "cancelled", "interrupted"}:
                record.finished_at = datetime.now(timezone.utc)
        return self.get_required(run_id)

    def delete(self, run_id: str) -> dict:
        with session_scope(self._registry) as session:
            record = session.get(EvaluationRunRecord, run_id)
            if record is None:
                raise KeyError(run_id)
            if record.status in {"queued", "running"}:
                raise ActiveEvaluationRunDeletion("active evaluation runs cannot be deleted")
            run = _to_dict(record)
            session.delete(record)
            return run

    def purge_for_models(self, model_ids: Sequence[str]) -> int:
        if not model_ids:
            return 0
        with session_scope(self._registry) as session:
            result = session.execute(
                delete(EvaluationRunRecord).where(EvaluationRunRecord.model_version_id.in_(list(model_ids)))
            )
            return int(result.rowcount or 0)

    def count(self, *, kind: str | None = None, status: str | None = None) -> int:
        statement = select(func.count()).select_from(EvaluationRunRecord)
        if kind is not None:
            statement = statement.where(EvaluationRunRecord.kind == kind)
        if status is not None:
            statement = statement.where(EvaluationRunRecord.status == status)
        with session_scope(self._registry) as session:
            return int(session.scalar(statement) or 0)


def _to_dict(record: EvaluationRunRecord) -> dict:
    return {
        "id": record.id,
        "kind": record.kind,
        "model_version_id": record.model_version_id,
        "inference_run_id": record.inference_run_id,
        "dataset_release_id": record.dataset_release_id,
        "config": json.loads(record.config_json),
        "status": record.status,
        "progress": record.progress,
        "message": record.message,
        "run_directory": record.run_directory,
        "output_directory": record.output_directory,
        "result_path": record.result_path,
        "pid": record.pid,
        "created_at": record.created_at,
        "updated_at": record.updated_at,
        "finished_at": record.finished_at,
    }
