from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import Session, sessionmaker

from yolo_factory.registry.models import Base
# Imported for its side effect: registers the auth tables on Base.metadata so
# create_all() provisions them on both new and existing databases.
from yolo_factory.auth import models as _auth_models  # noqa: F401
# Same side effect for the per-release feedback board tables.
from yolo_factory.feedback import models as _feedback_models  # noqa: F401
# And for the per-user AI connection and usage tables.
from yolo_factory.ai import models as _ai_models  # noqa: F401
from yolo_factory.migrations.ai_connection_protocol import migrate_ai_connection_protocol
from yolo_factory.migrations.annotation_drafts import migrate_annotation_drafts
from yolo_factory.migrations.frame_batch_params import migrate_frame_batch_params
from yolo_factory.migrations.frame_lifecycle import migrate_frame_lifecycle
from yolo_factory.migrations.dataset_release_display_name import migrate_dataset_release_display_name
from yolo_factory.migrations.imported_models import migrate_imported_models
from yolo_factory.migrations.inference_archive import migrate_inference_archive
from yolo_factory.migrations.model_versions import migrate_model_versions
from yolo_factory.migrations.task_display_name import migrate_task_display_name
from yolo_factory.migrations.task_class_examples import migrate_task_class_examples
from yolo_factory.migrations.video_collection_indexes import migrate_video_collection_indexes
from yolo_factory.migrations.training_run_indexes import migrate_training_run_indexes
from yolo_factory.migrations.training_run_note import migrate_training_run_note
from yolo_factory.migrations.business_ownership import migrate_business_ownership
from yolo_factory.migrations.hard_examples import migrate_hard_examples


@dataclass(frozen=True)
class Registry:
    engine: Engine
    sessions: sessionmaker[Session]


def _enable_sqlite_constraints(
    dbapi_connection: object,
    connection_record: object,
) -> None:
    del connection_record
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.execute("PRAGMA journal_mode=WAL")
    cursor.execute("PRAGMA synchronous=NORMAL")
    cursor.execute("PRAGMA busy_timeout=5000")
    cursor.close()


def create_registry(path: Path) -> Registry:
    path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(
        f"sqlite:///{path.as_posix()}",
        connect_args={"timeout": 5.0},
        future=True,
    )
    event.listen(engine, "connect", _enable_sqlite_constraints)
    Base.metadata.create_all(engine)
    migrate_ai_connection_protocol(path)
    migrate_annotation_drafts(path)
    migrate_frame_lifecycle(path)
    migrate_frame_batch_params(path)
    migrate_dataset_release_display_name(path)
    migrate_imported_models(path)
    migrate_inference_archive(path)
    migrate_model_versions(path)
    migrate_task_display_name(path)
    migrate_task_class_examples(path)
    migrate_video_collection_indexes(path)
    migrate_training_run_indexes(path)
    migrate_training_run_note(path)
    migrate_business_ownership(path)
    migrate_hard_examples(path)
    return Registry(
        engine=engine,
        sessions=sessionmaker(bind=engine, expire_on_commit=False),
    )


@contextmanager
def session_scope(registry: Registry) -> Iterator[Session]:
    session = registry.sessions()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
