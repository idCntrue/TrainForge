from __future__ import annotations

import logging
import os

from sqlalchemy.exc import IntegrityError

from yolo_factory.auth.service import AuthService, UserView

logger = logging.getLogger(__name__)

DEFAULT_ADMIN_USERNAME = "admin"
DEFAULT_ADMIN_PASSWORD = "admin123"


def bootstrap_super_admin(
    service: AuthService, environment=os.environ
) -> UserView | None:
    if service.super_admin_exists():
        return None
    username = (environment.get("YOLO_FACTORY_ADMIN_USERNAME") or DEFAULT_ADMIN_USERNAME).strip()
    password = environment.get("YOLO_FACTORY_ADMIN_PASSWORD") or DEFAULT_ADMIN_PASSWORD
    try:
        user = service.create_super_admin(
            username=username,
            password=password,
            must_change_password=service.settings.force_password_change,
        )
    except IntegrityError:
        # Another process won the bootstrap race; the unique index did its job.
        return None
    if password == DEFAULT_ADMIN_PASSWORD:
        logger.warning(
            "super admin %s was created with the default password; run "
            "`yolo-factory auth reset-password %s` or set AUTH_FORCE_PASSWORD_CHANGE=1 "
            "before exposing this instance",
            username,
            username,
        )
    return user
