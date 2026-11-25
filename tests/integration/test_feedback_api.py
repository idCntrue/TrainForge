from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from yolo_factory import APP_VERSION
from yolo_factory.api.app import create_app

ADMIN = ("admin", "admin123")
MEMBER_PASSWORD = "member12345"


@pytest.fixture
def storage(tmp_path: Path) -> Path:
    return tmp_path / "storage"


@pytest.fixture
def app(storage: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("AUTH_FORCE_PASSWORD_CHANGE", "0")
    monkeypatch.setenv("YOLO_FACTORY_FEEDBACK_RATE_LIMIT", "1000")
    return create_app(
        storage_root=storage, training_engine="simulation", auth_enabled=True
    )


def login(client: TestClient, username: str, password: str) -> TestClient:
    response = client.post(
        "/api/auth/login", json={"username": username, "password": password}
    )
    assert response.status_code == 200, response.text
    return client


def admin_client(app) -> TestClient:
    return login(TestClient(app), *ADMIN)


def member(app, username: str) -> TestClient:
    app.state.auth.create_user(
        username=username,
        display_name=username.title(),
        password=MEMBER_PASSWORD,
        actor=None,
        must_change_password=False,
    )
    return login(TestClient(app), username, MEMBER_PASSWORD)


def current_release(client: TestClient) -> dict:
    releases = client.get("/api/releases").json()
    return next(item for item in releases if item["is_current"])


def post(client: TestClient, release_id: str, body: str, category: str = "feature") -> dict:
    response = client.post(
        f"/api/releases/{release_id}/feedback",
        json={"category": category, "body": body},
    )
    assert response.status_code == 201, response.text
    return response.json()


# ------------------------------------------------------------------ versions


def test_current_version_board_is_created_from_changelog(app) -> None:
    client = admin_client(app)
    releases = client.get("/api/releases").json()
    assert len(releases) == 1
    board = releases[0]
    assert board["version"] == APP_VERSION
    assert board["is_current"] is True
    assert board["title"] == f"{APP_VERSION} 版本"
    assert board["notes"], "release notes should be seeded from CHANGELOG.md"
    assert board["post_count"] == 0
    assert board["unread_count"] == 0


def test_only_super_admin_creates_versions(app) -> None:
    client = admin_client(app)
    alice = member(app, "alice")
    denied = alice.post("/api/releases", json={"version": "9.9.9"})
    assert denied.status_code == 403

    created = client.post(
        "/api/releases", json={"version": "9.9.9", "title": "内测版"}
    )
    assert created.status_code == 201, created.text
    assert created.json()["is_current"] is False
    assert client.post("/api/releases", json={"version": "9.9.9"}).status_code == 409

    updated = client.patch(
        f"/api/releases/{created.json()['id']}", json={"notes": "手动写的说明"}
    )
    assert updated.status_code == 200
    assert updated.json()["notes"] == "手动写的说明"
    versions = [item["version"] for item in client.get("/api/releases").json()]
    assert versions[0] == APP_VERSION  # current first
    assert "9.9.9" in versions


# ------------------------------------------------------------------ posts


def test_post_reply_and_status_timeline(app) -> None:
    client = admin_client(app)
    alice = member(app, "alice")
    bob = member(app, "bob")
    release = current_release(client)

    first = post(alice, release["id"], "希望支持按类别导出统计", "feature")
    assert first["seq"] == 1
    assert first["status"] == "open"
    assert first["author"]["display_name"] == "Alice"

    reply = bob.post(f"/api/feedback/{first['id']}/replies", json={"body": "同意"})
    assert reply.status_code == 201, reply.text

    denied = bob.patch(f"/api/feedback/{first['id']}", json={"status": "planned"})
    assert denied.status_code == 403
    updated = client.patch(f"/api/feedback/{first['id']}", json={"status": "planned"})
    assert updated.status_code == 200, updated.text
    assert updated.json()["status"] == "planned"

    detail = alice.get(f"/api/feedback/{first['id']}").json()
    assert detail["post"]["reply_count"] == 1
    assert len(detail["replies"]) == 1
    assert detail["replies"][0]["author"]["display_name"] == "Bob"
    kinds = {(event["kind"], event.get("to_status")) for event in detail["events"]}
    assert ("created", None) in kinds
    assert ("status", "planned") in kinds

    edited = alice.patch(f"/api/feedback/{first['id']}", json={"body": "补充一下"})
    assert edited.status_code == 200
    assert edited.json()["edited_at"] is not None


def test_pinned_is_top_three_by_likes_and_leaves_the_list(app) -> None:
    client = admin_client(app)
    alice = member(app, "alice")
    bob = member(app, "bob")
    release = current_release(client)

    posts = [post(client, release["id"], f"留言 {index}") for index in range(1, 6)]
    # p2: 3 likes, p3: 1, p4: 1, p1/p5: none.
    for voter in (client, alice, bob):
        assert voter.post(f"/api/feedback/{posts[1]['id']}/vote").status_code == 200
    bob.post(f"/api/feedback/{posts[2]['id']}/vote")
    alice.post(f"/api/feedback/{posts[3]['id']}/vote")

    board = client.get(f"/api/releases/{release['id']}/feedback").json()
    assert [item["seq"] for item in board["pinned"]] == [2, 3, 4]
    assert [item["like_count"] for item in board["pinned"]] == [3, 1, 1]
    # Newest first, pinned items never repeat in the main list.
    assert [item["seq"] for item in board["items"]] == [5, 1]
    assert board["total"] == 2

    top = client.get(f"/api/releases/{release['id']}/feedback", params={"sort": "top"})
    assert top.json()["pinned"] == []
    # "Top" ties break newest-first, unlike the pinned block which breaks ties
    # oldest-first so the pinned order stays stable over time.
    assert [item["seq"] for item in top.json()["items"]] == [2, 4, 3, 5, 1]

    # A category filter hides the pinned block so it cannot contradict the filter.
    filtered = client.get(
        f"/api/releases/{release['id']}/feedback", params={"category": "bug"}
    ).json()
    assert filtered["pinned"] == []


def test_vote_is_idempotent_and_toggles(app) -> None:
    client = admin_client(app)
    alice = member(app, "alice")
    release = current_release(client)
    item = post(client, release["id"], "小需求")

    first = alice.post(f"/api/feedback/{item['id']}/vote")
    second = alice.post(f"/api/feedback/{item['id']}/vote")
    assert first.json()["like_count"] == 1
    assert second.json() == {"post_id": item["id"], "like_count": 1, "liked": True}

    assert alice.delete(f"/api/feedback/{item['id']}/vote").json()["like_count"] == 0
    assert alice.delete(f"/api/feedback/{item['id']}/vote").json()["like_count"] == 0


def test_unread_counts_other_posts_and_replies_to_me(app) -> None:
    client = admin_client(app)
    alice = member(app, "alice")
    bob = member(app, "bob")
    release = current_release(client)

    mine = post(alice, release["id"], "我的留言")
    theirs = post(bob, release["id"], "他的留言")
    bob.post(f"/api/feedback/{mine['id']}/replies", json={"body": "回复你"})
    # Alice voting on Bob's post must not create an unread entry for her.
    alice.post(f"/api/feedback/{theirs['id']}/vote")

    unread = alice.get("/api/feedback/unread").json()
    assert unread["total"] == 2  # Bob's post + Bob's reply to Alice
    assert unread["by_release"][release["id"]] == 2

    board = alice.get(f"/api/releases/{release['id']}/feedback").json()
    assert board["release"]["unread_count"] == 2

    assert (
        alice.post("/api/feedback/seen", json={"release_id": release["id"]}).status_code
        == 204
    )
    assert alice.get("/api/feedback/unread").json()["total"] == 0

    overview = alice.get("/api/workspace-overview").json()
    assert overview["feedback"]["current_release"]["version"] == APP_VERSION
    assert overview["feedback"]["unread"] == 0


def test_delete_permissions_and_soft_delete(app) -> None:
    client = admin_client(app)
    alice = member(app, "alice")
    bob = member(app, "bob")
    release = current_release(client)
    item = post(alice, release["id"], "待删除")

    assert bob.delete(f"/api/feedback/{item['id']}").status_code == 403
    assert client.delete(f"/api/feedback/{item['id']}").status_code == 204
    assert client.delete(f"/api/feedback/{item['id']}").status_code == 404

    board = client.get(f"/api/releases/{release['id']}/feedback").json()
    assert board["items"] == []
    assert board["release"]["post_count"] == 0
    assert client.get(f"/api/feedback/{item['id']}").status_code == 404


def test_filters_and_pagination(app) -> None:
    client = admin_client(app)
    release = current_release(client)
    for index in range(5):
        post(client, release["id"], f"需求 {index}", "feature")
    bug = post(client, release["id"], "问题一条", "bug")

    page1 = client.get(
        f"/api/releases/{release['id']}/feedback", params={"limit": 2, "offset": 0}
    ).json()
    page2 = client.get(
        f"/api/releases/{release['id']}/feedback", params={"limit": 2, "offset": 2}
    ).json()
    assert len(page1["items"]) == 2 and len(page2["items"]) == 2
    assert page1["total"] == 6
    assert {item["id"] for item in page1["items"]}.isdisjoint(
        {item["id"] for item in page2["items"]}
    )

    bugs = client.get(
        f"/api/releases/{release['id']}/feedback", params={"category": "bug"}
    ).json()
    assert bugs["total"] == 1 and bugs["items"][0]["id"] == bug["id"]

    assert (
        client.get(
            f"/api/releases/{release['id']}/feedback", params={"status": "done"}
        ).json()["total"]
        == 0
    )
    client.patch(f"/api/feedback/{bug['id']}", json={"status": "done"})
    assert (
        client.get(f"/api/releases/{release['id']}/feedback").json()["total"] == 5
    )
    closed = client.get(
        f"/api/releases/{release['id']}/feedback", params={"status": "closed"}
    ).json()
    assert closed["total"] == 1
    assert (
        client.get(
            f"/api/releases/{release['id']}/feedback", params={"status": "all"}
        ).json()["total"]
        == 6
    )

    counts = client.get(f"/api/releases/{release['id']}/feedback").json()["counts"]
    assert counts["category"]["bug"] == 1
    assert counts["status"]["done"] == 1


def test_rate_limit_and_validation(app, monkeypatch: pytest.MonkeyPatch) -> None:
    client = admin_client(app)
    release = current_release(client)
    monkeypatch.setenv("YOLO_FACTORY_FEEDBACK_RATE_LIMIT", "2")
    assert post(client, release["id"], "第一条")["seq"] == 1
    assert post(client, release["id"], "第二条")["seq"] == 2
    limited = client.post(
        f"/api/releases/{release['id']}/feedback",
        json={"category": "feedback", "body": "第三条"},
    )
    assert limited.status_code == 429

    monkeypatch.setenv("YOLO_FACTORY_FEEDBACK_RATE_LIMIT", "1000")
    invalid = client.post(
        f"/api/releases/{release['id']}/feedback",
        json={"category": "unknown", "body": "x"},
    )
    assert invalid.status_code == 422
    blank = client.post(
        f"/api/releases/{release['id']}/feedback",
        json={"category": "bug", "body": "   "},
    )
    assert blank.status_code == 422


def test_missing_release_and_post_are_404(app) -> None:
    client = admin_client(app)
    assert client.get("/api/releases/missing/feedback").status_code == 404
    assert client.get("/api/feedback/missing").status_code == 404
    assert client.post("/api/feedback/missing/vote").status_code == 404


# ------------------------------------------------------------------ visibility


def test_members_only_see_the_current_version_board(app) -> None:
    admin = admin_client(app)
    current = current_release(admin)
    old = admin.post(
        "/api/releases", json={"version": "9.8.7", "notes": "旧版本说明"}
    ).json()
    alice = member(app, "alice")

    versions = [item["version"] for item in alice.get("/api/releases").json()]
    assert versions == [current["version"]]

    assert alice.get(f"/api/releases/{current['id']}/feedback").status_code == 200
    assert alice.get(f"/api/releases/{old['id']}/feedback").status_code == 403
    assert (
        alice.post(
            f"/api/releases/{old['id']}/feedback",
            json={"category": "feedback", "body": "旧版本留言"},
        ).status_code
        == 403
    )
    assert (
        alice.post("/api/feedback/seen", json={"release_id": old["id"]}).status_code
        == 403
    )

    # The admin still sees every board.
    assert {
        item["version"] for item in admin.get("/api/releases").json()
    } == {current["version"], "9.8.7"}


def test_members_cannot_reach_posts_on_other_versions(app) -> None:
    admin = admin_client(app)
    old = admin.post("/api/releases", json={"version": "9.8.6"}).json()
    hidden = post(admin, old["id"], "只在旧版本可见")
    alice = member(app, "alice")

    assert alice.get(f"/api/feedback/{hidden['id']}").status_code == 404
    assert alice.post(f"/api/feedback/{hidden['id']}/vote").status_code == 404
    assert (
        alice.post(f"/api/feedback/{hidden['id']}/replies", json={"body": "回复"})
        .status_code
        == 404
    )
    assert alice.delete(f"/api/feedback/{hidden['id']}").status_code == 404

    # An admin-authored reply on the old version stays invisible too.
    reply = admin.post(
        f"/api/feedback/{hidden['id']}/replies", json={"body": "管理员回复"}
    ).json()
    assert alice.delete(f"/api/feedback/replies/{reply['id']}").status_code == 404

    # Unread totals only count the current version for members.
    unread = alice.get("/api/feedback/unread").json()
    assert old["id"] not in unread["by_release"]
