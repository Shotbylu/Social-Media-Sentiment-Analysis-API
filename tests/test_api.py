import httpx
import pytest
from fastapi.testclient import TestClient

from app import model, sources
from app.main import app

api = TestClient(app)  # Not used as a context manager, so the real model is never loaded.
AUTHOR = {"handle": "ada.example.com", "labels": []}


def bluesky_item(text, author=AUTHOR, **extra):
    record = {"text": text, "createdAt": "2026-12-24T08:00:00Z"}
    return {
        "post": {"uri": "at://did/app.bsky.feed.post/abc", "author": author, "record": record}
    } | extra


@pytest.fixture(autouse=True)
def fake_model(monkeypatch):
    def classify(texts):
        good = {"negative": 0.1, "neutral": 0.1, "positive": 0.8}
        bad = {"negative": 0.6, "neutral": 0.3, "positive": 0.1}
        return [good if "good" in text else bad for text in texts]

    monkeypatch.setattr(model, "classify", classify)


@pytest.fixture
def network(monkeypatch):
    """Answer outgoing requests with `reply(request)` and record them."""

    def install(reply):
        seen = []

        def handler(request):
            seen.append(request)
            return reply(request)

        fake = httpx.Client(transport=httpx.MockTransport(handler))
        monkeypatch.setattr(sources, "client", fake)
        return seen

    return install


def get(source, handle, **params):
    return api.get(f"/api/v2/profiles/{source}/{handle}/sentiment", params=params)


def test_bluesky_report(network):
    feed = [
        bluesky_item("good one"),
        bluesky_item("good, but a repost", reason={"$type": "repost"}),
        bluesky_item("  "),
        bluesky_item("awful"),
        bluesky_item("good but past the limit"),
    ]
    network(lambda _: httpx.Response(200, json={"feed": feed}))
    response = get("bluesky", "@ada.example.com", limit=2)
    assert response.status_code == 200
    report = response.json()
    assert [p["text"] for p in report["posts"]] == ["good one", "awful"]
    assert report["counts"] == {"negative": 1, "neutral": 0, "positive": 1}
    assert report["score"] == 0.1  # mean of +0.7 and -0.5
    assert report["posts"][0]["url"] == "https://bsky.app/profile/ada.example.com/post/abc"


def test_bare_bluesky_handle_gets_default_domain(network):
    seen = network(lambda _: httpx.Response(200, json={"feed": []}))
    report = get("bluesky", "ada").json()
    assert seen[0].url.params["actor"] == "ada.bsky.social"
    assert report["analyzed"] == 0 and report["score"] is None


def test_bluesky_logged_out_opt_out_is_respected(network):
    author = AUTHOR | {"labels": [{"val": "!no-unauthenticated"}]}
    network(lambda _: httpx.Response(200, json={"feed": [bluesky_item("good", author)]}))
    assert get("bluesky", "ada.example.com").status_code == 403


@pytest.mark.parametrize(("upstream", "ours"), [(400, 404), (429, 503), (500, 502)])
def test_upstream_errors_are_reported(network, upstream, ours):
    network(lambda _: httpx.Response(upstream, json={}))
    response = get("bluesky", "ada.example.com")
    assert response.status_code == ours
    assert response.json()["detail"]


def test_network_failure_is_reported(network):
    def fail(request):
        raise httpx.ConnectError("down", request=request)

    network(fail)
    assert get("bluesky", "ada.example.com").status_code == 502


def test_x_needs_a_token(monkeypatch):
    monkeypatch.delenv("X_BEARER_TOKEN", raising=False)
    assert get("x", "ada").status_code == 503


def test_x_report(network, monkeypatch):
    monkeypatch.setenv("X_BEARER_TOKEN", "test")

    def reply(request):
        if request.url.path == "/2/users/by/username/ada":
            return httpx.Response(200, json={"data": {"id": "7"}})
        assert request.url.path == "/2/users/7/tweets"
        post = {"id": "9", "text": "good", "created_at": "2026-12-24T08:00:00Z"}
        return httpx.Response(200, json={"data": [post] * 5})

    seen = network(reply)
    report = get("x", "ada", limit=1).json()
    assert report["analyzed"] == 1
    assert report["posts"][0]["url"] == "https://x.com/ada/status/9"
    assert seen[1].url.params["max_results"] == "5"
    assert seen[0].headers["authorization"] == "Bearer test"


def test_x_unknown_and_protected_profiles(network, monkeypatch):
    monkeypatch.setenv("X_BEARER_TOKEN", "test")
    network(lambda _: httpx.Response(200, json={"errors": [{}]}))
    assert get("x", "nobody").status_code == 404
    network(
        lambda r: httpx.Response(
            200, json={"data": {"id": "7"}} if "username" in r.url.path else {"errors": [{}]}
        )
    )
    assert get("x", "private").status_code == 403


@pytest.mark.parametrize(
    "call",
    [
        ("bluesky", "bad handle!", {}),
        ("x", "a.b", {}),
        ("bluesky", "a.b", {"limit": 51}),
        ("myspace", "tom", {}),
    ],
)
def test_bad_input_is_rejected(network, monkeypatch, call):
    monkeypatch.setenv("X_BEARER_TOKEN", "test")
    seen = network(lambda _: httpx.Response(500))
    source, handle, params = call
    assert get(source, handle, **params).status_code == 422
    assert not seen
