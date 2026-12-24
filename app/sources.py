"""Fetch a profile's recent public posts from Bluesky or X."""

import os
import re
from dataclasses import dataclass
from enum import StrEnum

import httpx

BLUESKY_API = "https://public.api.bsky.app/xrpc"
X_API = "https://api.x.com/2"

client = httpx.Client(timeout=10)


class Source(StrEnum):
    bluesky = "bluesky"
    x = "x"


class SourceError(Exception):
    """A failure the caller should see, with the HTTP status to return."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


@dataclass
class Post:
    text: str
    url: str
    created_at: str


def fetch_posts(source: Source, handle: str, limit: int) -> tuple[str, list[Post]]:
    """Return the profile's handle and up to `limit` of its latest posts, newest first."""
    handle = handle.strip().removeprefix("@")
    return (_bluesky if source is Source.bluesky else _x)(handle, limit)


def _get(url: str, **kwargs) -> httpx.Response:
    try:
        response = client.get(url, **kwargs)
    except httpx.HTTPError as error:
        raise SourceError(502, "Could not reach the social network. Try again shortly.") from error
    if response.status_code == 429:
        raise SourceError(503, "The social network is rate limiting this server. Try again later.")
    return response


def _bluesky(handle: str, limit: int) -> tuple[str, list[Post]]:
    if "." not in handle:
        handle += ".bsky.social"
    if not re.fullmatch(r"[A-Za-z0-9.-]{3,253}", handle):
        raise SourceError(422, "That is not a valid Bluesky handle.")

    # shortcut: reads one page of 100, so frequent reposters can yield fewer than `limit` posts.
    # Follow the `cursor` field if that matters.
    params = {"actor": handle, "limit": 100, "filter": "posts_with_replies"}
    response = _get(f"{BLUESKY_API}/app.bsky.feed.getAuthorFeed", params=params)
    if response.status_code == 400:
        raise SourceError(404, "Bluesky profile not found or no longer active.")
    if response.is_error:
        raise SourceError(502, f"Bluesky returned an error ({response.status_code}).")

    own = [item["post"] for item in response.json()["feed"] if "reason" not in item]
    labels = {label["val"] for post in own for label in post["author"].get("labels", [])}
    if "!no-unauthenticated" in labels:
        raise SourceError(403, "This profile has asked not to be shown to logged-out visitors.")

    posts = [
        Post(
            text=post["record"]["text"],
            url=f"https://bsky.app/profile/{handle}/post/{post['uri'].rsplit('/', 1)[-1]}",
            created_at=post["record"]["createdAt"],
        )
        for post in own
        if post["record"].get("text", "").strip()
    ]
    return handle, posts[:limit]


def _x(handle: str, limit: int) -> tuple[str, list[Post]]:
    token = os.environ.get("X_BEARER_TOKEN")
    if not token:
        raise SourceError(503, "X is not set up on this server. It needs an X_BEARER_TOKEN.")
    if not re.fullmatch(r"\w{1,15}", handle, re.ASCII):
        raise SourceError(422, "That is not a valid X username.")

    def get(path: str, **params) -> dict:
        headers = {"Authorization": f"Bearer {token}"}
        response = _get(f"{X_API}{path}", params=params, headers=headers)
        if response.is_error:
            raise SourceError(502, f"X returned an error ({response.status_code}).")
        return response.json()

    user = get(f"/users/by/username/{handle}").get("data")
    if not user:
        raise SourceError(404, "X profile not found.")
    # X bills per post returned and accepts no fewer than 5.
    timeline = get(
        f"/users/{user['id']}/tweets",
        max_results=max(limit, 5),
        exclude="retweets",
        **{"tweet.fields": "created_at"},
    )
    if "data" not in timeline and timeline.get("errors"):
        raise SourceError(403, "This X profile's posts are not public.")
    posts = [
        Post(
            text=post["text"],
            url=f"https://x.com/{handle}/status/{post['id']}",
            created_at=post["created_at"],
        )
        for post in timeline.get("data", [])
    ]
    return handle, posts[:limit]
