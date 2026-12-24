"""HTTP API and web page."""

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app import model, sources

Label = Literal["negative", "neutral", "positive"]


class ScoredPost(BaseModel):
    text: str
    url: str
    created_at: str
    label: Label
    probabilities: dict[Label, float]


class Report(BaseModel):
    source: sources.Source
    handle: str
    analyzed: int
    counts: dict[Label, int]
    score: float | None
    """Mean of P(positive) - P(negative), from -1 to 1. Null when there were no posts."""
    posts: list[ScoredPost]


class ErrorMessage(BaseModel):
    detail: str


@asynccontextmanager
async def lifespan(_: FastAPI):
    model.load()  # Fail at startup, not on the first request, if the model is unavailable.
    yield


app = FastAPI(
    title="Social Media Sentiment API",
    version="2.0.0",
    description="Scores the sentiment of a public Bluesky or X profile from its recent posts.",
    lifespan=lifespan,
)


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(Path(__file__).parent / "index.html")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get(
    "/api/v2/profiles/{source}/{handle}/sentiment",
    responses={
        403: {"model": ErrorMessage, "description": "Posts are not public"},
        404: {"model": ErrorMessage, "description": "Profile not found"},
        502: {"model": ErrorMessage, "description": "The social network failed"},
        503: {"model": ErrorMessage, "description": "Rate limited, or source not set up"},
    },
)
def profile_sentiment(
    source: sources.Source,
    handle: str,
    limit: Annotated[int, Query(ge=1, le=50, description="Most recent posts to score")] = 20,
) -> Report:
    try:
        handle, posts = sources.fetch_posts(source, handle, limit)
    except sources.SourceError as error:
        raise HTTPException(error.status, str(error)) from error

    scored = [
        ScoredPost(
            text=post.text,
            url=post.url,
            created_at=post.created_at,
            label=max(probabilities, key=probabilities.get),
            probabilities={label: round(p, 3) for label, p in probabilities.items()},
        )
        for post, probabilities in zip(posts, model.classify([p.text for p in posts]), strict=True)
    ]
    margins = [p.probabilities["positive"] - p.probabilities["negative"] for p in scored]
    return Report(
        source=source,
        handle=handle,
        analyzed=len(scored),
        counts={label: sum(p.label == label for p in scored) for label in model.LABELS},
        score=round(sum(margins) / len(margins), 3) if margins else None,
        posts=scored,
    )
