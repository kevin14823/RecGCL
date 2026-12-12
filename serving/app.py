"""HTTP interface to the RecGCL snapshot selected at startup."""

import os
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, Query, Request
from pydantic import BaseModel

from .cold_start import popular_items
from .retrieval import Retrieval


class Recommendation(BaseModel):
    item_id: str
    score: float


class RecommendationList(BaseModel):
    user_id: str
    strategy: Literal["recgcl", "popularity"]
    recommendations: list[Recommendation]


@asynccontextmanager
async def lifespan(app: FastAPI):
    snapshot = os.environ.get("RECGCL_SNAPSHOT", "artifacts/ml-1m-v1")
    method = os.environ.get("RECGCL_METHOD", "flat")
    retrieval = Retrieval(snapshot, method)
    retrieval.load()
    app.state.popular = popular_items(retrieval.history, retrieval.item_ids)
    app.state.retrieval = retrieval
    try:
        yield
    finally:
        del app.state.retrieval
        del app.state.popular


app = FastAPI(title="RecGCL Recommendation API", lifespan=lifespan)


@app.get("/recommend", response_model=RecommendationList)
def recommend(request: Request, user_id: str = Query(min_length=1, pattern=r"\S"),
              k: int = Query(default=10, ge=1, le=100)):
    """Return personalized items or training-set popularity for a new user."""
    retrieval = request.app.state.retrieval
    row = retrieval.rows.get(user_id)
    if row is None or not retrieval.history[row]:
        strategy = "popularity"
        hits = request.app.state.popular[:k]
    else:
        strategy = "recgcl"
        hits = retrieval.search(user_id, k)
    return RecommendationList(
        user_id=user_id,
        strategy=strategy,
        recommendations=[
            Recommendation(item_id=item_id, score=score)
            for item_id, score in hits
        ],
    )
