"""HTTP interface to the RecGCL snapshot selected at startup."""

import os
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, Query, Request
from pydantic import BaseModel

from .cold_start import popular_items
from .reranking import mmr
from .retrieval import Retrieval


class Recommendation(BaseModel):
    item_id: str
    score: float


class RecommendationList(BaseModel):
    user_id: str
    strategy: Literal["recgcl", "recgcl_mmr", "popularity"]
    recommendations: list[Recommendation]


@asynccontextmanager
async def lifespan(app: FastAPI):
    snapshot = os.environ.get("RECGCL_SNAPSHOT", "artifacts/ml-1m-v1")
    method = os.environ.get("RECGCL_METHOD", "flat")
    retrieval = Retrieval(snapshot, method)
    retrieval.load()
    app.state.popular = popular_items(retrieval.history, retrieval.item_ids)
    app.state.item_rows = {token: row for row, token in enumerate(retrieval.item_ids) if row}
    app.state.retrieval = retrieval
    try:
        yield
    finally:
        del app.state.retrieval
        del app.state.item_rows
        del app.state.popular


app = FastAPI(title="RecGCL Recommendation API", lifespan=lifespan)


@app.get("/recommend", response_model=RecommendationList)
def recommend(request: Request, user_id: str = Query(min_length=1, pattern=r"\S"),
              k: int = Query(default=10, ge=1, le=100),
              mmr_lambda: float | None = Query(default=None, ge=0, le=1)):
    """Return personalized items or training-set popularity for a new user."""
    retrieval = request.app.state.retrieval
    row = retrieval.rows.get(user_id)
    if row is None or not retrieval.history[row]:
        strategy = "popularity"
        hits = request.app.state.popular[:k]
    elif mmr_lambda is not None and mmr_lambda < 1:
        strategy = "recgcl_mmr"
        candidates = retrieval.search(user_id, max(50, k))
        rows = [request.app.state.item_rows[item] for item, _ in candidates]
        hits = mmr(candidates, retrieval.items[rows], k, mmr_lambda)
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
