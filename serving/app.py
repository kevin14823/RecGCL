"""HTTP interface to the RecGCL snapshot selected at startup."""

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query, Request
from pydantic import BaseModel

from .retrieval import Retrieval


class Recommendation(BaseModel):
    item_id: str
    score: float


class RecommendationList(BaseModel):
    user_id: str
    recommendations: list[Recommendation]


@asynccontextmanager
async def lifespan(app: FastAPI):
    snapshot = os.environ.get("RECGCL_SNAPSHOT", "artifacts/ml-1m-v1")
    method = os.environ.get("RECGCL_METHOD", "flat")
    retrieval = Retrieval(snapshot, method)
    retrieval.load()
    app.state.retrieval = retrieval
    try:
        yield
    finally:
        del app.state.retrieval


app = FastAPI(title="RecGCL Recommendation API", lifespan=lifespan)


@app.get("/recommend", response_model=RecommendationList)
def recommend(request: Request, user_id: str = Query(min_length=1),
              k: int = Query(default=10, ge=1, le=100)):
    """Rank up to k unseen items for an original dataset user ID."""
    retrieval = request.app.state.retrieval
    if user_id not in retrieval.rows:
        raise HTTPException(status_code=404, detail="Unknown user ID")
    return RecommendationList(
        user_id=user_id,
        recommendations=[
            Recommendation(item_id=item_id, score=score)
            for item_id, score in retrieval.search(user_id, k)
        ],
    )
