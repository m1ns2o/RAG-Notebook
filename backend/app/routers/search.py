from __future__ import annotations

from fastapi import APIRouter

from ..models import SearchRequest, SearchResponse
from ..services.retrieval.hybrid import get_retriever

router = APIRouter(prefix="/api/v1/search", tags=["search"])


@router.post("", response_model=SearchResponse)
def hybrid_search(req: SearchRequest) -> SearchResponse:
    retriever = get_retriever()
    return retriever.search(req)
