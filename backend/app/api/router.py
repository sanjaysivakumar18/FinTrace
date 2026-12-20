"""Central API router aggregator."""

from fastapi import APIRouter

from app.api.routes import (
    assistant,
    auth,
    cases,
    dashboard,
    datasets,
    graph,
    health,
    investigations,
    jobs,
    predictions,
)

api_router = APIRouter()
api_router.include_router(health.router, tags=["health"])
api_router.include_router(auth.router, tags=["auth"])
api_router.include_router(datasets.router, tags=["datasets"])
api_router.include_router(jobs.router, tags=["jobs"])
api_router.include_router(predictions.router, tags=["predictions"])
api_router.include_router(graph.router, tags=["graph"])
api_router.include_router(investigations.router, tags=["investigations"])
api_router.include_router(dashboard.router, tags=["dashboard"])
api_router.include_router(cases.router, tags=["cases"])
api_router.include_router(assistant.router, tags=["assistant"])
