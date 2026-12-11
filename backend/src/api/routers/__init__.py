"""FastAPI v1 endpoint routers package."""

from api.routers import (
    alerts,
    analyze,
    datasets,
    evaluation,
    graph,
    health,
    investigations,
    models,
    reports,
)

__all__ = [
    "alerts",
    "analyze",
    "datasets",
    "evaluation",
    "graph",
    "health",
    "investigations",
    "models",
    "reports",
]
