from fastapi import FastAPI

from src.config import settings
from src.services.orchestrator import Orchestrator


def create_app() -> FastAPI:
    app = FastAPI(title=settings.app_name)
    app.state.orchestrator = Orchestrator()

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    return app


app = create_app()
