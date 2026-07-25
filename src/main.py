from fastapi import FastAPI

from src.api.chat import router as chat_router
from src.config import settings
from src.services.orchestrator import Orchestrator


def create_app() -> FastAPI:
    app = FastAPI(title=settings.app_name)
    app.state.orchestrator = Orchestrator()
    app.include_router(chat_router)

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    return app


app = create_app()
