"""FastAPI application entry point."""

from contextlib import asynccontextmanager

from fastapi import FastAPI

from src.api.routes import initialise, router, shutdown


@asynccontextmanager
async def lifespan(_: FastAPI):
    initialise()
    yield
    shutdown()


def create_app() -> FastAPI:
    """Build the FastAPI application."""
    app = FastAPI(
        title="Vehicle Understanding API",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.include_router(router)
    return app


app = create_app()
