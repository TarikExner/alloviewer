"""Create the FastAPI application and attach middleware and routers."""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .api.router import api_router
from .core.settings import settings
from .thumbnails import router as thumbnails_router


def create_app() -> FastAPI:
    """Create the FastAPI app with CORS middleware and API routers.

    Returns
    -------
    FastAPI
        The FastAPI app with CORS middleware and API routers.
    """
    app = FastAPI(title="Plate Server", version="0.1.0")

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(thumbnails_router)
    app.include_router(api_router)
    return app

app = create_app()

