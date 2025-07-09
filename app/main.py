import base64
from starlette.responses import JSONResponse
import uvicorn
import logging
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from contextlib import asynccontextmanager
from sqlalchemy import select
from app.config import settings
from app.api.routes import router
from app.database.connection import AsyncSessionLocal, init_db
from app.database.models import Tenant
from app.services.face_service import FaceService

# Set up logging
logging.basicConfig(
    level=getattr(logging, settings.log_level.upper()),
    format=settings.log_format,
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(settings.log_file)
        if settings.log_file
        else logging.NullHandler(),
    ],
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    logger.info("Starting hirevo-frs...")
    await init_db()
    # Initialize face service to download models
    face_service = FaceService()
    await face_service.initialize()
    logger.info("hirevo-frs started successfully")
    yield
    # Shutdown
    logger.info("Shutting down hirevo-frs...")


app = FastAPI(
    title=settings.app_name,
    description=settings.app_description,
    version=settings.app_version,
    docs_url="/docs" if settings.show_docs else None,
    redoc_url="/redoc" if settings.show_redoc else None,
    lifespan=lifespan,
)


@app.middleware("http")
async def auth_middleware(request: Request, call_next):
    if request.url.path in [
        "/",
        "/openapi.json",
        "/docs",
        "/redoc",
        "/health",
    ] or request.url.path.startswith("/static"):
        return await call_next(request)

    auth_header = request.headers.get("Authorization")

    if not auth_header or not auth_header.startswith("Basic "):
        return JSONResponse(
            status_code=401,
            content={"detail": "Missing or invalid Authorization header"},
        )

    token = auth_header.split(" ")[1]

    # decode base64
    decoded_token = base64.b64decode(token).decode("utf-8")

    # split by |
    id, tenant_name, tenant_code = decoded_token.split("|")

    # check if tenant exists
    db = AsyncSessionLocal()
    tenant = await db.execute(
        select(Tenant).where(
            (Tenant.id == id)
            & (Tenant.name == tenant_name)
            & (Tenant.code == tenant_code)
        )
    )
    tenant = tenant.scalar_one_or_none()

    if not tenant:
        return JSONResponse(
            status_code=401,
            content={"detail": "Invalid credentials"},
        )

    response = await call_next(request)
    return response


# Add CORS middleware
if settings.cors_enabled:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list,
        allow_credentials=True,
        allow_methods=settings.cors_methods_list,
        allow_headers=settings.cors_headers_list,
    )

# Include routes
app.include_router(router, prefix="/api/v1")


@app.get("/")
async def root():
    return {
        "message": settings.app_name,
        "version": settings.app_version,
        "status": "running",
        "environment": "development" if settings.dev_mode else "production",
    }


@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "service": "deepface-api",
        "version": settings.app_version,
        "environment": "development" if settings.dev_mode else "production",
    }


app.mount("/static", StaticFiles(directory="data"), name="static")

if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.auto_reload and settings.dev_mode,
        workers=settings.workers if not settings.dev_mode else 1,
        log_level=settings.log_level.lower(),
    )
