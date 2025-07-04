import uvicorn

from app.config import settings

if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.auto_reload,
        reload_dirs=["app"],
        reload_excludes=["*.pyc", "__pycache__"],
        workers=settings.workers,
        log_level=settings.log_level.lower(),
    )
