from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession, async_sessionmaker
from sqlalchemy.pool import QueuePool
from app.database.models import Base
from app.config import settings
import logging

logger = logging.getLogger(__name__)


def get_database_url():
    """Get database URL based on configuration"""
    db_config = settings.database_config

    if db_config["engine"] == "mariadb":
        # MariaDB/MySQL connection string
        user = db_config["user"]
        password = db_config["password"]
        host = db_config["host"]
        port = db_config["port"]
        database = db_config["database"]

        # Use asyncmy driver for async MySQL/MariaDB
        return f"mysql+asyncmy://{user}:{password}@{host}:{port}/{database}"
    else:
        # Fallback to SQLite for development
        return settings.database_url


# Get the appropriate database URL
DATABASE_URL = get_database_url()

# Create async engine with appropriate settings
if "mysql" in DATABASE_URL:
    # MariaDB/MySQL specific settings
    engine = create_async_engine(
        DATABASE_URL,
        poolclass=QueuePool,
        pool_size=10,
        max_overflow=20,
        pool_pre_ping=True,
        pool_recycle=3600,
        echo=settings.db_echo,
        connect_args={
            "charset": "utf8mb4",
            "autocommit": False,
        },
    )
else:
    # SQLite settings
    from sqlalchemy.pool import StaticPool

    engine = create_async_engine(
        DATABASE_URL,
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
        echo=settings.database_echo,
    )

# Create session factory
AsyncSessionLocal = async_sessionmaker(
    engine, class_=AsyncSession, expire_on_commit=False
)


async def init_db():
    """Initialize database tables"""
    try:
        logger.info(f"Initializing database with URL: {DATABASE_URL.split('@')[0]}@***")

        async with engine.begin() as conn:
            # Create tables
            await conn.run_sync(Base.metadata.create_all)

        logger.info("Database tables created successfully")

        # Test connection
        async with AsyncSessionLocal() as session:
            result = await session.execute(text("SELECT 1"))
            result.scalar()
            logger.info("Database connection test successful")

    except Exception as e:
        logger.error(f"Database initialization failed: {e}")
        raise


async def get_db():
    """Dependency to get database session"""
    async with AsyncSessionLocal() as session:
        try:
            yield session
        except Exception as e:
            await session.rollback()
            logger.error(f"Database session error: {e}")
            raise
        finally:
            await session.close()


async def check_db_health():
    """Check database health"""
    try:
        async with AsyncSessionLocal() as session:
            result = await session.execute(text("SELECT 1"))
            result.scalar()
            return True
    except Exception as e:
        logger.error(f"Database health check failed: {e}")
        return False
