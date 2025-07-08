import os
from typing import List, Optional, Dict, Any
from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    # Application Settings
    app_name: str = Field(default="DeepFace Recognition API", env="APP_NAME")
    app_version: str = Field(default="1.0.0", env="APP_VERSION")
    app_description: str = Field(
        default="A simple face recognition service using DeepFace on CPU",
        env="APP_DESCRIPTION",
    )
    debug: bool = Field(default=False, env="DEBUG")

    # Server Configuration
    base_url: str = Field(default="http://localhost:8000", env="BASE_URL")
    host: str = Field(default="0.0.0.0", env="HOST")
    port: int = Field(default=8000, env="PORT")
    reload: bool = Field(default=False, env="RELOAD")
    workers: int = Field(default=1, env="WORKERS")

    # Development Settings
    dev_mode: bool = Field(default=True, env="DEV_MODE")
    auto_reload: bool = Field(default=True, env="AUTO_RELOAD")
    show_docs: bool = Field(default=True, env="SHOW_DOCS")
    show_redoc: bool = Field(default=True, env="SHOW_REDOC")

    # MariaDB/MySQL Configuration
    db_engine: str = Field(default="mariadb", env="DB_ENGINE")
    db_host: str = Field(default="localhost", env="DB_HOST")
    db_port: int = Field(default=3306, env="DB_PORT")
    db_user: str = Field(default="facedb_user", env="DB_USER")
    db_password: str = Field(default="facedb_password", env="DB_PASSWORD")
    db_name: str = Field(default="face_recognition", env="DB_NAME")
    db_echo: bool = Field(default=False, env="DB_ECHO")

    # Connection Pool Settings
    db_pool_size: int = Field(default=10, env="DB_POOL_SIZE")
    db_max_overflow: int = Field(default=20, env="DB_MAX_OVERFLOW")
    db_pool_recycle: int = Field(default=3600, env="DB_POOL_RECYCLE")

    # CPU Optimization Settings
    cuda_visible_devices: str = Field(default="-1", env="CUDA_VISIBLE_DEVICES")
    tf_cpp_min_log_level: str = Field(default="2", env="TF_CPP_MIN_LOG_LEVEL")
    tf_enable_onednn_opts: str = Field(default="0", env="TF_ENABLE_ONEDNN_OPTS")

    # DeepFace Model Configuration
    deepface_model: str = Field(default="VGG-Face", env="DEEPFACE_MODEL")
    deepface_detector: str = Field(default="opencv", env="DEEPFACE_DETECTOR")
    deepface_distance_metric: str = Field(
        default="cosine", env="DEEPFACE_DISTANCE_METRIC"
    )
    deepface_enforce_detection: bool = Field(
        default=True, env="DEEPFACE_ENFORCE_DETECTION"
    )

    # Face Recognition Settings
    default_threshold: float = Field(default=0.6, env="DEFAULT_THRESHOLD")
    max_image_size: int = Field(default=800, env="MAX_IMAGE_SIZE")

    # API Rate Limiting
    rate_limit_enabled: bool = Field(default=False, env="RATE_LIMIT_ENABLED")
    rate_limit_requests: int = Field(default=100, env="RATE_LIMIT_REQUESTS")
    rate_limit_window: int = Field(default=60, env="RATE_LIMIT_WINDOW")

    # Security Settings
    cors_enabled: bool = Field(default=True, env="CORS_ENABLED")
    cors_origins: str = Field(default="*", env="CORS_ORIGINS")
    cors_methods: str = Field(default="GET,POST,PUT,DELETE", env="CORS_METHODS")
    cors_headers: str = Field(default="*", env="CORS_HEADERS")

    # Logging Configuration
    log_level: str = Field(default="INFO", env="LOG_LEVEL")
    log_format: str = Field(
        default="%(asctime)s - %(name)s - %(levelname)s - %(message)s", env="LOG_FORMAT"
    )
    log_file: Optional[str] = Field(default="logs/app.log", env="LOG_FILE")
    log_max_size: int = Field(default=10485760, env="LOG_MAX_SIZE")  # 10MB
    log_backup_count: int = Field(default=5, env="LOG_BACKUP_COUNT")

    # Performance Settings
    max_workers: int = Field(default=4, env="MAX_WORKERS")
    worker_timeout: int = Field(default=30, env="WORKER_TIMEOUT")
    keepalive_timeout: int = Field(default=2, env="KEEPALIVE_TIMEOUT")

    # Image Processing Settings
    supported_image_formats: str = Field(
        default="jpg,jpeg,png,bmp,gif", env="SUPPORTED_IMAGE_FORMATS"
    )
    max_image_width: int = Field(default=1920, env="MAX_IMAGE_WIDTH")
    max_image_height: int = Field(default=1080, env="MAX_IMAGE_HEIGHT")
    image_quality: int = Field(default=85, env="IMAGE_QUALITY")

    # Cache Settings
    cache_enabled: bool = Field(default=False, env="CACHE_ENABLED")
    cache_ttl: int = Field(default=3600, env="CACHE_TTL")
    cache_max_size: int = Field(default=1000, env="CACHE_MAX_SIZE")

    # Monitoring and Health Check
    health_check_enabled: bool = Field(default=True, env="HEALTH_CHECK_ENABLED")
    health_check_interval: int = Field(default=30, env="HEALTH_CHECK_INTERVAL")
    metrics_enabled: bool = Field(default=False, env="METRICS_ENABLED")

    # Testing Configuration
    test_mode: bool = Field(default=False, env="TEST_MODE")
    test_database_url: str = Field(
        default="sqlite+aiosqlite:///./test_face_recognition.db",
        env="TEST_DATABASE_URL",
    )
    test_image_dir: str = Field(default="test_images", env="TEST_IMAGE_DIR")
    test_person_id_prefix: str = Field(default="test_", env="TEST_PERSON_ID_PREFIX")

    # File Storage
    data_dir: str = Field(default="./data", env="DATA_DIR")
    logs_dir: str = Field(default="./logs", env="LOGS_DIR")
    temp_dir: str = Field(default="./temp", env="TEMP_DIR")
    models_dir: str = Field(default="./.deepface", env="MODELS_DIR")

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False

    @property
    def database_config(self) -> Dict[str, Any]:
        """Get database configuration"""
        return {
            "engine": self.db_engine,
            "host": self.db_host,
            "port": self.db_port,
            "user": self.db_user,
            "password": self.db_password,
            "database": self.db_name,
            "pool_size": self.db_pool_size,
            "max_overflow": self.db_max_overflow,
            "pool_recycle": self.db_pool_recycle,
        }

    @property
    def cors_origins_list(self) -> List[str]:
        """Convert CORS origins string to list"""
        if self.cors_origins == "*":
            return ["*"]
        return [origin.strip() for origin in self.cors_origins.split(",")]

    @property
    def cors_methods_list(self) -> List[str]:
        """Convert CORS methods string to list"""
        return [method.strip() for method in self.cors_methods.split(",")]

    @property
    def cors_headers_list(self) -> List[str]:
        """Convert CORS headers string to list"""
        if self.cors_headers == "*":
            return ["*"]
        return [header.strip() for header in self.cors_headers.split(",")]

    @property
    def supported_formats_list(self) -> List[str]:
        """Convert supported image formats string to list"""
        return [fmt.strip() for fmt in self.supported_image_formats.split(",")]

    def setup_environment(self):
        """Set up environment variables for TensorFlow and CUDA"""
        os.environ["CUDA_VISIBLE_DEVICES"] = self.cuda_visible_devices
        os.environ["TF_CPP_MIN_LOG_LEVEL"] = self.tf_cpp_min_log_level
        os.environ["TF_ENABLE_ONEDNN_OPTS"] = self.tf_enable_onednn_opts

    def create_directories(self):
        """Create necessary directories if they don't exist"""
        directories = [self.data_dir, self.logs_dir, self.temp_dir, self.models_dir]

        for directory in directories:
            os.makedirs(directory, exist_ok=True)


# Create global settings instance
settings = Settings()

# Set up environment variables
settings.setup_environment()

# Create necessary directories
settings.create_directories()
