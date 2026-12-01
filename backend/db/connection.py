"""
PostgreSQL Connection Manager
Adaptive Pricing System
"""

import os
import logging
from contextlib import contextmanager
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker, Session
from sqlalchemy.pool import QueuePool
from backend.db.models import Base

logger = logging.getLogger(__name__)

# ── Connection config ──────────────────────────────────────────────────────────
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = os.getenv("DB_PORT", "5432")
DB_NAME = os.getenv("DB_NAME", "adaptive_pricing")
DB_USER = os.getenv("DB_USER", "pricing_user")
DB_PASS = os.getenv("DB_PASSWORD", "pricing_pass")

DATABASE_URL = (
    f"postgresql://{DB_USER}:{DB_PASS}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
)


def get_engine(echo: bool = False):
    """Create SQLAlchemy engine with connection pooling."""
    return create_engine(
        DATABASE_URL,
        poolclass=QueuePool,
        pool_size=10,
        max_overflow=20,
        pool_pre_ping=True,       # reconnect on stale connections
        pool_recycle=3600,        # recycle connections every hour
        echo=echo,
    )


engine = get_engine()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def init_db():
    """Create all tables if they don't exist."""
    try:
        Base.metadata.create_all(bind=engine)
        logger.info("✅ Database tables initialized successfully")
    except Exception as e:
        logger.error(f"❌ Database initialization failed: {e}")
        raise


def check_connection() -> bool:
    """Health-check: verify DB connectivity."""
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception as e:
        logger.error(f"DB health check failed: {e}")
        return False


@contextmanager
def get_db():
    """Context manager for DB sessions — always closes on exit."""
    db: Session = SessionLocal()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def get_db_session():
    """FastAPI dependency injection style session getter."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
