import os
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker, declarative_base

# =============================================================================
# MYSQL DATABASE CONFIGURATION
# Provide your MySQL credentials below or via environment variables:
# e.g., set MYSQL_HOST=your-host, set MYSQL_PASSWORD=your-pass
# =============================================================================
MYSQL_USER = os.getenv("MYSQL_USER", "fastapi")
MYSQL_PASSWORD = os.getenv("MYSQL_PASSWORD", "juHULUaVXEO07jL9")
MYSQL_HOST = os.getenv("MYSQL_HOST", "72.61.172.76")
MYSQL_PORT = os.getenv("MYSQL_PORT", "3306")
MYSQL_DB = os.getenv("MYSQL_DB", "Documents")

DATABASE_URL = f"mysql+pymysql://{MYSQL_USER}:{MYSQL_PASSWORD}@{MYSQL_HOST}:{MYSQL_PORT}/{MYSQL_DB}"

engine = None

# Attempt primary connection to MySQL
try:
    mysql_engine = create_engine(
        DATABASE_URL,
        connect_args={"connect_timeout": 3},
        pool_pre_ping=True
    )
    with mysql_engine.connect() as connection:
        connection.execute(text("SELECT 1"))
    engine = mysql_engine
    print(f"[Database] Successfully connected to MySQL at {MYSQL_HOST}:{MYSQL_PORT}/{MYSQL_DB}")
except Exception as e:
    # =========================================================================
    # DUMMY / LOCAL FALLBACK:
    # When MySQL credentials, server, or port are not yet configured or online,
    # the application falls back to a local SQLite database ('documents.db').
    # Once a valid MySQL link/password is provided, it connects to MySQL above.
    # =========================================================================
    print(f"[Database] Notice: MySQL not reachable ({e}). Using local SQLite database (documents.db).")
    DATABASE_URL = "sqlite:///./documents.db"
    engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

def get_db():
    """FastAPI dependency for database session lifecycle."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
