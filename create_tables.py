"""
Creates all database tables from models.py and adds any columns introduced
since an existing database was created (see models.ensure_schema).

Usage:
    python create_tables.py
"""
from sqlalchemy import create_engine
from config import Config
from models import Base, ensure_schema


def main():
    engine = create_engine(Config.DATABASE_URL)
    ensure_schema(engine)
    print(f"Tables created at {Config.DATABASE_URL}")
    print("Tables:", ", ".join(Base.metadata.tables.keys()))


if __name__ == "__main__":
    main()
