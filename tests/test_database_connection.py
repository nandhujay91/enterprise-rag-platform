
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
import os


def test_database_connection():

    print("\nPOSTGRESQL CONNECTION TEST")
    print("=" * 60)

    # Load environment variables
    load_dotenv()

    database_url = os.getenv("DATABASE_URL")

    if not database_url:
        raise ValueError("DATABASE_URL not found in .env file.")

    # Create SQLAlchemy engine
    engine = create_engine(
        database_url,
        pool_pre_ping=True,
    )

    # Test database connection
    with engine.connect() as connection:

        result = connection.execute(
            text("""
                SELECT
                    current_database(),
                    current_user,
                    version()
            """)
        )

        database_name, username, version = result.fetchone()

        print(f"Database: {database_name}")
        print(f"Username: {username}")
        print(f"PostgreSQL: {version}")

        # Verify pgvector
        vector_result = connection.execute(
            text("""
                SELECT extversion
                FROM pg_extension
                WHERE extname = 'vector'
            """)
        )

        vector_version = vector_result.scalar_one_or_none()

        if not vector_version:
            raise RuntimeError("pgvector extension is not enabled.")

        print(f"pgvector version: {vector_version}")

        # Verify document table
        table_result = connection.execute(
            text("""
                SELECT COUNT(*)
                FROM information_schema.tables
                WHERE table_schema = 'public'
                AND table_name = 'document_chunks'
            """)
        )

        table_exists = table_result.scalar_one() == 1

        print(
            f"Document table: "
            f"{'PASS' if table_exists else 'FAIL'}"
        )

        if not table_exists:
            raise RuntimeError("document_chunks table not found.")

    engine.dispose()

    print("\n" + "=" * 60)
    print("PASS: Python database connection successful.")


if __name__ == "__main__":
    test_database_connection()
