import sqlite3
from pathlib import Path
from werkzeug.security import generate_password_hash, check_password_hash

DB_PATH = Path(__file__).with_name("feed_ai.db")


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_connection()

    conn.executescript("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            phone TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            language TEXT NOT NULL DEFAULT 'hi',
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS scan_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            scan_type TEXT NOT NULL,
            protein REAL,
            fdn REAL,
            fda REAL,
            ph REAL,
            aflatoxin REAL,
            mold_prediction TEXT,
            mold_confidence REAL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS feed_products (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            batch_id TEXT UNIQUE NOT NULL,
            manufacturer TEXT NOT NULL,
            origin TEXT NOT NULL,
            manufacturing_date TEXT NOT NULL,
            expiry_date TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
    """)

    # Existing users table migration
    columns = {
        row["name"]
        for row in conn.execute(
            "PRAGMA table_info(users)"
        ).fetchall()
    }

    if "language" not in columns:
        conn.execute(
            "ALTER TABLE users "
            "ADD COLUMN language TEXT NOT NULL DEFAULT 'hi'"
        )
    # Existing scan_history table migration
    scan_history_columns = {
        row["name"]
        for row in conn.execute(
            "PRAGMA table_info(scan_history)"
        ).fetchall()
    }

    if "batch_id" not in scan_history_columns:
        conn.execute(
            "ALTER TABLE scan_history "
            "ADD COLUMN batch_id TEXT"
        )
    conn.commit()
    conn.close()


def create_user(name, phone, password, language="hi"):
    conn = get_connection()

    try:
        cursor = conn.execute(
            """
            INSERT INTO users
            (name, phone, password_hash, language)
            VALUES (?, ?, ?, ?)
            """,
            (
                name.strip(),
                phone.strip(),
                generate_password_hash(password),
                language,
            ),
        )

        conn.commit()
        return cursor.lastrowid

    finally:
        conn.close()


def authenticate_user(phone, password):
    conn = get_connection()

    try:
        user = conn.execute(
            """
            SELECT *
            FROM users
            WHERE phone = ?
            """,
            (phone.strip(),),
        ).fetchone()

        if user and check_password_hash(
            user["password_hash"],
            password
        ):
            return dict(user)

        return None

    finally:
        conn.close()


def get_user(user_id):
    conn = get_connection()

    try:
        row = conn.execute(
            """
            SELECT
                id,
                name,
                phone,
                language,
                created_at
            FROM users
            WHERE id = ?
            """,
            (user_id,),
        ).fetchone()

        return dict(row) if row else None

    finally:
        conn.close()


def set_user_language(user_id, language):
    conn = get_connection()

    try:
        conn.execute(
            """
            UPDATE users
            SET language = ?
            WHERE id = ?
            """,
            (language, user_id),
        )

        conn.commit()

    finally:
        conn.close()


def add_scan(
    user_id,
    scan_type,
    batch_id=None,
    protein=None,
    fdn=None,
    fda=None,
    ph=None,
    aflatoxin=None,
    mold_prediction=None,
    mold_confidence=None,
):
    conn = get_connection()

    try:
        conn.execute(
            """
            INSERT INTO scan_history
            (
                user_id,
                scan_type,
                batch_id,
                protein,
                fdn,
                fda,
                ph,
                aflatoxin,
                mold_prediction,
                mold_confidence
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                scan_type,
                batch_id,
                protein,
                fdn,
                fda,
                ph,
                aflatoxin,
                mold_prediction,
                mold_confidence,
            ),
        )

        conn.commit()

    finally:
        conn.close()


def get_scan_history(user_id, limit=20):
    conn = get_connection()

    try:
        rows = conn.execute(
            """
            SELECT
                id,
                scan_type,
                batch_id,
                protein,
                fdn,
                fda,
                ph,
                aflatoxin,
                mold_prediction,
                mold_confidence,
                created_at
            FROM scan_history
            WHERE user_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (user_id, limit),
        ).fetchall()

        return [dict(row) for row in rows]

    finally:
        conn.close()
# ============================================================
# FEED PRODUCT / BATCH FUNCTIONS
# ============================================================

def create_feed_product(
    batch_id,
    manufacturer,
    origin,
    manufacturing_date,
    expiry_date,
):
    conn = get_connection()

    try:
        cursor = conn.execute(
            """
            INSERT INTO feed_products
            (
                batch_id,
                manufacturer,
                origin,
                manufacturing_date,
                expiry_date
            )
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                batch_id.strip(),
                manufacturer.strip(),
                origin.strip(),
                manufacturing_date.strip(),
                expiry_date.strip(),
            ),
        )

        conn.commit()
        return cursor.lastrowid

    finally:
        conn.close()


def get_feed_product(batch_id):
    conn = get_connection()

    try:
        row = conn.execute(
            """
            SELECT
                id,
                batch_id,
                manufacturer,
                origin,
                manufacturing_date,
                expiry_date,
                created_at
            FROM feed_products
            WHERE batch_id = ?
            """,
            (batch_id.strip(),),
        ).fetchone()

        return dict(row) if row else None

    finally:
        conn.close()