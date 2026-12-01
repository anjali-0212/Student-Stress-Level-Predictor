"""Optional MongoDB persistence for the academic demonstration.

Default behaviour is session-only. MongoDB must be explicitly enabled with
ENABLE_MONGODB_HISTORY=true and is not recommended for public use with real
student information because this demo has no account authentication.
"""
from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from typing import Any

try:
    from pymongo import MongoClient, ASCENDING
    from pymongo.errors import PyMongoError
except ImportError:
    MongoClient = None
    ASCENDING = 1
    PyMongoError = Exception

_client = None
_collection = None
_connection_error = None


def _setting(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name)
    if value:
        return value
    try:
        import streamlit as st
        value = st.secrets.get(name, default)
        return str(value) if value is not None else default
    except Exception:
        return default


def _mongo_enabled() -> bool:
    return str(_setting("ENABLE_MONGODB_HISTORY", "false")).strip().lower() in {"1", "true", "yes", "on"}


def get_collection():
    """Return a configured collection only after explicit opt-in."""
    global _client, _collection, _connection_error
    if not _mongo_enabled():
        return None
    uri = _setting("MONGODB_URI")
    if not uri:
        _connection_error = "MongoDB history is enabled but MONGODB_URI is not configured."
        return None
    if MongoClient is None:
        _connection_error = "Install pymongo to enable optional MongoDB history."
        return None
    if _collection is not None:
        return _collection
    try:
        _client = MongoClient(uri, serverSelectionTimeoutMS=4000, connectTimeoutMS=4000)
        _client.admin.command("ping")
        database = _setting("MONGODB_DATABASE", "student_stress_predictor")
        _collection = _client[database]["predictions"]
        _collection.create_index([("session_id", ASCENDING), ("created_at", -1)])
        _collection.create_index("expires_at", expireAfterSeconds=0)
        _connection_error = None
        return _collection
    except Exception as exc:
        _connection_error = f"MongoDB connection unavailable: {exc}"
        _client = None
        _collection = None
        return None


def database_status() -> tuple[bool, str]:
    if not _mongo_enabled():
        return False, "Session-only mode is active. MongoDB history is disabled by default for this public academic demo."
    collection = get_collection()
    if collection is not None:
        return True, "Optional MongoDB history is enabled; records expire after 30 days."
    return False, _connection_error or "MongoDB is not available. Session-only history remains active."


def save_prediction(record: dict[str, Any], session_id: str) -> bool:
    collection = get_collection()
    if collection is None:
        return False
    document = dict(record)
    document.pop("id", None)
    document["session_id"] = session_id
    document["expires_at"] = datetime.now(timezone.utc) + timedelta(days=30)
    try:
        collection.insert_one(document)
        return True
    except PyMongoError:
        return False


def get_predictions(session_id: str, limit: int = 500) -> list[dict[str, Any]] | None:
    collection = get_collection()
    if collection is None:
        return None
    try:
        documents = list(collection.find({"session_id": session_id}).sort("created_at", -1).limit(limit))
        records = []
        for doc in documents:
            doc["id"] = str(doc.pop("_id"))
            doc.pop("session_id", None)
            doc.pop("expires_at", None)
            records.append(doc)
        return records
    except PyMongoError:
        return None
