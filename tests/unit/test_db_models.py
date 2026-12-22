"""Database model contract tests that do not require a PostgreSQL server."""

from __future__ import annotations

from pgvector.sqlalchemy import VECTOR
from sqlalchemy import CheckConstraint, UniqueConstraint
from sqlalchemy.dialects.postgresql import TSVECTOR

from multimodal_rag_service.db.models import (
    Base,
    Document,
    DocumentChunk,
    QueryLog,
    VisualAsset,
)


def test_models_include_tenant_scoped_dedup_and_cascading_relations() -> None:
    document_table = Document.__table__
    unique_constraints = [
        constraint
        for constraint in document_table.constraints
        if isinstance(constraint, UniqueConstraint)
    ]

    assert any(
        tuple(column.name for column in constraint.columns) == ("tenant_id", "sha256_hash")
        for constraint in unique_constraints
    )
    chunk_document_fk = next(iter(DocumentChunk.__table__.c.document_id.foreign_keys))
    asset_document_fk = next(iter(VisualAsset.__table__.c.document_id.foreign_keys))
    assert chunk_document_fk.ondelete == "CASCADE"
    assert asset_document_fk.ondelete == "CASCADE"
    assert QueryLog.__table__.c.tenant_id.nullable is False


def test_chunks_have_fixed_vector_and_generated_full_text_search() -> None:
    chunk_table = DocumentChunk.__table__
    embedding_type = chunk_table.c.embedding.type

    assert isinstance(embedding_type, VECTOR)
    assert embedding_type.dim == 1536
    assert isinstance(chunk_table.c.search_vector.type, TSVECTOR)
    assert chunk_table.c.search_vector.computed is not None
    assert "to_tsvector" in chunk_table.c.search_vector.computed.sqltext.text


def test_tenant_indexes_and_expected_entity_tables_exist() -> None:
    assert {"documents", "visual_assets", "document_chunks", "query_logs"} <= set(
        Base.metadata.tables
    )
    assert any(
        isinstance(constraint, CheckConstraint) and "status" in str(constraint.sqltext)
        for constraint in Document.__table__.constraints
    )
