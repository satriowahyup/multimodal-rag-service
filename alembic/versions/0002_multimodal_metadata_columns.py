"""Add multimodal document, chunk, asset, and query telemetry metadata columns.

Revision ID: 0002_multimodal_metadata_columns
Revises: 0001_initial_schema
Create Date: 2026-12-12
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0002_multimodal_metadata_columns"
down_revision: str | None = "0001_initial_schema"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("documents", sa.Column("page_count", sa.Integer(), nullable=True))
    op.add_column(
        "documents",
        sa.Column("chunk_count", sa.Integer(), server_default=sa.text("0"), nullable=False),
    )
    op.add_column(
        "documents",
        sa.Column(
            "modality_counts",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{\"text\": 0, \"table\": 0, \"chart\": 0}'::jsonb"),
            nullable=False,
        ),
    )
    op.add_column(
        "documents",
        sa.Column(
            "ingestion_meta",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
    )
    op.add_column(
        "documents",
        sa.Column(
            "metadata",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
    )

    op.add_column(
        "visual_assets",
        sa.Column(
            "file_size_bytes", sa.BigInteger(), server_default=sa.text("0"), nullable=False
        ),
    )
    op.add_column(
        "visual_assets",
        sa.Column("bbox", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
    )

    op.add_column(
        "document_chunks",
        sa.Column("section_heading", sa.String(length=512), nullable=True),
    )
    op.add_column(
        "document_chunks",
        sa.Column(
            "raw_metadata",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
    )
    op.add_column(
        "document_chunks",
        sa.Column("token_count", sa.Integer(), server_default=sa.text("1"), nullable=False),
    )
    op.add_column(
        "document_chunks",
        sa.Column(
            "embedding_model",
            sa.String(length=128),
            server_default=sa.text("''"),
            nullable=False,
        ),
    )

    op.add_column("query_logs", sa.Column("provider", sa.String(length=32), nullable=True))
    op.add_column("query_logs", sa.Column("model", sa.String(length=128), nullable=True))
    op.add_column(
        "query_logs",
        sa.Column(
            "usage",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
    )


def downgrade() -> None:
    op.drop_column("query_logs", "usage")
    op.drop_column("query_logs", "model")
    op.drop_column("query_logs", "provider")

    op.drop_column("document_chunks", "embedding_model")
    op.drop_column("document_chunks", "token_count")
    op.drop_column("document_chunks", "raw_metadata")
    op.drop_column("document_chunks", "section_heading")

    op.drop_column("visual_assets", "bbox")
    op.drop_column("visual_assets", "file_size_bytes")

    op.drop_column("documents", "metadata")
    op.drop_column("documents", "ingestion_meta")
    op.drop_column("documents", "modality_counts")
    op.drop_column("documents", "chunk_count")
    op.drop_column("documents", "page_count")
