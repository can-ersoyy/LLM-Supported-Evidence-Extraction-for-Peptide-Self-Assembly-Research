"""extend audit and extraction_method enums

Revision ID: 6e5d15ae6c8f
Revises: 912f6e4c05e0
Create Date: 2026-11-30 15:50:19.082978

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
import sqlmodel


# revision identifiers, used by Alembic.
revision: str = '6e5d15ae6c8f'
down_revision: Union[str, Sequence[str], None] = '912f6e4c05e0'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


_OLD_AUDIT_TYPE = sa.Enum('FIELD_MISMATCH', 'LLM_ONLY_ENTRY', name='audittype')
_NEW_AUDIT_TYPE = sa.Enum('FIELD_MISMATCH', 'LLM_ONLY_ENTRY', 'MANUAL_ONLY_ENTRY', name='audittype')

_OLD_VERDICT = sa.Enum(
    'LLM_CORRECT_GOLDEN_WRONG',
    'GOLDEN_CORRECT_LLM_WRONG',
    'EQUIVALENT_NORMALIZATION',
    'VALID_UNCURATED_IN_GOLDEN',
    'HALLUCINATED_OR_OUT_OF_SCOPE',
    'AMBIGUOUS_NEEDS_HUMAN',
    name='disagreementverdict',
)
_NEW_VERDICT = sa.Enum(
    'LLM_CORRECT_GOLDEN_WRONG',
    'GOLDEN_CORRECT_LLM_WRONG',
    'EQUIVALENT_NORMALIZATION',
    'VALID_UNCURATED_IN_GOLDEN',
    'HALLUCINATED_OR_OUT_OF_SCOPE',
    'GOLDEN_WRONG_OR_UNSUPPORTED',
    'GOLDEN_CORRECT_LLM_MISSED',
    'AMBIGUOUS_NEEDS_HUMAN',
    name='disagreementverdict',
)

_OLD_EXTRACTION_METHOD = sa.Enum(
    'DIRECT_PDF',
    'FACTORED',
    'MULTIMODAL_BLOCKS',
    'TEXT',
    name='extractionmethod',
)
_NEW_EXTRACTION_METHOD = sa.Enum(
    'DIRECT_PDF',
    'FACTORED',
    'MULTIMODAL_BLOCKS',
    'TEXT',
    'AGENTIC',
    name='extractionmethod',
)


def upgrade() -> None:
    """Upgrade schema."""
    with op.batch_alter_table('golden_disagreement_audit', schema=None) as batch_op:
        batch_op.alter_column(
            'audit_type',
            existing_type=sa.VARCHAR(length=14),
            type_=_NEW_AUDIT_TYPE,
            existing_nullable=False,
        )
        batch_op.alter_column(
            'verdict',
            existing_type=_OLD_VERDICT,
            type_=_NEW_VERDICT,
            existing_nullable=False,
        )
        batch_op.alter_column(
            'human_verdict',
            existing_type=_OLD_VERDICT,
            type_=_NEW_VERDICT,
            existing_nullable=True,
        )

    with op.batch_alter_table('peptide_entry', schema=None) as batch_op:
        batch_op.alter_column(
            'extraction_method',
            existing_type=_OLD_EXTRACTION_METHOD,
            type_=_NEW_EXTRACTION_METHOD,
            existing_nullable=True,
        )


def downgrade() -> None:
    """Downgrade schema."""
    with op.batch_alter_table('peptide_entry', schema=None) as batch_op:
        batch_op.alter_column(
            'extraction_method',
            existing_type=_NEW_EXTRACTION_METHOD,
            type_=_OLD_EXTRACTION_METHOD,
            existing_nullable=True,
        )

    with op.batch_alter_table('golden_disagreement_audit', schema=None) as batch_op:
        batch_op.alter_column(
            'human_verdict',
            existing_type=_NEW_VERDICT,
            type_=_OLD_VERDICT,
            existing_nullable=True,
        )
        batch_op.alter_column(
            'verdict',
            existing_type=_NEW_VERDICT,
            type_=_OLD_VERDICT,
            existing_nullable=False,
        )
        batch_op.alter_column(
            'audit_type',
            existing_type=_NEW_AUDIT_TYPE,
            type_=sa.VARCHAR(length=14),
            existing_nullable=False,
        )
