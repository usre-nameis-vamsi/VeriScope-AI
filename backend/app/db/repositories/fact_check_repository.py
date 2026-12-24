"""Repository encapsulating SQLAlchemy persistence for Phase 6 fact-check reports."""

from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from backend.app.db.models import (
    EvidenceAssessment,
    ExtractedClaim,
    FactCheckReport,
    RetrievedEvidence,
)
from backend.app.services.evidence.evidence_analyzer import ClaimAssessmentResult


class FactCheckRepository:
    """User-scoped data-access layer for fact_check_reports and child tables."""

    @staticmethod
    def save_report(
        session: Session,
        *,
        user_id: uuid.UUID,
        input_text: str,
        overall_verdict: str,
        summary: str,
        provider_name: str,
        provider_is_mock: bool,
        ml_prediction_snapshot: dict[str, Any] | None,
        limitations: list[str],
        claim_assessments: list[ClaimAssessmentResult],
    ) -> FactCheckReport:
        report = FactCheckReport(
            user_id=user_id,
            input_text=input_text,
            overall_verdict=overall_verdict,
            summary=summary,
            provider_name=provider_name,
            provider_is_mock=provider_is_mock,
            ml_prediction_snapshot=ml_prediction_snapshot,
            limitations=limitations,
        )
        session.add(report)
        session.flush()

        for assessment in claim_assessments:
            claim_uuid = uuid.UUID(assessment.claim.claim_id)
            claim_row = ExtractedClaim(
                id=claim_uuid,
                report_id=report.id,
                claim_index=assessment.claim.claim_index,
                original_text=assessment.claim.original_text,
                cleaned_claim=assessment.claim.cleaned_claim,
                search_query=assessment.claim.search_query,
            )
            session.add(claim_row)

            all_classified = (
                assessment.supporting_evidence
                + assessment.contradicting_evidence
                + assessment.neutral_evidence
                + assessment.insufficient_evidence
            )
            for ev in all_classified:
                ev_row = RetrievedEvidence(
                    id=uuid.UUID(ev.evidence.evidence_id),
                    report_id=report.id,
                    claim_id=claim_uuid,
                    title=ev.evidence.title,
                    publisher_domain=ev.evidence.publisher_domain,
                    url=ev.evidence.url,
                    excerpt=ev.evidence.excerpt,
                    publication_date=ev.evidence.publication_date,
                    retrieved_at=ev.evidence.retrieved_at,
                    classification=ev.classification,
                    directness=ev.directness,
                    classification_reason=ev.classification_reason,
                    relevance_score=ev.evidence.relevance_score,
                    is_mock=ev.evidence.is_mock,
                    source_metadata=ev.evidence.source_metadata,
                )
                session.add(ev_row)

            assess_row = EvidenceAssessment(
                report_id=report.id,
                claim_id=claim_uuid,
                verdict=assessment.verdict,
                explanation=assessment.explanation,
                evidence_coverage=assessment.evidence_coverage,
                supporting_count=len(assessment.supporting_evidence),
                contradicting_count=len(assessment.contradicting_evidence),
                neutral_count=len(assessment.neutral_evidence),
                insufficient_count=len(assessment.insufficient_evidence),
                limitations=assessment.limitations,
            )
            session.add(assess_row)

        session.flush()
        session.refresh(report)
        return report

    @staticmethod
    def list_reports(
        session: Session,
        *,
        user_id: uuid.UUID,
        limit: int = 20,
        offset: int = 0,
        verdict: str | None = None,
    ) -> tuple[list[FactCheckReport], int]:
        filters = [FactCheckReport.user_id == user_id]
        if verdict is not None:
            filters.append(FactCheckReport.overall_verdict == verdict)

        count_stmt = select(func.count()).select_from(FactCheckReport).where(*filters)
        total = int(session.scalar(count_stmt) or 0)

        rows_stmt = (
            select(FactCheckReport)
            .options(selectinload(FactCheckReport.claims))
            .where(*filters)
            .order_by(FactCheckReport.created_at.desc(), FactCheckReport.id.desc())
            .limit(limit)
            .offset(offset)
        )
        items = list(session.scalars(rows_stmt).all())
        return items, total

    @staticmethod
    def get_report_by_id(
        session: Session,
        *,
        report_id: uuid.UUID,
        user_id: uuid.UUID,
    ) -> FactCheckReport | None:
        stmt = (
            select(FactCheckReport)
            .options(
                selectinload(FactCheckReport.claims).selectinload(ExtractedClaim.evidence_items),
                selectinload(FactCheckReport.claims).selectinload(ExtractedClaim.assessment),
            )
            .where(
                FactCheckReport.id == report_id,
                FactCheckReport.user_id == user_id,
            )
        )
        return session.scalars(stmt).first()

    @staticmethod
    def delete_report(
        session: Session,
        *,
        report_id: uuid.UUID,
        user_id: uuid.UUID,
    ) -> bool:
        stmt = select(FactCheckReport).where(
            FactCheckReport.id == report_id,
            FactCheckReport.user_id == user_id,
        )
        report = session.scalars(stmt).first()
        if report is None:
            return False
        session.delete(report)
        session.flush()
        return True
