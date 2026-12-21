"""Golden evaluation dataset loader and validation."""

import json
from pathlib import Path

from pydantic import BaseModel, Field

from app.core.exceptions import ValidationDomainError


class EvalCase(BaseModel):
    """Single golden benchmark query with expected retrieval/refusal ground truth."""

    case_id: str
    query: str
    should_refuse: bool
    expected_sources: list[str] = Field(default_factory=list)
    expected_heading_contains: str | None = None
    expected_terms: list[str] = Field(default_factory=list)
    category: str = "general"


def load_golden_set(
    dataset_path: str | Path, *, workspace_root: Path | None = None
) -> list[EvalCase]:
    """Load and validate a JSONL benchmark file safely within workspace_root if given."""
    raw_path = Path(dataset_path)
    if workspace_root is not None:
        resolved_root = workspace_root.resolve()
        candidate = resolved_root / raw_path if not raw_path.is_absolute() else raw_path
        resolved = candidate.resolve()
        if not resolved.is_relative_to(resolved_root):
            raise ValidationDomainError(
                "Evaluation dataset path must reside inside workspace root."
            )
    else:
        resolved = raw_path.resolve()

    if not resolved.exists() or not resolved.is_file():
        raise ValidationDomainError(f"Evaluation dataset not found: {dataset_path}")

    cases: list[EvalCase] = []
    for line_no, line in enumerate(resolved.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            cases.append(EvalCase.model_validate(json.loads(stripped)))
        except Exception as exc:
            raise ValidationDomainError(
                f"Invalid golden set row at {dataset_path}:{line_no}: {exc}"
            ) from exc

    if not cases:
        raise ValidationDomainError(f"Evaluation dataset {dataset_path} is empty.")
    return cases
