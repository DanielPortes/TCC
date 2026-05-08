from __future__ import annotations

import re
from uuid import UUID

from prefect.artifacts import create_markdown_artifact
from prefect.client.orchestration import get_client
from prefect.client.schemas.actions import ArtifactCreate
from prefect.runtime import flow_run


def _coerce_uuid(value: UUID | str | None) -> UUID | None:
    if value is None:
        return None
    if isinstance(value, UUID):
        return value
    return UUID(str(value))


def _sanitize_artifact_key(key: str | None) -> str | None:
    if key is None:
        return None
    sanitized = re.sub(r"[^a-z0-9-]+", "-", key.lower()).strip("-")
    return sanitized or None


def create_markdown_artifact_on_root_flow(
    *,
    markdown: str,
    key: str | None = None,
    description: str | None = None,
) -> UUID:
    """
    Cria um artifact anexado ao *flow run raiz*.

    Motivação:
    - `prefect.artifacts.create_markdown_artifact()` anexa no contexto atual
      (task run ou flow run do subflow), o que dispersa artifacts em subflows/tasks.
    - Aqui, tentamos anexar no `flow_run.parent_flow_run_id` quando existir; caso
      contrário, no `flow_run.id`.

    Fallback:
    - Se não houver contexto do Prefect (execução fora do runtime) ou se a API
      falhar, cria no contexto atual usando a API padrão.
    """

    key = _sanitize_artifact_key(key)

    try:
        target_flow_run_id = _coerce_uuid(flow_run.parent_flow_run_id) or _coerce_uuid(flow_run.id)
        if target_flow_run_id is None:
            return create_markdown_artifact(markdown=markdown, key=key, description=description)

        with get_client(sync_client=True) as client:
            artifact = client.create_artifact(
                ArtifactCreate(
                    key=key,
                    type="markdown",
                    description=description,
                    data=markdown,
                    flow_run_id=target_flow_run_id,
                )
            )
        return artifact.id
    except Exception:
        return create_markdown_artifact(markdown=markdown, key=key, description=description)
