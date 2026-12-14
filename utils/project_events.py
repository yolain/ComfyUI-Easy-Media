from typing import Any

from .h3_project import safe_h3_project_name


def send_project_event(hidden: Any, event: str, **payload: Any) -> None:
    """Send only to the submitting client, scoped to the queued workflow."""
    metadata = getattr(hidden, "extra_pnginfo", None)
    workflow = metadata.get("workflow") if isinstance(metadata, dict) else None
    workflow_id = workflow.get("id") if isinstance(workflow, dict) else None
    if not isinstance(workflow_id, str) or not workflow_id:
        return

    try:
        from server import PromptServer

        server = PromptServer.instance
        client_id = getattr(server, "client_id", None)
        # An omitted socket ID would broadcast the project to every client.
        if client_id:
            server.send_sync(event, {**payload, "workflow_id": workflow_id}, client_id)
    except (AttributeError, ImportError, RuntimeError) as error:
        print(  # noqa: T201 - UI notifications must not interrupt rendering
            f"[Easy Media][Project] Unable to notify the frontend: {error}"
        )


def notify_multitrack_project_refresh(
    hidden: Any,
    project_name: str,
    phase: str,
    segment_index: int,
    sampling_pass: str | None = None,
) -> None:
    payload = {"sampling_pass": sampling_pass} if sampling_pass is not None else {}
    send_project_event(
        hidden,
        "easy_multitrack_project_refresh",
        project_name=safe_h3_project_name(project_name),
        phase=phase,
        segment_index=int(segment_index),
        **payload,
    )
