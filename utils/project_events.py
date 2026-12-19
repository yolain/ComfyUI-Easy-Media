from collections.abc import Callable
from typing import Any

from .h3_project import safe_h3_project_name


def project_event_sender(hidden: Any) -> Callable[..., None]:
    """Capture the submitting client before sending events from background work."""
    def ignore(event: str, **payload: Any) -> None:
        pass

    metadata = getattr(hidden, "extra_pnginfo", None)
    workflow = metadata.get("workflow") if isinstance(metadata, dict) else None
    workflow_id = workflow.get("id") if isinstance(workflow, dict) else None
    if not isinstance(workflow_id, str) or not workflow_id:
        return ignore

    try:
        from server import PromptServer

        server = PromptServer.instance
        client_id = getattr(server, "client_id", None)
    except (AttributeError, ImportError, RuntimeError) as error:
        print(f"[Easy Media][Project] Unable to notify the frontend: {error}")  # noqa: T201
        return ignore
    if not client_id:
        return ignore

    def send(event: str, **payload: Any) -> None:
        try:
            server.send_sync(event, {**payload, "workflow_id": workflow_id}, client_id)
        except (AttributeError, RuntimeError) as error:
            print(f"[Easy Media][Project] Unable to notify the frontend: {error}")  # noqa: T201

    return send


def send_project_event(hidden: Any, event: str, **payload: Any) -> None:
    project_event_sender(hidden)(event, **payload)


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
