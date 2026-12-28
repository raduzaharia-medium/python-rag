# Type hints for the parts of huggingface_hub this project uses (read by Pylance only)

from pathlib import Path

def snapshot_download(
    repo_id: str,
    *,
    local_dir: str | Path,
    revision: str | None = None,
    allow_patterns: list[str] | None = None,
) -> str: ...
