import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, cast, get_args

ROOT = Path(__file__).resolve().parents[2]

Effort = Literal["low", "medium", "high", "xhigh", "max"]


def _effort(value: str) -> Effort:
    if value not in get_args(Effort):
        raise ValueError(f"RAGLAB_EFFORT must be one of {get_args(Effort)}, got {value!r}")
    return cast(Effort, value)


@dataclass(frozen=True)
class Settings:
    model: str = "claude-opus-5-5"
    # Opus 5.5 defaults to medium; set it explicitly so the choice is visible and tunable.
    effort: Effort = "medium"
    max_tokens: int = 16000
    max_tool_turns: int = 6
    top_k: int = 4
    chunk_size: int = 800
    chunk_overlap: int = 120
    embedding_dim: int = 1024
    corpus_dir: Path = field(default=ROOT / "content" / "corpus")
    index_path: Path = field(default=ROOT / ".index" / "index.json")

    @classmethod
    def from_env(cls) -> "Settings":
        defaults = cls()
        return cls(
            model=os.environ.get("RAGLAB_MODEL", defaults.model),
            effort=_effort(os.environ.get("RAGLAB_EFFORT", defaults.effort)),
            top_k=int(os.environ.get("RAGLAB_TOP_K", defaults.top_k)),
            corpus_dir=Path(os.environ.get("RAGLAB_CORPUS_DIR", defaults.corpus_dir)),
            index_path=Path(os.environ.get("RAGLAB_INDEX_PATH", defaults.index_path)),
        )
