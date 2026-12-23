"""Clear message when the private model weights are not in place."""

from __future__ import annotations

from pathlib import Path

COURT_WEIGHTS = "models/weights/court_kp.pt"


def missing_weights_message(paths, root=".") -> str | None:
    """Return an explanation if any weight file is missing, otherwise None."""
    root = Path(root)
    missing = [str(p) for p in paths if not (root / p).is_file()]
    if not missing:
        return None
    folder = root / "models" / "weights"
    available = sorted(p.name for p in folder.glob("*.pt")) if folder.is_dir() else []
    return (
        "Model weights not found: " + ", ".join(missing) + ". "
        "The trained weights are private and are not part of this repository. "
        "Put your own .pt files in models/weights/ and set their paths at the top of main.py. "
        "Files there now: " + (", ".join(available) if available else "none") + "."
    )
