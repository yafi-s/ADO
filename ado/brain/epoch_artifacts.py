"""Name and preserve the per-epoch artifacts of a training run."""

from pathlib import Path
import re
import tempfile
import uuid


EPOCH_ARTIFACT = re.compile(
    r"(?:checkpoint-epoch[1-9][0-9]*\.pt|(?:metrics|gates)-epoch[1-9][0-9]*\.json|brain-epoch[1-9][0-9]*\.onnx)")
GENERATION = re.compile(r"epoch-generation-[0-9a-f]{32}")


def generations(names):
    return {name for name in names if GENERATION.fullmatch(name)}


def begin_generation(folder, marker=None):
    """Move earlier epoch files aside before making the new generation visible."""
    marker = marker or f"epoch-generation-{uuid.uuid4().hex}"
    names = {path.name for path in folder.iterdir() if path.is_file()}
    old_markers = generations(names) - {marker}
    previous = {name for name in names if EPOCH_ARTIFACT.fullmatch(name)}
    if "metrics.json" in names:
        previous.add("metrics.json")
    if previous or old_markers:
        archive = folder / "previous-epochs"
        archive.mkdir(exist_ok=True)
        prefix = min(old_markers, default="legacy").removeprefix("epoch-generation-")
        archive = Path(tempfile.mkdtemp(prefix=f"{prefix}-", dir=archive))
        for name in sorted(previous):
            (folder / name).rename(archive / name)
    (folder / marker).touch()
    # A reader seeing both markers retries after the old one is archived.
    for name in sorted(old_markers):
        (folder / name).rename(archive / name)
    return marker
