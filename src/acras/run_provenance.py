"""Capture the inputs and software needed to reproduce a training run."""

import hashlib
import json
import os
import platform
import subprocess
import tarfile
from pathlib import Path


def save_run_provenance(root, output_dir, files):
    """Hash used daily files and archive the current project source."""
    import torch

    root, output_dir = Path(root), Path(output_dir)

    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(root), *args], text=True
        ).strip()

    data = []
    for path in files:
        path = Path(path)
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        data.append({"path": str(path), "sha256": digest, "bytes": path.stat().st_size})

    source_names = git("ls-files", "--cached", "--others", "--exclude-standard", "-z")
    with tarfile.open(output_dir / "source.tar.gz", "w:gz") as archive:
        for name in sorted(set(source_names.split("\0"))):
            if name and (
                name.startswith(("src/", "scripts/", "configs/"))
                or name in ("pyproject.toml", "uv.lock")
            ):
                path = root / name
                if path.is_file():
                    archive.add(path, arcname=name, recursive=False)

    metadata = {
        "git_commit": git("rev-parse", "HEAD"),
        "git_status": git("status", "--porcelain"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "environment": {
            key: os.environ.get(key) for key in (
                "CUBLAS_WORKSPACE_CONFIG", "PYTHONHASHSEED", "OMP_NUM_THREADS",
                "SLURM_JOB_ID", "SLURM_JOB_NODELIST",
            )
        },
        "data": data,
    }
    (output_dir / "provenance.json").write_text(json.dumps(metadata, indent=2) + "\n")
    packages = subprocess.check_output(
        [os.sys.executable, "-m", "pip", "freeze"], text=True
    )
    (output_dir / "requirements-frozen.txt").write_text(packages)
