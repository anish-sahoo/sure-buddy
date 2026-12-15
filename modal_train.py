import os
import shlex
import shutil
import subprocess
from pathlib import Path

import modal

GPU = "H100"
ROOT = Path(__file__).parent
REMOTE = "/root/sure-buddy"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install_from_pyproject(str(ROOT / "pyproject.toml"), optional_dependencies=["train"])
    .env({"PYTHONPATH": f"{REMOTE}/src", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(ROOT / "src", f"{REMOTE}/src")
    .add_local_dir(ROOT / "scripts", f"{REMOTE}/scripts")
)
volume = modal.Volume.from_name("surebuddy-outputs", create_if_missing=True)
app = modal.App("surebuddy-train", image=image)


@app.function(gpu=GPU, timeout=3 * 60 * 60, volumes={"/vol": volume})
def train(name: str, extra: str) -> str:
    cmd = ["python", "scripts/train_classifier.py", "--name", name, *shlex.split(extra)]
    subprocess.run(cmd, cwd=REMOTE, check=True)
    # Copy the run dir only: outputs/latest/ is a symlink, which volumes don't keep.
    run_dir = (Path(REMOTE) / "outputs/latest/train_classifier").resolve()
    shutil.copytree(run_dir, f"/vol/train_classifier/{run_dir.name}")
    volume.commit()
    return run_dir.name


@app.local_entrypoint()
def main(name: str = "deberta_scifact_healthver", extra: str = ""):
    run_name = train.remote(name, extra)
    prefix = f"train_classifier/{run_name}"
    local = ROOT / "outputs" / prefix
    for entry in volume.iterdir(prefix, recursive=True):
        if entry.type != modal.volume.FileEntryType.FILE:
            continue
        dest = ROOT / "outputs" / entry.path
        dest.parent.mkdir(parents=True, exist_ok=True)
        with open(dest, "wb") as f:
            for chunk in volume.read_file(entry.path):
                f.write(chunk)
    link = ROOT / "outputs/latest/train_classifier"
    link.parent.mkdir(parents=True, exist_ok=True)
    link.unlink(missing_ok=True)
    link.symlink_to(os.path.relpath(local, link.parent))
    print(f"downloaded to {local}, outputs/latest/train_classifier points at it")
