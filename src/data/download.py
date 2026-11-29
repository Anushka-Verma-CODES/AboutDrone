"""Download the three datasets used by the project.

    python -m src.data.download --what all
    python -m src.data.download --what telemetry --normal 400

VisioDECT   Kaggle mirror of the IEEE DataPort release (needs a Kaggle API token
            if anonymous download is refused, see README).
DUT Anti-UAV  detection images + 20 tracking videos (Hugging Face mirror).
UAV-SEAD    PX4 flight logs with anomaly annotations (Hugging Face). The full
            set is ~30 GB, so we take every annotated anomalous flight plus a
            random sample of normal flights.
"""
import argparse
import json
import random
import shutil
import zipfile
from pathlib import Path

from src.config import DUT_RAW, SEAD_RAW, SEED, VISIODECT_RAW

try:
    from huggingface_hub import hf_hub_download
except ImportError:  # plain HTTP fallback
    import tempfile
    import urllib.parse
    import urllib.request

    def hf_hub_download(repo, filename, repo_type="dataset"):
        url = f"https://huggingface.co/datasets/{repo}/resolve/main/{urllib.parse.quote(filename)}"
        out = Path(tempfile.gettempdir()) / "hf_dl" / repo.replace("/", "__") / filename
        out.parent.mkdir(parents=True, exist_ok=True)
        if not out.exists():
            tmp = out.with_suffix(out.suffix + ".part")
            urllib.request.urlretrieve(url, tmp)
            tmp.replace(out)
        return str(out)

DUT_REPO = "aegean-ai/dut-anti-uav"
SEAD_REPO = "aykutkabaoglu/uav-flight-anomaly-dataset"
VISIODECT_KAGGLE = "simeonajakwe/visiodect-for-scenario-based-multi-drone-detection"

DUT_FILES = [
    "detection/train.zip",
    "detection/val.zip",
    "detection/test.zip",
    "tracking/Anti-UAV-Tracking-V0.zip",
    "tracking/Anti-UAV-Tracking-V0GT.zip",
]


def unzip(src: Path, dst: Path):
    marker = dst / f".{src.stem}.done"
    if marker.exists():
        return
    dst.mkdir(parents=True, exist_ok=True)
    print(f"extracting {src.name} -> {dst}")
    with zipfile.ZipFile(src) as z:
        for m in z.infolist():
            # guard against absolute paths / .. in archive members
            target = (dst / m.filename).resolve()
            if not str(target).startswith(str(dst.resolve())):
                raise RuntimeError(f"unsafe path in zip: {m.filename}")
        z.extractall(dst)
    marker.touch()


def get_dut():
    DUT_RAW.mkdir(parents=True, exist_ok=True)
    for f in DUT_FILES:
        local = DUT_RAW / Path(f).name
        if not local.exists():
            print("downloading", f)
            p = hf_hub_download(DUT_REPO, f, repo_type="dataset")
            shutil.copy(p, local)
        sub = "detection" if f.startswith("detection") else "tracking"
        unzip(local, DUT_RAW / sub)


def get_visiodect():
    """Public Kaggle datasets can be fetched without a token from the
    download endpoint; fall back to kagglehub (needs ~/.kaggle/kaggle.json)."""
    import urllib.request

    VISIODECT_RAW.mkdir(parents=True, exist_ok=True)
    z = VISIODECT_RAW / "visiodect.zip"
    if not z.exists():
        url = f"https://www.kaggle.com/api/v1/datasets/download/{VISIODECT_KAGGLE}"
        try:
            print("downloading VisioDECT (~2.1 GB)")
            urllib.request.urlretrieve(url, z)
        except Exception as e:
            print("direct download failed:", e, "- trying kagglehub")
            import kagglehub
            path = Path(kagglehub.dataset_download(VISIODECT_KAGGLE))
            shutil.copytree(path, VISIODECT_RAW / "extracted", dirs_exist_ok=True)
            return
    unzip(z, VISIODECT_RAW / "extracted")


def get_telemetry(n_normal: int):
    SEAD_RAW.mkdir(parents=True, exist_ok=True)
    mapping_path = Path(hf_hub_download(SEAD_REPO, "mapping.json", repo_type="dataset"))
    shutil.copy(mapping_path, SEAD_RAW / "mapping.json")
    mapping = json.loads(mapping_path.read_text())

    anomalous, normal = [], []
    for flight, info in mapping.items():
        ann = info["annotations"][-1]
        if ann["class"] == "Normal":
            normal.append(flight)
        elif ann["class"] != "Uncategorized" and ann["ranges"]:
            anomalous.append(flight)

    random.Random(SEED).shuffle(normal)
    chosen = anomalous + normal[:n_normal]
    print(f"{len(anomalous)} anomalous + {min(n_normal, len(normal))} normal flights")

    failed = []
    for i, flight in enumerate(chosen, 1):
        rel = f"ulg_files/{flight}.ulg"
        out = SEAD_RAW / rel
        if out.exists():
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        try:
            p = hf_hub_download(SEAD_REPO, rel, repo_type="dataset")
            shutil.copy(p, out)
        except Exception as e:  # a handful of mapping entries have no log
            failed.append((flight, str(e)[:80]))
        if i % 50 == 0:
            print(f"  {i}/{len(chosen)}")
    if failed:
        print(f"{len(failed)} flights could not be downloaded")
    (SEAD_RAW / "selected_flights.json").write_text(json.dumps(chosen, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", default="all", choices=["all", "dut", "visiodect", "telemetry"])
    ap.add_argument("--normal", type=int, default=400, help="normal flights to sample")
    a = ap.parse_args()
    if a.what in ("all", "dut"):
        get_dut()
    if a.what in ("all", "visiodect"):
        get_visiodect()
    if a.what in ("all", "telemetry"):
        get_telemetry(a.normal)
