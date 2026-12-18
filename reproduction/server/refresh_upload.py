"""Refresh local upload ZIP atomically, reusing unchanged data from the old ZIP."""
import json
import os
import shutil
import zipfile
from pathlib import Path

root = Path(__file__).resolve().parents[1]
target = root.parent / "server_upload" / "UAVDet-server.zip"
temporary = target.with_suffix(".new.zip")
if temporary.exists():
    raise FileExistsError(temporary)
with zipfile.ZipFile(target) as old, zipfile.ZipFile(temporary, "w", allowZip64=True) as new:
    manifest = json.loads(old.read("manifest.json"))
    manifest["server_training"] = {"gpu_count": 1, "batch": 32, "workers": 8, "amp": True, "verified_on_server": False}
    for info in old.infolist():
        if not info.filename.startswith("reproduction/datasets/"):
            continue
        with old.open(info) as source, new.open(info, "w", force_zip64=True) as destination:
            shutil.copyfileobj(source, destination, length=8 * 1024**2)
    for folder in (root / "uavdet", root / "server"):
        for path in sorted(folder.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts:
                new.write(path, "reproduction/" + path.relative_to(root).as_posix(), compress_type=zipfile.ZIP_DEFLATED)
    for name in ("README.md", "requirements.txt"):
        new.write(root / name, "reproduction/" + name, compress_type=zipfile.ZIP_DEFLATED)
    new.write(root / "server/README-server.md", "使用说明.md", compress_type=zipfile.ZIP_DEFLATED)
    new.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
print("Verifying full ZIP CRC", flush=True)
with zipfile.ZipFile(temporary) as archive:
    assert archive.testzip() is None
os.replace(temporary, target)
print(f"Ready: {target}; bytes={target.stat().st_size}", flush=True)
