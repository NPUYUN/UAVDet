"""Create one local ZIP; never connect to or upload to a server."""
import json
import shutil
import tarfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT.parent / "server_upload"


def compression(name):
    return zipfile.ZIP_STORED if Path(name).suffix.lower() in {".jpg", ".jpeg", ".png"} else zipfile.ZIP_DEFLATED


def main():
    OUTPUT.mkdir(exist_ok=True)
    destination = OUTPUT / "UAVDet-server.zip"
    if destination.exists():
        raise FileExistsError(destination)
    manifest = {"format": "YOLO detection", "datasets": {},
                "excludes": [".cache", "raw duplicate datasets", "runs", "__pycache__"],
                "server_verified": False, "training_started": False}
    total = sum(p.stat().st_size for p in (ROOT / "datasets").rglob("*") if p.is_file())
    if shutil.disk_usage(OUTPUT).free < total + 1024**3:
        raise OSError("Not enough free space for ZIP")
    code_count = 0
    with zipfile.ZipFile(destination, "w", allowZip64=True, compresslevel=1) as archive:
        for folder in (ROOT / "uavdet", ROOT / "server"):
            for path in sorted(folder.rglob("*")):
                if path.is_file() and "__pycache__" not in path.parts:
                    archive.write(path, "reproduction/" + path.relative_to(ROOT).as_posix(), compress_type=zipfile.ZIP_DEFLATED)
                    code_count += 1
        for path in (ROOT / "README.md", ROOT / "requirements.txt"):
            archive.write(path, "reproduction/" + path.name, compress_type=zipfile.ZIP_DEFLATED)
            code_count += 1
        for name in ("dut", "detfly"):
            staging = OUTPUT / f"dataset-{name}.tar"
            count = size = 0
            print(f"Adding {name} to single ZIP", flush=True)
            if staging.exists():
                # Reuse completed local staging archives for sequential disk reads.
                with tarfile.open(staging, "r|") as source:
                    for member in source:
                        if not member.isfile() or not member.name.startswith(f"reproduction/datasets/{name}/"):
                            raise ValueError(f"Unexpected staging entry: {member.name}")
                        info = zipfile.ZipInfo(member.name)
                        info.compress_type = compression(member.name)
                        info.file_size = member.size
                        with source.extractfile(member) as incoming, archive.open(info, "w", force_zip64=True) as outgoing:
                            shutil.copyfileobj(incoming, outgoing, length=1024**2)
                        count += 1
                        size += member.size
            else:
                for path in sorted((ROOT / "datasets" / name).rglob("*")):
                    if path.is_file() and path.suffix != ".cache":
                        archive.write(path, "reproduction/" + path.relative_to(ROOT).as_posix(), compress_type=compression(path.name))
                        count += 1
                        size += path.stat().st_size
            manifest["datasets"][name] = {"files": count, "bytes": size,
                "conversion": json.loads((ROOT / "datasets" / name / "conversion.json").read_text(encoding="utf-8"))}
        archive.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2), compress_type=zipfile.ZIP_DEFLATED)
        archive.write(ROOT / "server" / "README-server.md", "使用说明.md", compress_type=zipfile.ZIP_DEFLATED)
    print("Verifying full ZIP CRC", flush=True)
    with zipfile.ZipFile(destination) as archive:
        bad = archive.testzip()
        if bad:
            raise RuntimeError(f"ZIP verification failed: {bad}")
        assert len(archive.namelist()) == sum(d["files"] for d in manifest["datasets"].values()) + code_count + 2
    print(f"Ready: {destination}; bytes={destination.stat().st_size}", flush=True)


if __name__ == "__main__":
    main()
