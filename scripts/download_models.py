"""Tải tự động gói trọng số mô hình đã huấn luyện từ GitHub Release (v1.0.0-models)."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Callable

PINNED_RELEASE_TAG = "v1.0.0-models"

RELEASE_MANIFEST: dict[str, Any] = {
    "schema_version": "1.0",
    "repository": "https://github.com/Nhan-create/CNTT-KLCN155-waste-detection",
    "release_tag": PINNED_RELEASE_TAG,
    "release_url": (
        "https://github.com/Nhan-create/CNTT-KLCN155-waste-detection/"
        f"releases/tag/{PINNED_RELEASE_TAG}"
    ),
    "packages": {
        "app-models": {
            "archive_name": "cntt-klcn155-app-models-v1.0.0.zip",
            "download_url": (
                "https://github.com/Nhan-create/CNTT-KLCN155-waste-detection/"
                f"releases/download/{PINNED_RELEASE_TAG}/cntt-klcn155-app-models-v1.0.0.zip"
            ),
            "size_bytes": 77621360,
            "sha256": "1293dca3b93dadb0b4866d81037c954f7908f3207166c3245f134c8c2335ad2c",
            "files": [
                "artifacts/official_run/best_model.pt",
                "artifacts/detection_v2/E2_ssdlite320_10cls/weights/best.pt",
                "artifacts/detection_v2/E1_yolov8n_10cls/weights/best.pt",
            ],
        },
    },
    "models": [
        {
            "id": "classifier_mobilenetv3_large",
            "name": "MobileNetV3-Large 10-Class Classifier",
            "relative_path": "artifacts/official_run/best_model.pt",
            "package": "app-models",
            "size_bytes": 50929856,
            "sha256": "c824fec4f3d1dffff946cd8ad7e2d4f121be33e684dda4e6af92b5bda343e424",
        },
        {
            "id": "detector_e2_ssdlite320_10cls",
            "name": "SSDLite320-MobileNetV3 10-Class Detector",
            "relative_path": "artifacts/detection_v2/E2_ssdlite320_10cls/weights/best.pt",
            "package": "app-models",
            "size_bytes": 28459990,
            "sha256": "c9eb52efe6c5592340843d7678ae7d742eb2250d5ee9aaebbae620b8ebd465e7",
        },
        {
            "id": "detector_e1_yolov8n_10cls",
            "name": "YOLOv8n 10-Class Detector",
            "relative_path": "artifacts/detection_v2/E1_yolov8n_10cls/weights/best.pt",
            "package": "app-models",
            "size_bytes": 6228451,
            "sha256": "7e986deed90ba4208f4662039c1e78b2d03ffb41a6e57e8235184db78aec32d8",
        },
    ],
}


def compute_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def load_manifest(manifest_path: Path | None = None) -> dict[str, Any]:
    if manifest_path is not None and manifest_path.is_file():
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    return json.loads(json.dumps(RELEASE_MANIFEST))


def _default_url_downloader(url: str, destination: Path) -> None:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "CNTT-KLCN155-ModelDownloader/1.0"},
    )
    with urllib.request.urlopen(request, timeout=120) as response, destination.open(
        "wb"
    ) as output_file:
        shutil.copyfileobj(response, output_file, length=1024 * 1024)


def download_release_models(
    target_root: Path = Path("."),
    *,
    force: bool = False,
    manifest_path: Path | None = None,
    downloader: Callable[[str, Path], None] | None = None,
) -> dict[str, Any]:
    """Tải và giải nén bộ trọng số mô hình vào thư mục dự án."""
    manifest = load_manifest(manifest_path)
    pkg_meta = manifest["packages"]["app-models"]
    models_by_path = {m["relative_path"]: m for m in manifest["models"]}
    fetch_fn = downloader or _default_url_downloader

    results: list[dict[str, Any]] = []
    all_verified = True
    for rel_path in pkg_meta["files"]:
        model_meta = models_by_path[rel_path]
        dest = (target_root / rel_path).resolve()
        if dest.is_file():
            actual_sha = compute_sha256(dest)
            if actual_sha == model_meta["sha256"].lower():
                results.append(
                    {
                        "relative_path": rel_path,
                        "name": model_meta["name"],
                        "status": "already_present_verified",
                    }
                )
                continue
            if not force:
                raise RuntimeError(
                    f"Refusing to overwrite existing weights at {rel_path} without --force"
                )
        all_verified = False

    if all_verified:
        return {
            "release_tag": manifest["release_tag"],
            "target_root": str(target_root.resolve()),
            "models": results,
        }

    results.clear()
    target_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="cntt_klcn155_models_", dir=target_root
    ) as tmp_dir:
        archive_path = Path(tmp_dir) / pkg_meta["archive_name"]
        fetch_fn(pkg_meta["download_url"], archive_path)
        if compute_sha256(archive_path) != pkg_meta["sha256"].lower():
            raise RuntimeError("Archive SHA-256 verification failed")
        with zipfile.ZipFile(archive_path, "r") as zf:
            for rel_path in pkg_meta["files"]:
                model_meta = models_by_path[rel_path]
                dest_path = (target_root / rel_path).resolve()
                dest_path.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(rel_path, "r") as src_s, dest_path.open("wb") as dst_s:
                    shutil.copyfileobj(src_s, dst_s, length=1024 * 1024)
                if compute_sha256(dest_path) != model_meta["sha256"].lower():
                    raise RuntimeError(f"Checksum mismatch for {rel_path}")
                results.append(
                    {
                        "relative_path": rel_path,
                        "name": model_meta["name"],
                        "status": "downloaded_and_verified",
                    }
                )

    return {
        "release_tag": manifest["release_tag"],
        "target_root": str(target_root.resolve()),
        "models": results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Tải bộ trọng số mô hình từ GitHub Release."
    )
    parser.add_argument("--target-root", type=Path, default=Path("."))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    try:
        summary = download_release_models(args.target_root, force=args.force)
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
