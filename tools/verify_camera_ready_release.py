#!/usr/bin/env python3
"""Check the public camera-ready manifest, immutable archives, and local links.

This checks publication integrity. It does not execute scientific replay or models.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import stat
import subprocess
import tarfile
import zipfile
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def safe_name(name: str) -> None:
    normalized = name.replace("\\", "/")
    require(not PurePosixPath(normalized).is_absolute(), f"Absolute path: {name}")
    require(".." not in PurePosixPath(normalized).parts, f"Parent traversal: {name}")
    require(not re.match(r"^[A-Za-z]:", normalized), f"Drive path: {name}")


def check_manifest() -> int:
    manifest = json.loads((ROOT / "PUBLICATION_MANIFEST.json").read_text())
    names = [entry["path"] for entry in manifest["files"]]
    require(len(names) == len(set(names)), "Duplicate publication manifest paths")
    for entry in manifest["files"]:
        name = entry["path"]
        safe_name(name)
        path = ROOT / name
        require(path.resolve().is_relative_to(ROOT), f"Escaping file: {name}")
        data = path.read_bytes()
        require(len(data) == entry["bytes"], f"File size differs: {name}")
        require(hashlib.sha256(data).hexdigest() == entry["sha256"], f"SHA differs: {name}")

    # A Git checkout additionally detects unlisted tracked publication files.
    files = subprocess.run(
        ["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=False
    )
    if files.returncode == 0:
        tracked = set(files.stdout.decode().split("\0")) - {"", "PUBLICATION_MANIFEST.json"}
        require(tracked <= set(names), f"Unlisted tracked files: {sorted(tracked - set(names))}")
    return len(names)


def check_archives() -> tuple[int, int, int]:
    release = json.loads((ROOT / "replay/releases/release_status.json").read_text())
    require(release["paper_version"] == 21 and release["status"] == "PUBLIC", "Wrong release")
    zip_count = 0
    member_count = 0
    nested_tar_count = 0
    for entry in release["artifacts"]:
        safe_name(entry["path"])
        path = ROOT / entry["path"]
        data = path.read_bytes()
        require(len(data) == entry["bytes"], f"Release size differs: {path.name}")
        require(hashlib.sha256(data).hexdigest() == entry["sha256"], f"Release SHA differs: {path.name}")
        if path.suffix != ".zip":
            continue
        zip_count += 1
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            require(archive.testzip() is None, f"Archive CRC failure: {path.name}")
            names = archive.namelist()
            require(len(names) == len(set(names)), f"Duplicate archive paths: {path.name}")
            for member in archive.infolist():
                safe_name(member.filename)
                require(not stat.S_ISLNK(member.external_attr >> 16), f"ZIP symlink: {member.filename}")
                member_count += 1
                if member.filename.endswith((".tar.gz", ".tgz")):
                    nested_tar_count += 1
                    with tarfile.open(fileobj=io.BytesIO(archive.read(member))) as nested:
                        for item in nested:
                            safe_name(item.name)
                            require(not item.issym() and not item.islnk(), f"TAR link: {item.name}")
    return zip_count, member_count, nested_tar_count


def check_markdown_links() -> int:
    checked = 0
    for path in ROOT.rglob("*.md"):
        if ".git" in path.relative_to(ROOT).parts:
            continue
        text = re.sub(r"```.*?```", "", path.read_text(), flags=re.DOTALL)
        for target in re.findall(r"!?\[[^\]\n]*\]\(([^)\n]+)\)", text):
            target = target.strip().strip("<>")
            parts = urlsplit(target)
            if parts.scheme or parts.netloc or not parts.path:
                continue
            destination = (path.parent / unquote(parts.path)).resolve()
            require(destination.is_relative_to(ROOT), f"Link escapes checkout: {path}: {target}")
            require(destination.exists(), f"Broken local link: {path.relative_to(ROOT)}: {target}")
            checked += 1
    return checked


def main() -> None:
    count = check_manifest()
    zips, members, nested = check_archives()
    links = check_markdown_links()
    print(json.dumps({
        "status": "PASS",
        "publication_manifest_files": count,
        "zip_archives": zips,
        "zip_members_checked": members,
        "nested_tar_archives_checked": nested,
        "relative_markdown_links_checked": links,
        "scope": "Public file/manifest/archive/link integrity; no scientific replay or inversion.",
    }, indent=2))


if __name__ == "__main__":
    main()
