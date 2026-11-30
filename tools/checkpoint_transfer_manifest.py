"""Create and verify bounded, owner-only checkpoint recovery inventories.

This tool performs local filesystem checks only. It does not upload, download,
encrypt, or publish artifacts. Keep the printed manifest digest through a
separate trusted channel from any future transfer destination.
"""

import argparse
import hashlib
import hmac
import json
import os
from pathlib import Path, PurePosixPath
import re
import secrets
import stat
import sys

MANIFEST_NAME = "xy-transfer-manifest.json"
TEMP_PREFIX = ".xy-transfer-manifest.tmp-"
MAX_TOTAL_BYTES = 32 * 1024 * 1024
MAX_FILE_COUNT = 512
MAX_ENTRY_COUNT = 1024
MAX_PATH_DEPTH = 16
MAX_MANIFEST_BYTES = 1024 * 1024
HEX_40 = re.compile(r"^[0-9a-f]{40}$")
HEX_64 = re.compile(r"^[0-9a-f]{64}$")
EXPERIMENT_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class TransferManifestError(ValueError):
    """An unsafe or inconsistent local recovery package was found."""


def canonical_json(value):
    return (json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":")) + "\n").encode("ascii")


def validate_identity(identity):
    expected = {
        "experiment_id",
        "source_sha",
        "config_sha256",
        "dataset_id",
        "tokenizer_sha256",
    }
    if not isinstance(identity, dict) or set(identity) != expected:
        raise TransferManifestError("invalid experiment identity fields")
    if not isinstance(identity["experiment_id"], str) or not EXPERIMENT_ID.fullmatch(identity["experiment_id"]):
        raise TransferManifestError("invalid experiment identity")
    for key, pattern in (
        ("source_sha", HEX_40),
        ("config_sha256", HEX_64),
        ("dataset_id", HEX_64),
        ("tokenizer_sha256", HEX_64),
    ):
        if not isinstance(identity[key], str) or not pattern.fullmatch(identity[key]):
            raise TransferManifestError("invalid experiment digest identity")
    return identity


def open_directory_path_without_symlinks(path):
    if not path.is_absolute():
        raise TransferManifestError("recovery root could not be anchored")
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
    try:
        descriptor = os.open(os.sep, flags)
        for component in path.parts[1:]:
            child = os.open(component, flags, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = child
        return descriptor
    except OSError as error:
        if "descriptor" in locals():
            os.close(descriptor)
        raise TransferManifestError("recovery root contains an unsafe path component") from error


def checked_root(root, *, write=False):
    root = Path(root)
    descriptor = None
    try:
        named_info = root.lstat()
        if not stat.S_ISDIR(named_info.st_mode) or stat.S_ISLNK(named_info.st_mode):
            raise TransferManifestError("recovery root must be a real directory")
        resolved = root.resolve(strict=True)
        descriptor = open_directory_path_without_symlinks(resolved)
        info = os.fstat(descriptor)
    except OSError as error:
        if descriptor is not None:
            os.close(descriptor)
        raise TransferManifestError("recovery root is unavailable") from error
    except RuntimeError as error:
        if descriptor is not None:
            os.close(descriptor)
        raise TransferManifestError("recovery root could not be resolved safely") from error
    if (named_info.st_dev, named_info.st_ino) != (info.st_dev, info.st_ino):
        os.close(descriptor)
        raise TransferManifestError("recovery root changed while being opened")
    if info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) & 0o077:
        os.close(descriptor)
        raise TransferManifestError("recovery root must be owner-controlled")
    required = 0o500 | (0o200 if write else 0)
    if stat.S_IMODE(info.st_mode) & required != required:
        os.close(descriptor)
        raise TransferManifestError("recovery root lacks required owner permissions")
    return descriptor


def validate_component(name):
    if (
        not name
        or name in {".", ".."}
        or "/" in name
        or "\\" in name
        or ":" in name
        or any(ord(character) < 32 or 0x7F <= ord(character) <= 0x9F for character in name)
        or any(0xD800 <= ord(character) <= 0xDFFF for character in name)
    ):
        raise TransferManifestError("recovery package contains an invalid path")


def checked_directory(info):
    mode = stat.S_IMODE(info.st_mode)
    if (
        not stat.S_ISDIR(info.st_mode)
        or info.st_uid != os.geteuid()
        or mode & 0o077
        or mode & 0o500 != 0o500
    ):
        raise TransferManifestError("recovery package contains an unsafe directory")


def checked_file(info):
    mode = stat.S_IMODE(info.st_mode)
    if (
        not stat.S_ISREG(info.st_mode)
        or info.st_uid != os.geteuid()
        or info.st_nlink != 1
        or mode & 0o077
        or mode & 0o400 != 0o400
    ):
        raise TransferManifestError("recovery package contains an unsafe file")


def hash_file_at(directory_fd, name, expected_info):
    flags = (
        os.O_RDONLY
        | os.O_NONBLOCK
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )
    try:
        descriptor = os.open(name, flags, dir_fd=directory_fd)
        with os.fdopen(descriptor, "rb", buffering=0, closefd=True) as source:
            before = os.fstat(source.fileno())
            checked_file(before)
            if (
                (before.st_dev, before.st_ino, before.st_size)
                != (expected_info.st_dev, expected_info.st_ino, expected_info.st_size)
            ):
                raise TransferManifestError("recovery package changed while being inspected")
            digest = hashlib.sha256()
            size = 0
            while True:
                remaining = expected_info.st_size - size
                chunk = source.read(min(1024 * 1024, remaining + 1))
                if not chunk:
                    break
                size += len(chunk)
                if size > expected_info.st_size:
                    raise TransferManifestError("recovery package file grew while being inspected")
                digest.update(chunk)
            after = os.fstat(source.fileno())
    except OSError as error:
        raise TransferManifestError("recovery package file could not be read safely") from error
    identity_before = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns)
    identity_after = (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns)
    if (
        identity_before != identity_after
        or size != before.st_size
        or size != expected_info.st_size
    ):
        raise TransferManifestError("recovery package changed while being inspected")
    return size, digest.hexdigest()


def collect_files(root_fd, max_total_bytes):
    entries = []
    total_bytes = 0
    total_entries = 0

    def visit(directory_fd, relative_parts):
        nonlocal total_bytes, total_entries
        try:
            with os.scandir(directory_fd) as iterator:
                for child in iterator:
                    name = child.name
                    if not relative_parts and name == MANIFEST_NAME:
                        continue
                    validate_component(name)
                    if name.startswith(".") or name in {"process.pid", "stop.request"}:
                        raise TransferManifestError("recovery package contains hidden or transient process state")
                    total_entries += 1
                    if total_entries > MAX_ENTRY_COUNT:
                        raise TransferManifestError("recovery package contains too many entries")
                    relative = relative_parts + (name,)
                    if len(relative) > MAX_PATH_DEPTH:
                        raise TransferManifestError("recovery package path is too deep")
                    relative_path = PurePosixPath(*relative).as_posix()
                    try:
                        info = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
                    except OSError as error:
                        raise TransferManifestError("recovery package entry could not be inspected") from error
                    if stat.S_ISDIR(info.st_mode):
                        checked_directory(info)
                        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
                        try:
                            child_fd = os.open(name, flags, dir_fd=directory_fd)
                        except OSError as error:
                            raise TransferManifestError("recovery package directory changed while opening") from error
                        try:
                            opened_info = os.fstat(child_fd)
                            checked_directory(opened_info)
                            if (opened_info.st_dev, opened_info.st_ino) != (info.st_dev, info.st_ino):
                                raise TransferManifestError("recovery package directory changed while opening")
                            visit(child_fd, relative)
                        finally:
                            os.close(child_fd)
                        continue
                    checked_file(info)
                    if info.st_size < 0 or info.st_size > max_total_bytes:
                        raise TransferManifestError("recovery package exceeds the byte limit")
                    total_bytes += info.st_size
                    if total_bytes > max_total_bytes:
                        raise TransferManifestError("recovery package exceeds the byte limit")
                    size, digest = hash_file_at(directory_fd, name, info)
                    entries.append({"path": relative_path, "size_bytes": size, "sha256": digest})
                    if len(entries) > MAX_FILE_COUNT:
                        raise TransferManifestError("recovery package contains too many files")
        except OSError as error:
            raise TransferManifestError("recovery package directory could not be read") from error

    visit(root_fd, ())
    entries.sort(key=lambda entry: entry["path"])
    return entries, total_bytes


def manifest_digest_at(root_fd):
    flags = (
        os.O_RDONLY
        | os.O_NONBLOCK
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )
    try:
        info = os.stat(MANIFEST_NAME, dir_fd=root_fd, follow_symlinks=False)
        checked_file(info)
        if info.st_size > MAX_MANIFEST_BYTES:
            raise TransferManifestError("transfer manifest is too large")
        descriptor = os.open(MANIFEST_NAME, flags, dir_fd=root_fd)
        with os.fdopen(descriptor, "rb", buffering=0, closefd=True) as source:
            before = os.fstat(source.fileno())
            checked_file(before)
            if (
                (before.st_dev, before.st_ino, before.st_size)
                != (info.st_dev, info.st_ino, info.st_size)
            ):
                raise TransferManifestError("transfer manifest changed while being opened")
            raw = bytearray()
            while True:
                remaining = before.st_size - len(raw)
                chunk = source.read(min(64 * 1024, remaining + 1))
                if not chunk:
                    break
                raw.extend(chunk)
                if len(raw) > before.st_size or len(raw) > MAX_MANIFEST_BYTES:
                    raise TransferManifestError("transfer manifest grew while being read")
            after = os.fstat(source.fileno())
    except OSError as error:
        raise TransferManifestError("transfer manifest is unavailable or unsafe") from error
    if (
        len(raw) > MAX_MANIFEST_BYTES
        or (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns)
        != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns)
        or len(raw) != before.st_size
    ):
        raise TransferManifestError("transfer manifest changed while being read")
    raw = bytes(raw)
    return raw, hashlib.sha256(raw).hexdigest()


def write_manifest(root_fd, content):
    try:
        existing = os.stat(MANIFEST_NAME, dir_fd=root_fd, follow_symlinks=False)
    except FileNotFoundError:
        existing = None
    except OSError as error:
        raise TransferManifestError("existing transfer manifest could not be inspected") from error
    if existing is not None:
        checked_file(existing)

    temporary = TEMP_PREFIX + secrets.token_hex(12)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    descriptor = None
    try:
        descriptor = os.open(temporary, flags, 0o600, dir_fd=root_fd)
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "wb", closefd=True) as destination:
            descriptor = None
            destination.write(content)
            destination.flush()
            os.fsync(destination.fileno())
        os.replace(temporary, MANIFEST_NAME, src_dir_fd=root_fd, dst_dir_fd=root_fd)
        os.fsync(root_fd)
    except OSError as error:
        if descriptor is not None:
            os.close(descriptor)
        try:
            os.unlink(temporary, dir_fd=root_fd)
        except FileNotFoundError:
            pass
        raise TransferManifestError("transfer manifest could not be published safely") from error


def create_manifest(root, identity, max_total_bytes=MAX_TOTAL_BYTES):
    validate_identity(identity)
    if not 0 < max_total_bytes <= MAX_TOTAL_BYTES:
        raise TransferManifestError("byte limit must be within the supported maximum")
    root_fd = checked_root(root, write=True)
    try:
        files, total = collect_files(root_fd, max_total_bytes)
        payload = {"schema_version": 1, "identity": identity, "files": files, "total_bytes": total}
        content = canonical_json(payload)
        if len(content) > MAX_MANIFEST_BYTES:
            raise TransferManifestError("transfer manifest is too large")
        write_manifest(root_fd, content)
        return hashlib.sha256(content).hexdigest(), len(files), total
    finally:
        os.close(root_fd)


def validate_manifest_payload(payload, identity):
    if not isinstance(payload, dict) or set(payload) != {"schema_version", "identity", "files", "total_bytes"}:
        raise TransferManifestError("transfer manifest schema is invalid")
    if type(payload["schema_version"]) is not int or payload["schema_version"] != 1:
        raise TransferManifestError("unsupported transfer manifest version")
    if payload["identity"] != identity:
        raise TransferManifestError("transfer manifest experiment identity mismatch")
    if not isinstance(payload["files"], list) or type(payload["total_bytes"]) is not int:
        raise TransferManifestError("transfer manifest inventory is invalid")
    previous = None
    total = 0
    for entry in payload["files"]:
        if not isinstance(entry, dict) or set(entry) != {"path", "size_bytes", "sha256"}:
            raise TransferManifestError("transfer manifest file entry is invalid")
        path = entry["path"]
        size = entry["size_bytes"]
        digest = entry["sha256"]
        if not isinstance(path, str) or type(size) is not int or size < 0:
            raise TransferManifestError("transfer manifest file entry is invalid")
        pure_path = PurePosixPath(path)
        if pure_path.is_absolute() or pure_path.as_posix() != path or len(pure_path.parts) > MAX_PATH_DEPTH:
            raise TransferManifestError("transfer manifest contains an invalid path")
        for component in pure_path.parts:
            validate_component(component)
        if path == MANIFEST_NAME or any(
            part.startswith(".") or part in {"process.pid", "stop.request"}
            for part in pure_path.parts
        ):
            raise TransferManifestError("transfer manifest contains forbidden process state")
        if previous is not None and path <= previous:
            raise TransferManifestError("transfer manifest file list is not uniquely sorted")
        if not isinstance(digest, str) or not HEX_64.fullmatch(digest):
            raise TransferManifestError("transfer manifest digest is invalid")
        previous = path
        total += size
    if total != payload["total_bytes"] or total > MAX_TOTAL_BYTES or len(payload["files"]) > MAX_FILE_COUNT:
        raise TransferManifestError("transfer manifest totals are invalid")


def verify_manifest(root, expected_manifest_sha256, identity, max_total_bytes=MAX_TOTAL_BYTES):
    validate_identity(identity)
    if not isinstance(expected_manifest_sha256, str) or not HEX_64.fullmatch(expected_manifest_sha256):
        raise TransferManifestError("expected manifest SHA-256 is invalid")
    if not 0 < max_total_bytes <= MAX_TOTAL_BYTES:
        raise TransferManifestError("byte limit must be within the supported maximum")
    root_fd = checked_root(root)
    try:
        raw, observed_sha = manifest_digest_at(root_fd)
        if not hmac.compare_digest(observed_sha, expected_manifest_sha256):
            raise TransferManifestError("transfer manifest SHA-256 mismatch")
        try:
            payload = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise TransferManifestError("transfer manifest JSON is invalid") from error
        if canonical_json(payload) != raw:
            raise TransferManifestError("transfer manifest is not canonical JSON")
        validate_manifest_payload(payload, identity)
        files, total = collect_files(root_fd, max_total_bytes)
        if files != payload["files"] or total != payload["total_bytes"]:
            raise TransferManifestError("recovery package inventory or file digest mismatch")
        return observed_sha, len(files), total
    finally:
        os.close(root_fd)


def add_identity_arguments(parser):
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--source-sha", required=True)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--dataset-id", required=True)
    parser.add_argument("--tokenizer-sha256", required=True)


def identity_from_arguments(args):
    return validate_identity({
        "experiment_id": args.experiment_id,
        "source_sha": args.source_sha,
        "config_sha256": args.config_sha256,
        "dataset_id": args.dataset_id,
        "tokenizer_sha256": args.tokenizer_sha256,
    })


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("create", help="write a local integrity manifest")
    create.add_argument("root", type=Path)
    create.add_argument("--max-total-bytes", type=int, default=MAX_TOTAL_BYTES)
    add_identity_arguments(create)
    verify = commands.add_parser("verify", help="verify a local package against its pinned manifest digest")
    verify.add_argument("root", type=Path)
    verify.add_argument("--manifest-sha256", required=True)
    verify.add_argument("--max-total-bytes", type=int, default=MAX_TOTAL_BYTES)
    add_identity_arguments(verify)
    args = parser.parse_args(argv)
    try:
        identity = identity_from_arguments(args)
        if args.command == "create":
            digest, count, total = create_manifest(args.root, identity, args.max_total_bytes)
        else:
            digest, count, total = verify_manifest(
                args.root, args.manifest_sha256, identity, args.max_total_bytes
            )
    except TransferManifestError as error:
        print(f"checkpoint transfer manifest: {error}", file=sys.stderr)
        return 2
    print(f"MANIFEST_SHA256 {digest}")
    print(f"FILES {count}")
    print(f"TOTAL_BYTES {total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
