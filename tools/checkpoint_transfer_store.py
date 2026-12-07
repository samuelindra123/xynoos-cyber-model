"""Publish and restore bounded checkpoint packages through a private POSIX store.

The store must be an owner-controlled mode-0700 directory on a filesystem that
supports advisory locks, fsync, and atomic same-filesystem directory rename.
This module does not configure mounts, access credentials, or contact a remote
provider. A remote provider adapter must satisfy those filesystem semantics
and be separately qualified before use.
"""

import argparse
import fcntl
import hashlib
import hmac
import json
import os
from pathlib import Path, PurePosixPath
import secrets
import stat
import sys

try:
    from tools.checkpoint_transfer_manifest import (
        MANIFEST_NAME,
        TEMP_PREFIX as MANIFEST_TEMP_PREFIX,
        TransferManifestError,
        canonical_json,
        checked_directory,
        checked_file,
        checked_root,
        HEX_64,
        identity_from_arguments,
        manifest_digest_at,
        validate_component,
        validate_identity,
        validate_manifest_payload,
        verify_manifest,
        write_manifest,
    )
except ModuleNotFoundError:  # Direct execution places tools/ rather than the repository root on sys.path.
    from checkpoint_transfer_manifest import (
        MANIFEST_NAME,
        TEMP_PREFIX as MANIFEST_TEMP_PREFIX,
        TransferManifestError,
        canonical_json,
        checked_directory,
        checked_file,
        checked_root,
        HEX_64,
        identity_from_arguments,
        manifest_digest_at,
        validate_component,
        validate_identity,
        validate_manifest_payload,
        verify_manifest,
        write_manifest,
    )

STORE_LOCK_NAME = ".xy-transfer-store.lock"
COPY_TEMP_PREFIX = ".xy-transfer-copy-tmp-"
RESTORE_STAGE_PREFIX = ".xy-transfer-restore-"
PUBLISH_STAGE_PREFIX = ".xy-transfer-publish-"
COPY_CHUNK_BYTES = 1024 * 1024


def object_key(identity, manifest_sha256):
    validate_identity(identity)
    if not isinstance(manifest_sha256, str) or not HEX_64.fullmatch(manifest_sha256):
        raise TransferManifestError("manifest SHA-256 is invalid")
    return f"{identity['experiment_id']}--{manifest_sha256}"


def _open_store(root):
    root = Path(root)
    root_fd = checked_root(root, write=True)
    try:
        root = root.resolve(strict=True)
    except (OSError, RuntimeError) as error:
        os.close(root_fd)
        raise TransferManifestError("private transfer store path could not be resolved safely") from error
    flags = os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
    lock_fd = None
    try:
        lock_fd = os.open(STORE_LOCK_NAME, flags, 0o600, dir_fd=root_fd)
        lock_info = os.fstat(lock_fd)
        checked_file(lock_info)
        if lock_info.st_size != 0:
            raise TransferManifestError("private transfer store lock file is invalid")
        os.fchmod(lock_fd, 0o600)
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
    except OSError as error:
        if lock_fd is not None:
            os.close(lock_fd)
        os.close(root_fd)
        raise TransferManifestError("private transfer store lock could not be acquired") from error
    except TransferManifestError:
        if lock_fd is not None:
            os.close(lock_fd)
        os.close(root_fd)
        raise
    return root, root_fd, lock_fd


def _close_store(root_fd, lock_fd):
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
    finally:
        os.close(lock_fd)
        os.close(root_fd)


def _open_directory(parent_fd, name):
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
    try:
        descriptor = os.open(name, flags, dir_fd=parent_fd)
        checked_directory(os.fstat(descriptor))
        return descriptor
    except OSError as error:
        raise TransferManifestError("checkpoint package directory is unavailable or unsafe") from error


def _ensure_directory(parent_fd, name):
    try:
        os.mkdir(name, 0o700, dir_fd=parent_fd)
    except FileExistsError:
        pass
    try:
        descriptor = _open_directory(parent_fd, name)
        try:
            os.fsync(parent_fd)
            return descriptor
        except OSError:
            os.close(descriptor)
            raise
    except OSError as error:
        raise TransferManifestError("checkpoint staging directory could not be created") from error


def _open_relative_directory(root_fd, parts):
    current = os.dup(root_fd)
    try:
        for part in parts:
            child = _open_directory(current, part)
            os.close(current)
            current = child
        return current
    except BaseException:
        os.close(current)
        raise


def _ensure_relative_directory(root_fd, parts):
    current = os.dup(root_fd)
    try:
        for part in parts:
            child = _ensure_directory(current, part)
            os.close(current)
            current = child
        return current
    except BaseException:
        os.close(current)
        raise


def _remove_stale_temporary_files(root_fd):
    """Remove only this tool's bounded-copy temporary files after a restart."""

    removed = False
    with os.scandir(root_fd) as entries:
        for entry in entries:
            name = entry.name
            if name in {".", ".."} or "/" in name or "\\" in name:
                raise TransferManifestError("checkpoint staging contains an invalid entry")
            try:
                info = os.stat(name, dir_fd=root_fd, follow_symlinks=False)
            except OSError as error:
                raise TransferManifestError("checkpoint staging changed during inspection") from error
            if stat.S_ISDIR(info.st_mode):
                directory_fd = _open_directory(root_fd, name)
                try:
                    removed = _remove_stale_temporary_files(directory_fd) or removed
                finally:
                    os.close(directory_fd)
            elif name.startswith((COPY_TEMP_PREFIX, MANIFEST_TEMP_PREFIX)):
                checked_file(info)
                try:
                    os.unlink(name, dir_fd=root_fd)
                except OSError as error:
                    raise TransferManifestError("stale transfer scratch file could not be removed") from error
                removed = True
            else:
                if not stat.S_ISREG(info.st_mode):
                    raise TransferManifestError("checkpoint staging contains a special file")
                checked_file(info)
    if removed:
        os.fsync(root_fd)
    return removed


def _hash_existing_file(parent_fd, name, expected_size):
    try:
        info = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    except FileNotFoundError:
        return None
    except OSError as error:
        raise TransferManifestError("checkpoint staging entry could not be inspected") from error
    checked_file(info)
    if info.st_size != expected_size:
        raise TransferManifestError("existing staged checkpoint file has the wrong size")
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0)
    try:
        descriptor = os.open(name, flags, dir_fd=parent_fd)
        with os.fdopen(descriptor, "rb", buffering=0, closefd=True) as source:
            before = os.fstat(source.fileno())
            checked_file(before)
            if (before.st_dev, before.st_ino, before.st_size) != (info.st_dev, info.st_ino, info.st_size):
                raise TransferManifestError("checkpoint staging changed while being inspected")
            digest = hashlib.sha256()
            size = 0
            while size <= expected_size:
                chunk = source.read(min(COPY_CHUNK_BYTES, expected_size - size + 1))
                if not chunk:
                    break
                size += len(chunk)
                if size > expected_size:
                    raise TransferManifestError("existing staged checkpoint file grew during inspection")
                digest.update(chunk)
            after = os.fstat(source.fileno())
    except OSError as error:
        raise TransferManifestError("checkpoint staging file could not be read safely") from error
    if (
        (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns)
        != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns)
        or size != expected_size
    ):
        raise TransferManifestError("checkpoint staging changed while being inspected")
    return digest.hexdigest()


def _write_all(descriptor, data):
    view = memoryview(data)
    while view:
        written = os.write(descriptor, view)
        if written <= 0:
            raise OSError("short checkpoint write")
        view = view[written:]


def _copy_expected_file(source_root_fd, destination_root_fd, entry):
    relative = PurePosixPath(entry["path"])
    parts = relative.parts
    source_parent = _open_relative_directory(source_root_fd, parts[:-1])
    try:
        destination_parent = _ensure_relative_directory(destination_root_fd, parts[:-1])
    except BaseException:
        os.close(source_parent)
        raise
    source_fd = None
    temporary = COPY_TEMP_PREFIX + secrets.token_hex(12)
    destination_fd = None
    temporary_created = False
    try:
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0)
        source_fd = os.open(parts[-1], flags, dir_fd=source_parent)
        source_before = os.fstat(source_fd)
        checked_file(source_before)
        if source_before.st_size != entry["size_bytes"]:
            raise TransferManifestError("source checkpoint file size differs from its manifest")

        existing_digest = _hash_existing_file(destination_parent, parts[-1], entry["size_bytes"])
        if existing_digest == entry["sha256"]:
            return
        if existing_digest is not None:
            raise TransferManifestError("existing staged checkpoint file differs from its immutable manifest")

        destination_flags = (
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
        )
        destination_fd = os.open(temporary, destination_flags, 0o600, dir_fd=destination_parent)
        temporary_created = True
        digest = hashlib.sha256()
        size = 0
        while size <= entry["size_bytes"]:
            chunk = os.read(source_fd, min(COPY_CHUNK_BYTES, entry["size_bytes"] - size + 1))
            if not chunk:
                break
            size += len(chunk)
            if size > entry["size_bytes"]:
                raise TransferManifestError("source checkpoint file grew during transfer")
            digest.update(chunk)
            _write_all(destination_fd, chunk)
        source_after = os.fstat(source_fd)
        if (
            (source_before.st_dev, source_before.st_ino, source_before.st_size, source_before.st_mtime_ns, source_before.st_ctime_ns)
            != (source_after.st_dev, source_after.st_ino, source_after.st_size, source_after.st_mtime_ns, source_after.st_ctime_ns)
            or size != entry["size_bytes"]
            or digest.hexdigest() != entry["sha256"]
        ):
            raise TransferManifestError("source checkpoint file changed or failed SHA-256 verification")
        os.fchmod(destination_fd, 0o600)
        os.fsync(destination_fd)
        os.close(destination_fd)
        destination_fd = None
        try:
            current = os.stat(parts[-1], dir_fd=destination_parent, follow_symlinks=False)
        except FileNotFoundError:
            current = None
        if current is not None:
            checked_file(current)
        os.replace(temporary, parts[-1], src_dir_fd=destination_parent, dst_dir_fd=destination_parent)
        os.fsync(destination_parent)
    except OSError as error:
        raise TransferManifestError("checkpoint file transfer failed safely") from error
    finally:
        if destination_fd is not None:
            os.close(destination_fd)
        if source_fd is not None:
            os.close(source_fd)
        if temporary_created:
            try:
                os.unlink(temporary, dir_fd=destination_parent)
            except (FileNotFoundError, OSError):
                pass
        os.close(source_parent)
        os.close(destination_parent)


def _copy_package(source_root, destination_stage, manifest_sha256, identity):
    verify_manifest(source_root, manifest_sha256, identity)
    source_root_fd = checked_root(source_root)
    destination_root_fd = checked_root(destination_stage, write=True)
    try:
        manifest_raw, observed_digest = manifest_digest_at(source_root_fd)
        if not hmac.compare_digest(observed_digest, manifest_sha256):
            raise TransferManifestError("source transfer manifest changed before copy")
        payload = json.loads(manifest_raw)
        if canonical_json(payload) != manifest_raw:
            raise TransferManifestError("source transfer manifest is not canonical JSON")
        validate_manifest_payload(payload, identity)
        _remove_stale_temporary_files(destination_root_fd)
        for entry in payload["files"]:
            _copy_expected_file(source_root_fd, destination_root_fd, entry)
        try:
            os.stat(MANIFEST_NAME, dir_fd=destination_root_fd, follow_symlinks=False)
            manifest_exists = True
        except FileNotFoundError:
            manifest_exists = False
        except OSError as error:
            raise TransferManifestError("staged transfer manifest could not be inspected") from error
        if manifest_exists:
            existing_raw, existing_digest = manifest_digest_at(destination_root_fd)
            if existing_digest != manifest_sha256 or existing_raw != manifest_raw:
                raise TransferManifestError("staged transfer manifest conflicts with the immutable identity")
        else:
            write_manifest(destination_root_fd, manifest_raw)
    finally:
        os.close(destination_root_fd)
        os.close(source_root_fd)
    return verify_manifest(destination_stage, manifest_sha256, identity)


def _existing_object(path, manifest_sha256, identity):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    except OSError as error:
        raise TransferManifestError("existing immutable checkpoint object could not be inspected") from error
    if not stat.S_ISDIR(info.st_mode) or stat.S_ISLNK(info.st_mode):
        raise TransferManifestError("immutable checkpoint object name is already occupied")
    return verify_manifest(path, manifest_sha256, identity)


def _remove_tree_at(parent_fd, name):
    directory_fd = _open_directory(parent_fd, name)
    try:
        with os.scandir(directory_fd) as entries:
            for entry in entries:
                child = entry.name
                try:
                    info = os.stat(child, dir_fd=directory_fd, follow_symlinks=False)
                except OSError as error:
                    raise TransferManifestError("checkpoint cleanup entry changed during inspection") from error
                if stat.S_ISDIR(info.st_mode):
                    _remove_tree_at(directory_fd, child)
                elif stat.S_ISREG(info.st_mode):
                    checked_file(info)
                    try:
                        os.unlink(child, dir_fd=directory_fd)
                    except OSError as error:
                        raise TransferManifestError("checkpoint cleanup file could not be removed") from error
                else:
                    raise TransferManifestError("checkpoint cleanup encountered an unsafe file type")
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)
    try:
        os.rmdir(name, dir_fd=parent_fd)
        os.fsync(parent_fd)
    except OSError as error:
        raise TransferManifestError("verified checkpoint object could not be removed") from error


def publish(source_root, store_root, manifest_sha256, identity):
    identity = validate_identity(identity)
    verify_manifest(source_root, manifest_sha256, identity)
    store_root, store_fd, lock_fd = _open_store(store_root)
    key = object_key(identity, manifest_sha256)
    final_name = key
    stage_name = PUBLISH_STAGE_PREFIX + key
    final_path = store_root / final_name
    stage_path = store_root / stage_name
    try:
        existing = _existing_object(final_path, manifest_sha256, identity)
        if existing is not None:
            return key, existing
        stage_fd = _ensure_directory(store_fd, stage_name)
        os.close(stage_fd)
        copied = _copy_package(source_root, stage_path, manifest_sha256, identity)
        if _existing_object(final_path, manifest_sha256, identity) is not None:
            return key, copied
        try:
            os.rename(stage_name, final_name, src_dir_fd=store_fd, dst_dir_fd=store_fd)
            os.fsync(store_fd)
        except OSError as error:
            raise TransferManifestError("verified staging object could not be immutably published") from error
        return key, verify_manifest(final_path, manifest_sha256, identity)
    finally:
        _close_store(store_fd, lock_fd)


def restore(store_root, destination, manifest_sha256, identity):
    identity = validate_identity(identity)
    key = object_key(identity, manifest_sha256)
    destination = Path(destination)
    if not destination.is_absolute() or destination.name in {"", ".", ".."}:
        raise TransferManifestError("restore destination must be a new absolute directory path")
    validate_component(destination.name)
    parent_fd = checked_root(destination.parent, write=True)
    try:
        parent = destination.parent.resolve(strict=True)
    except (OSError, RuntimeError) as error:
        os.close(parent_fd)
        raise TransferManifestError("restore parent path could not be resolved safely") from error
    destination = parent / destination.name
    store_fd = None
    lock_fd = None
    try:
        store_root, store_fd, lock_fd = _open_store(store_root)
        source_root = store_root / key
        verify_manifest(source_root, manifest_sha256, identity)
        existing = _existing_object(destination, manifest_sha256, identity)
        if existing is not None:
            return key, existing
        stage_name = RESTORE_STAGE_PREFIX + key
        stage_path = parent / stage_name
        stage_fd = _ensure_directory(parent_fd, stage_name)
        os.close(stage_fd)
        copied = _copy_package(source_root, stage_path, manifest_sha256, identity)
        if _existing_object(destination, manifest_sha256, identity) is not None:
            return key, copied
        try:
            os.rename(stage_name, destination.name, src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
            os.fsync(parent_fd)
        except OSError as error:
            raise TransferManifestError("verified restore staging directory could not be published") from error
        return key, verify_manifest(destination, manifest_sha256, identity)
    finally:
        os.close(parent_fd)
        if store_fd is not None and lock_fd is not None:
            _close_store(store_fd, lock_fd)


def delete_published(store_root, supplied_object_key, manifest_sha256, identity, *, approve_cleanup):
    identity = validate_identity(identity)
    expected_key = object_key(identity, manifest_sha256)
    if approve_cleanup is not True:
        raise TransferManifestError("cleanup requires --approve-cleanup")
    if supplied_object_key != expected_key:
        raise TransferManifestError("cleanup object key does not match the immutable experiment identity")
    store_root, store_fd, lock_fd = _open_store(store_root)
    object_path = store_root / expected_key
    try:
        verify_manifest(object_path, manifest_sha256, identity)
        _remove_tree_at(store_fd, expected_key)
        return expected_key
    finally:
        _close_store(store_fd, lock_fd)


def add_identity_arguments(parser):
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--source-sha", required=True)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--dataset-id", required=True)
    parser.add_argument("--tokenizer-sha256", required=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    publish_parser = commands.add_parser("publish", help="verify and publish into a private POSIX store")
    publish_parser.add_argument("source_root", type=Path)
    publish_parser.add_argument("store_root", type=Path)
    publish_parser.add_argument("--manifest-sha256", required=True)
    add_identity_arguments(publish_parser)
    restore_parser = commands.add_parser("restore", help="restore a verified immutable object into a new directory")
    restore_parser.add_argument("store_root", type=Path)
    restore_parser.add_argument("destination", type=Path)
    restore_parser.add_argument("--manifest-sha256", required=True)
    add_identity_arguments(restore_parser)
    delete_parser = commands.add_parser("delete", help="delete one verified object after explicit cleanup approval")
    delete_parser.add_argument("store_root", type=Path)
    delete_parser.add_argument("--object-key", required=True)
    delete_parser.add_argument("--manifest-sha256", required=True)
    delete_parser.add_argument("--approve-cleanup", action="store_true")
    add_identity_arguments(delete_parser)
    args = parser.parse_args(argv)
    try:
        identity = identity_from_arguments(args)
        if args.command == "publish":
            key, (digest, count, total) = publish(
                args.source_root, args.store_root, args.manifest_sha256, identity
            )
        elif args.command == "restore":
            key, (digest, count, total) = restore(
                args.store_root, args.destination, args.manifest_sha256, identity
            )
        else:
            key = delete_published(
                args.store_root,
                args.object_key,
                args.manifest_sha256,
                identity,
                approve_cleanup=args.approve_cleanup,
            )
            digest, count, total = args.manifest_sha256, 0, 0
    except (OSError, TransferManifestError, json.JSONDecodeError) as error:
        print(f"checkpoint transfer store: {error}", file=sys.stderr)
        return 2
    print(f"OBJECT_KEY {key}")
    print(f"MANIFEST_SHA256 {digest}")
    print(f"FILES {count}")
    print(f"TOTAL_BYTES {total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
