"""Shared file-identity, digest, and worker utilities for frozen-history panels.

Only small manifest metadata is digested. Model and logit payloads use explicit
extents and run-scoped stat identities. The legacy v1 single-prompt KLD canary
has been retired in favor of multi-prompt frozen-history PyTorch/HF KLD panels.
"""
from pathlib import Path, PurePosixPath
import hashlib
import json
import os

ROOT = Path(__file__).resolve().parents[2]


def require(value, message):
    """Reject missing or incompatible evidence without substituting a baseline."""
    if not value:
        raise ValueError(message)


def identity(path):
    """Pin an immutable input's physical metadata without reading its payload."""
    p = Path(path).resolve(strict=True)
    s = p.stat()
    return (str(p), s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)


def require_reference_file_identity(original, actual):
    """Compare persistent file metadata while treating Linux device numbers as run-local.

    A reboot can renumber the same filesystem's st_dev. Path, inode, extent and
    nanosecond modification/change times must still match the frozen reference.
    Callers retain the complete current identity, including device, for strict
    before/after checks within each execution. No model payload is read or hashed.
    """
    fields = {'path', 'device', 'inode', 'bytes', 'mtime_ns', 'ctime_ns'}
    require(type(original) is dict and type(actual) is dict and
            set(original) == fields and set(actual) == fields and
            type(original['path']) is str and type(actual['path']) is str and
            all(type(record[key]) is int for record in (original, actual) for key in fields - {'path'}) and
            original['device'] >= 0 and actual['device'] >= 0 and
            all(original[key] == actual[key] for key in fields - {'device'}),
            'Original source no longer matches reference-issued metadata identity')


def metadata_digest(value):
    """Authenticate small reviewed metadata documents, never model/cache bytes."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def relative_file(root, name):
    """Reject traversal, absolute spellings, aliases and symlink escapes."""
    require(type(name) is str and name and '\\' not in name, 'Invalid corpus path')
    path = PurePosixPath(name)
    require(not path.is_absolute() and '..' not in path.parts and path.as_posix() == name, 'Invalid corpus path')
    result = (root / name).resolve(strict=True)
    require(result.is_relative_to(root.resolve(strict=True)) and result.is_file(), 'Corpus payload escapes its root')
    return result


def unchanged(inputs):
    """Reject replacement/mutation throughout a model or scoring lifetime."""
    require(all(identity(path) == expected for path, expected in inputs.items()), 'Panel input changed during execution')


def physical_workers():
    """Use physical cores in this affinity, excluding duplicate SMT siblings."""
    cores = set()
    for cpu in os.sched_getaffinity(0):
        root = Path('/sys/devices/system/cpu') / f'cpu{cpu}' / 'topology'
        # Thread-sibling sets identify cores; hybrid hosts (GB10) repeat core_id across clusters.
        cores.add(((root / 'physical_package_id').read_text().strip(), (root / 'thread_siblings_list').read_text().strip()))
    require(cores, 'No physical worker cores')
    return len(cores)
