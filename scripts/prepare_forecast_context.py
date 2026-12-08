"""Isolated CI context creation; release mode retains WP-04.3C.3 exact byte pins."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath, PureWindowsPath
import stat

SOURCE_HASHES = {'forecast_api/__init__.py': 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855', 'forecast_api/main.py': '7a93aab6c90b9dd3b339426fe1ad603901302c3249f8b5f51de2c4f36c20f147', 'forecast_api/schemas.py': '8f255af49c650b14144f6c8623fe1285be082ded821d480bd3003934b3e1343e', 'grid_demand/__init__.py': '767cc6cfbda34835264e24001a819696b1cb6ad6f257ad66ed2cb0fa0187d06c', 'grid_demand/forecast_contract.py': 'b3e5bdd4ae2c63db70080450e1041b152c9b5b80c36d804859458f12d420589b', 'grid_demand/forecasting_core.py': '603a217c252b535fb7fefd852ea4b8638b3c010f76752e6ad56162e04eced267', 'grid_demand/serving_contract.py': '8b9f61b375bb68de8526547e7cec4fdb4e85cde49364fd20ed78e8f1e5ba8c5c', 'grid_demand/serving_features.py': 'f0b28c2e485571c053fda1bdfd05a0d213ecc8adbd40fe8ddb657d0ac0ac279a', 'grid_demand/serving_predictor.py': '1b8c7d3543e155696d6ae6e1e9916bdb7ae810a1e68a6300d4ef69b09fe4be54'}
CONFIG_HASHES = {'Dockerfile.forecast': 'de23e64fd3ff798b5e1e2ece79910686c15cc84ddbeb3712b81f9d46a368c549', 'Dockerfile.forecast.dockerignore': 'b2f23ec8750cf3b257c04be215b436a336f20428898b3498f6b349b53ae2e6b7', 'requirements-serving.txt': '03f057a4a966e94dddd1edae51fb972f7071ce7bd1032967251237902f5ed2b1'}


def need(ok, message):
    if not ok:
        raise RuntimeError(message)


def safe(path, directory=False):
    need(path.is_absolute() and ".." not in path.parts, "Expected absolute non-traversing path")
    for part in reversed((path, *path.parents)):
        info = part.lstat()
        need(not stat.S_ISLNK(info.st_mode) and not
             (getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)),
             f"Linked/reparse path prohibited: {part}")
        expected = stat.S_ISDIR if directory or part != path else stat.S_ISREG
        need(expected(info.st_mode), f"Unexpected path type: {part}")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read_plain(path):
    safe(path)
    with path.open("rb") as f:
        raw = f.read(1_000_001)
    need(len(raw) <= 1_000_000, "Source exceeds size bound")
    return raw


def inventory(root):
    safe(root, directory=True)
    files = set()
    for path in root.rglob("*"):
        info = path.lstat()
        if stat.S_ISDIR(info.st_mode):
            safe(path, directory=True)
        else:
            safe(path)
            files.add(path.relative_to(root).as_posix())
    return files


def copy_allowlist(repo, destination, names, expected=None):
    safe(repo, directory=True)
    safe(destination.parent, directory=True)
    need(destination.is_absolute() and ".." not in destination.parts, "Invalid destination")
    need(not destination.is_relative_to(repo) and not repo.is_relative_to(destination),
         "Destination must be outside repository")
    need(len(names) == len(set(names)), "Duplicate allowlist entry")
    for name in names:
        p = PurePosixPath(name)
        need(bool(p.parts) and not p.anchor and not PureWindowsPath(name).anchor
             and ".." not in p.parts and "\\" not in name and ":" not in name
             and p.as_posix() == name,
             "Invalid allowlist path")
    try:
        destination.lstat()
    except FileNotFoundError:
        pass
    else:
        raise RuntimeError("Destination already exists")
    payload = {name: read_plain(repo / name) for name in names}
    hashes = {name: sha(raw) for name, raw in payload.items()}
    if expected is not None:
        need(hashes == expected, "Release fingerprint mismatch")
    destination.mkdir(exist_ok=False)
    for name, raw in sorted(payload.items()):
        path = destination / name
        path.parent.mkdir(parents=True, exist_ok=True)
        safe(path.parent, directory=True)
        with path.open("xb") as f:
            f.write(raw)
    need(inventory(destination) == set(names), "Context inventory mismatch")
    for name, digest in hashes.items():
        need(sha(read_plain(destination / name)) == digest, "Copy fingerprint mismatch")
        need(sha(read_plain(repo / name)) == digest, "Source changed during preparation")
    return hashes


def prepare(repo, destination, mode="release"):
    need(mode in {"ci", "release"}, "Unknown verification mode")
    expected = SOURCE_HASHES | CONFIG_HASHES
    return copy_allowlist(repo, destination, tuple(expected), expected if mode == "release" else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--context", type=Path, required=True)
    parser.add_argument("--mode", choices=("ci", "release"), default="release")
    args = parser.parse_args()
    result = prepare(args.repo, args.context, args.mode)
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
