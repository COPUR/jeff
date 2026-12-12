"""Verify uv.lock pins patched versions for Dependabot-flagged dependencies (PLT-143)."""

import tomllib
from pathlib import Path

import pytest

LOCKFILE = Path(__file__).resolve().parent.parent / "uv.lock"

MIN_PATCHED_VERSIONS: dict[str, tuple[int, ...]] = {
    "filelock": (4, 3, 0),
    "pillow": (13, 0, 0),
    "aiohttp": (3, 14, 4),
    "certifi": (2026, 10, 18),
    "multidict": (6, 9, 1),
    "setuptools": (84, 1, 0),
}


def _parse_version(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split("."))


def _locked_versions() -> dict[str, str]:
    data = tomllib.loads(LOCKFILE.read_text(encoding="utf-8"))
    return {
        pkg["name"].lower(): pkg["version"]
        for pkg in data["package"]
        if pkg["name"].lower() in MIN_PATCHED_VERSIONS
    }


@pytest.mark.parametrize(("package", "min_version"), list(MIN_PATCHED_VERSIONS.items()))
def test_uv_lock_meets_minimum_patched_version(package: str, min_version: tuple[int, ...]) -> None:
    """Every security-sensitive transitive dependency in uv.lock must meet its patched floor."""
    locked = _locked_versions()
    assert package in locked, f"{package} missing from uv.lock"
    actual = _parse_version(locked[package])
    assert actual >= min_version, f"{package}=={locked[package]} is below patched floor {min_version}"
