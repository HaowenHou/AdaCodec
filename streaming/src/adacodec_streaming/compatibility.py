"""Keep the supported serving runtime explicit instead of guessing internal API compatibility."""
from importlib import metadata
from packaging.version import InvalidVersion, Version

REFERENCE_VERSIONS = {"vllm": "0.22.0", "torch": "2.11.0", "transformers": "5.12.1"}


def installed_versions():
    result = {}
    for name in (*REFERENCE_VERSIONS, "fastapi", "uvicorn", "adacodec-me"):
        try:
            result[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            result[name] = None
    return result


def matches_version(value, expected):
    if value is None:
        return False
    try:
        parsed = Version(value)
    except InvalidVersion:
        return False
    return parsed.base_version == expected and not parsed.is_prerelease and parsed.post is None


def require_vllm_version(version=None):
    current = installed_versions()["vllm"] if version is None else version
    if not matches_version(current, REFERENCE_VERSIONS["vllm"]):
        raise RuntimeError(f"AdaCodec requires vLLM 0.22.0 (local wheel tags are allowed); found {current!r}")
    return current


def require_serving_runtime():
    versions = installed_versions()
    errors = [f"{name}: expected {expected}, found {versions[name]!r}"
              for name, expected in REFERENCE_VERSIONS.items()
              if not matches_version(versions[name], expected)]
    if errors:
        raise RuntimeError("Unsupported serving runtime. Install the pinned serve extra. " + "; ".join(errors))
    return versions
