"""The Docker image's library list (requirements-serving.txt) must not drift from
requirements.txt: the image would then run other versions than the tests and the results."""

from inspection.config import project_path


def _pins(name: str) -> dict[str, str]:
    """{package: version} for every `package==version` line of a requirements file."""
    pins = {}
    for line in project_path(name).read_text(encoding="utf-8").splitlines():
        requirement = line.split("#")[0].strip()
        if requirement:
            package, version = requirement.split("==")
            pins[package.lower()] = version
    return pins


def test_serving_requirements_use_the_same_versions() -> None:
    serving, full = _pins("requirements-serving.txt"), _pins("requirements.txt")
    assert serving, "requirements-serving.txt is empty"
    assert {package: full.get(package) for package in serving} == serving
