"""Public release evidence must identify exactly the image that passed testing."""

import importlib.util
import json
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("release", ROOT / "scripts/release.py")
release = importlib.util.module_from_spec(spec)
spec.loader.exec_module(release)

IMAGE = "sha256:" + "1" * 64
MANIFEST = "sha256:" + "2" * 64
REVISION = "a" * 40


def test_runtime_does_not_inherit_apache_only_label_from_docking_base():
    gpu = (ROOT / "docker/Dockerfile").read_text().split("FROM python_env AS gpu\n")[1]
    assert 'org.opencontainers.image.licenses="NOASSERTION"' in gpu


def test_publish_requires_separate_approval_after_gpu_verification():
    doc = yaml.load((ROOT / ".github/workflows/release.yml").read_text(), Loader=yaml.BaseLoader)
    assert list(doc["on"]) == ["workflow_dispatch"]
    assert doc["on"]["workflow_dispatch"]["inputs"]["publish"]["default"] == "false"
    qualify = doc["jobs"]["qualify"]
    assert "packages" not in doc["permissions"] and "packages" not in qualify.get("permissions", {})
    commands = [s for s in qualify["steps"] if "test_gpu_run.py" in s.get("run", "")]
    assert len(commands) == 1 and commands[0]["env"]["LEADOPT_TEST_GPU_RUN"] == "1"
    publish = doc["jobs"]["publish"]
    assert publish["needs"] == "qualify" and publish["environment"] == "leadopt-release"
    assert "inputs.publish" in publish["if"]
    assert "refs/heads/main" in publish["if"]
    assert not any("build-docker" in s.get("run", "") for s in publish["steps"])


def test_approved_image_must_exactly_match_before_accessing_registry(monkeypatch, tmp_path):
    monkeypatch.setenv("QUALIFIED_IMAGE_ID", IMAGE)
    monkeypatch.setenv("APPROVED_IMAGE_ID", MANIFEST)
    monkeypatch.setattr(release, "command", lambda *a, **kw: pytest.fail("No external calls"))
    with pytest.raises(ValueError, match="not approved"):
        release.publish(REVISION, tmp_path)


def test_tags_reject_development_builds_and_abbreviated_commits():
    with pytest.raises(ValueError, match="Unreleased"):
        release.tags("0.1.0.dev0", REVISION)
    with pytest.raises(ValueError, match="Full Git"):
        release.tags("1.2.3", REVISION[:12])
    assert release.tags("1.2.3", REVISION) == [
        "ghcr.io/ytworks/leadopt:1.2.3-gpu",
        f"ghcr.io/ytworks/leadopt:sha-{REVISION}-gpu",
    ]


def simulate_registry(monkeypatch, *, containerd=False, digests=(MANIFEST, MANIFEST), config=IMAGE):
    reads = iter(digests)
    pushed = []

    def execute(*args):
        if args[:3] == ("docker", "image", "inspect"):
            assert args[-1] == IMAGE
            if not containerd:
                return json.dumps([{"Id": IMAGE}])
            if "--platform" in args:
                descriptor = {
                    "mediaType": "application/vnd.oci.image.manifest.v1+json",
                    "digest": MANIFEST,
                }
            else:
                descriptor = {
                    "mediaType": "application/vnd.oci.image.index.v1+json",
                    "digest": IMAGE,
                }
            return json.dumps([{"Id": descriptor["digest"], "Descriptor": descriptor}])
        if args[:3] == ("docker", "image", "tag"):
            assert args[3] == IMAGE
        elif args[:3] == ("docker", "image", "push"):
            assert args[3:5] == ("--platform", "linux/amd64")
            pushed.append(args[-1])
        elif args[-1] == "--raw":
            assert args[-2].endswith("@" + MANIFEST)
            return json.dumps({"config": {"digest": config}})
        elif "--format" in args:
            return json.dumps({"digest": next(reads)})
        else:
            pytest.fail(f"Unexpected invocation {args}")
        return ""

    monkeypatch.setattr(release, "command", execute)
    return pushed


@pytest.mark.parametrize("containerd", [True, False])
def test_tags_resolve_to_tested_image_on_classic_and_containerd_stores(monkeypatch, containerd):
    pushed = simulate_registry(monkeypatch, containerd=containerd)
    tags = release.tags("1.0.0", REVISION)
    assert release.push(IMAGE, tags) == f"ghcr.io/ytworks/leadopt@{MANIFEST}"
    assert pushed == tags


def test_mismatched_version_and_commit_tags_fail(monkeypatch):
    simulate_registry(monkeypatch, digests=(MANIFEST, IMAGE))
    with pytest.raises(ValueError, match="do not agree"):
        release.push(IMAGE, release.tags("1.0.0", REVISION))


def test_unrelated_registry_config_fails_even_when_both_tags_agree(monkeypatch):
    simulate_registry(monkeypatch, config=MANIFEST)
    with pytest.raises(ValueError, match="differs from tested"):
        release.push(IMAGE, release.tags("1.0.0", REVISION))


def test_qualification_links_sbom_to_dependency_lock_and_image(monkeypatch, tmp_path):
    lock = json.loads((ROOT / "docker/dependencies.lock.json").read_bytes())
    monkeypatch.setattr(release, "inspect", lambda image, revision: IMAGE)

    def inspect_inside(*args, **kwargs):
        assert "--read-only" in args and "--network=none" in args and IMAGE in args
        assert kwargs["input"] == Path(release.__file__).read_bytes()
        return json.dumps({"lock": lock, "licenses": {"licenses/leadopt-LICENSE": "a" * 64}})

    monkeypatch.setattr(release, "command", inspect_inside)
    sbom = tmp_path / "leadopt.spdx.json"
    doc = {"spdxVersion": "SPDX-2.3", "packages": [{"name": "rdkit"}]}
    sbom.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="Incomplete"):
        release.qualify(IMAGE, REVISION, tmp_path)
    assert not (tmp_path / "qualification.json").exists()
    doc["packages"].extend([{"name": "OpenMM"}, {"name": "cufep"}])
    sbom.write_text(json.dumps(doc))
    release.qualify(IMAGE, REVISION, tmp_path)
    record = json.loads((tmp_path / "qualification.json").read_text())
    assert record["image_id"] == IMAGE
    assert record["revision"] == REVISION
    assert record["sbom_sha256"] == release.sha(sbom)
    assert record["dependency_lock_sha256"] == release.sha(ROOT / "docker/dependencies.lock.json")


def test_optional_model_image_has_no_generic_release_approval(tmp_path):
    folder = tmp_path / "opt/leadopt/docker"
    folder.mkdir(parents=True)
    (folder / "dependencies.lock.json").write_text("{}")
    (tmp_path / "opt/flowr").mkdir()
    with pytest.raises(ValueError, match="Checkpoint"):
        release.inventory(tmp_path)


def test_changed_biohop_license_rejects_image(tmp_path):
    folder = tmp_path / "opt/leadopt/docker"
    folder.mkdir(parents=True)
    lock = ROOT / "docker/dependencies.lock.json"
    (folder / lock.name).write_bytes(lock.read_bytes())
    (tmp_path / "licenses").mkdir()
    (tmp_path / "licenses/BioIsosterHopping-LICENSE").write_text("changed")
    with pytest.raises(ValueError, match="BioIsosterHopping license"):
        release.inventory(tmp_path)


@pytest.mark.parametrize("changed", ["catalog.py", "data/rules.csv"])
def test_changed_biohop_source_or_catalog_rejects_image(tmp_path, changed):
    from leadopt.state import key

    root = tmp_path / "opt/leadopt"
    package = root / "biohop/src/biohop"
    (package / "data").mkdir(parents=True)
    (root / "docker").mkdir()
    license_file = tmp_path / "licenses/BioIsosterHopping-LICENSE"
    license_file.parent.mkdir()
    license_file.write_text("license")
    files = {}
    for name in ("catalog.py", "data/rules.csv"):
        (package / name).write_text(name)
        files[name] = release.sha(package / name)
    lock = {"sha256": {license_file.name: release.sha(license_file), "biohop": key(files)}}
    (root / "docker/dependencies.lock.json").write_text(json.dumps(lock))
    (package / changed).write_text("changed")
    with pytest.raises(ValueError, match="BioIsosterHopping source or catalog"):
        release.inventory(tmp_path)


@pytest.mark.parametrize("stage", ["gpu", "tools"])
def test_both_images_validate_locked_biohop_after_copying_the_runtime(stage):
    docker = (ROOT / "docker/Dockerfile").read_text()
    body = docker.split(f"FROM python_env AS {stage}\n")[1].split("\nFROM ")[0]
    assert "catalog_report(Config(biohop=" in body.split("COPY src ./src")[1]


def test_biohop_build_uses_the_same_locked_source_and_data_as_ci():
    lock = json.loads((ROOT / "docker/dependencies.lock.json").read_bytes())
    revision = lock["repositories"]["ytworks/BioIsosterHopping"]
    build = (ROOT / "scripts/build-docker.sh").read_text()
    assert f"checkout BioIsosterHopping {revision}\n" in build
    assert 'build-context "biohop_src=$source_dir/BioIsosterHopping"' in build
    for name in ("ci", "release"):
        doc = yaml.load(
            (ROOT / f".github/workflows/{name}.yml").read_text(), Loader=yaml.BaseLoader
        )
        job = doc["jobs"]["contracts" if name == "ci" else "qualify"]
        steps = job["steps"]
        (checkout,) = [
            s["with"]
            for s in steps
            if s.get("with", {}).get("repository") == "ytworks/BioIsosterHopping"
        ]
        assert checkout["ref"].endswith(".outputs.biohop }}")
        assert all(
            checkout["path"] + "/src" in step["env"]["PYTHONPATH"].split(":")
            for step in steps
            if "tests/contracts" in step.get("run", "")
        )


def test_production_mapping_dependencies_are_present_without_dev_tools():
    import tomllib

    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    runtime = {dep.split("==")[0] for dep in project["dependencies"]}
    assert {"networkx", "scipy"} <= runtime
    dockerfile = (ROOT / "docker/Dockerfile").read_text()
    assert "uv sync --locked --no-dev --no-install-project" in dockerfile
