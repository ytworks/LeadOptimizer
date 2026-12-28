"""Check a local production image, then optionally promote the same image without rebuilding."""

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

REGISTRY = "ghcr.io/ytworks/leadopt"
DIGEST = re.compile(r"sha256:[0-9a-f]{64}")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inventory(root):
    """Run inside the network-isolated image with the root filesystem read-only."""
    lock = json.loads((root / "opt/leadopt/docker/dependencies.lock.json").read_bytes())
    require(not (root / "opt/flowr").exists(), "Checkpoint images need a separate review")
    licenses = root / "licenses"
    biohop_license = licenses / "BioIsosterHopping-LICENSE"
    require(
        sha(biohop_license) == lock["sha256"][biohop_license.name],
        "Unexpected BioIsosterHopping license",
    )
    # This script is streamed into the image in isolation. Match the runtime
    # catalog key without importing code from the package being verified.
    package = root / "opt/leadopt/biohop/src/biohop"
    sources = {
        str(path.relative_to(package)): sha(path)
        for path in [*package.glob("*.py"), *package.glob("data/*.csv")]
    }
    require(
        hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()
        == lock["sha256"]["biohop"],
        "Unexpected BioIsosterHopping source or catalog",
    )
    files = [
        licenses / f"{project}-LICENSE"
        for project in (
            "leadopt",
            "ankyra",
            "FastMapper",
            "BioIsosterHopping",
            "cuFEP",
            "cuPotential",
        )
    ]
    files.extend(
        licenses / f"cuPotential-{name}"
        for name in ("LICENSE-cupo.txt", "LICENSE-apache.txt", "NOTICE", "THIRD-PARTY.txt")
    )
    commit = (licenses / "cuPotential-COMMIT").read_text().strip()
    require(commit == lock["repositories"]["ytworks/cuPotential"], "Unexpected plugin source")
    site = root / "opt/conda/envs/cufep/lib/python3.12/site-packages"
    (runtime,) = (site / "nv_openmm_plugin/lib").glob("libcupo.so.*")
    require(sha(runtime) == lock["sha256"]["libcupo.so.0.3.5"], "Unexpected cuPotential runtime")
    folder = root / "opt/micromamba/envs/ud2"
    (meta,) = (folder / "conda-meta").glob("unidock2-*.json")
    metadata = json.loads(meta.read_bytes())
    expected = lock["sha256"][meta.stem + ".conda"]
    require(metadata["sha256"] == expected, "Unexpected Uni-Dock2 package")
    reader = folder / "lib/python3.10/site-packages/unidock_processing/unidocktools"
    require(
        sha(reader / "unidock_ligand_topology_builder.py")
        == lock["sha256"]["ud2_topology_sequential"],
        "Unexpected Uni-Dock2 batch reader",
    )
    for package, name in (("engine", "NOTICE"), ("processing", "LICENSE")):
        dist = f"unidock_{package}-{metadata['version']}.dist-info"
        base = folder / "lib/python3.10/site-packages" / dist
        fields = (base / "METADATA").read_text().splitlines()
        require("License: Apache-2.0" in fields, "Review Uni-Dock2 package terms")
        files.append(base / "licenses" / name)
    notices = root / "opt/cufep/benchmarks/THIRD_PARTY"
    files.append(notices / "schrodinger_public_binding_free_energy_benchmark_LICENSE")
    files.append(notices / "openfe_industry_benchmarks_2024_LICENSE")
    require(all(p.stat().st_size for p in files), "Empty license or notice")
    return {"lock": lock, "licenses": {str(p.relative_to(root)): sha(p) for p in files}}


def command(*args, **kwargs):
    return subprocess.check_output(args, **kwargs).decode().strip()


def inspect(image, revision):
    (metadata,) = json.loads(command("docker", "image", "inspect", image))
    require((metadata["Os"], metadata["Architecture"]) == ("linux", "amd64"), "Wrong platform")
    labels = metadata["Config"]["Labels"]
    require(labels["org.opencontainers.image.revision"] == revision, "Revision mismatch")
    require(labels["org.opencontainers.image.licenses"] == "NOASSERTION", "Check image licenses")
    image_id = metadata["Id"]
    require(DIGEST.fullmatch(image_id), "Invalid Docker ID")
    return image_id


def qualify(image, revision, output):
    image_id = inspect(image, revision)
    evidence = json.loads(
        command(
            "docker",
            "run",
            "--rm",
            "--pull=never",
            "--network=none",
            "--read-only",
            "--entrypoint",
            "/opt/leadopt/env/bin/python",
            "-i",
            image_id,
            "-I",
            "-",
            "inventory",
            input=Path(__file__).read_bytes(),
        )
    )
    lock = json.loads(Path("docker/dependencies.lock.json").read_bytes())
    require(evidence["lock"] == lock, "Dependency lock differs from the checkout")
    sbom = output / "leadopt.spdx.json"
    doc = json.loads(sbom.read_bytes())
    require(doc["spdxVersion"].startswith("SPDX-2."), "Missing SPDX document")
    packages = {p["name"].lower() for p in doc["packages"]}
    require({"rdkit", "openmm", "cufep"} <= packages, "Incomplete GPU image SBOM")
    record = {
        "revision": revision,
        "image_id": image_id,
        "sbom_sha256": sha(sbom),
        "licenses": evidence["licenses"],
        "dependency_lock_sha256": sha(Path("docker/dependencies.lock.json")),
    }
    (output / "qualification.json").write_text(json.dumps(record, indent=2) + "\n")


def tags(version, revision):
    require(re.fullmatch(r"(?:0|[1-9]\d*)(?:\.(?:0|[1-9]\d*)){2}", version), "Unreleased version")
    require(re.fullmatch(r"[a-f0-9]{40}", revision), "Full Git revision required")
    return [f"{REGISTRY}:{version}-gpu", f"{REGISTRY}:sha-{revision}-gpu"]


def platform_id(image_id):
    """Classic Docker IDs are config hashes. Containerd IDs can point to an index."""
    (metadata,) = json.loads(command("docker", "image", "inspect", image_id))
    descriptor = metadata.get("Descriptor")
    if not descriptor:
        return "config", image_id
    (selected,) = json.loads(
        command("docker", "image", "inspect", "--platform", "linux/amd64", image_id)
    )
    manifest = selected["Descriptor"]
    require(
        manifest["mediaType"]
        in {
            "application/vnd.oci.image.manifest.v1+json",
            "application/vnd.docker.distribution.manifest.v2+json",
        },
        "Expected a single Linux platform manifest",
    )
    require(DIGEST.fullmatch(manifest["digest"]), "Missing platform manifest digest")
    return "manifest", manifest["digest"]


def push(image_id, names):
    kind, expected = platform_id(image_id)
    for name in names:
        command("docker", "image", "tag", image_id, name)
        command("docker", "image", "push", "--platform", "linux/amd64", name)
    digests = set()
    for name in names:
        args = ("docker", "buildx", "imagetools", "inspect", name)
        digest = json.loads(command(*args, "--format", "{{json .Manifest}}"))["digest"]
        require(DIGEST.fullmatch(digest), "Missing registry manifest digest")
        digests.add(digest)
    require(len(digests) == 1, "Registry tags do not agree")
    digest = digests.pop()
    ref = f"{REGISTRY}@{digest}"
    if kind == "config":
        manifest = json.loads(command("docker", "buildx", "imagetools", "inspect", ref, "--raw"))
        digest = manifest["config"]["digest"]
    require(digest == expected, "Registry image differs from tested image")
    return ref


def publish(revision, output):
    image_id = os.environ["QUALIFIED_IMAGE_ID"]
    require(DIGEST.fullmatch(image_id), "Invalid candidate")
    require(image_id == os.environ.get("APPROVED_IMAGE_ID"), "Image redistribution not approved")
    version = tomllib.loads(Path("pyproject.toml").read_text())["project"]["version"]
    names = tags(version, revision)
    tag = command("git", "rev-parse", "--verify", f"refs/tags/v{version}^{{commit}}")
    require(tag == revision, "Git tag differs from tested revision")
    require(inspect(image_id, revision) == image_id, "Missing qualified image")
    sbom_sha = os.environ["QUALIFIED_SBOM_SHA256"]
    require(re.fullmatch("[a-f0-9]{64}", sbom_sha), "Missing qualified SBOM")
    token = os.environ.pop("REGISTRY_TOKEN")
    with tempfile.TemporaryDirectory() as credentials:
        os.environ["DOCKER_CONFIG"] = credentials
        command(
            "docker",
            "login",
            "ghcr.io",
            "-u",
            os.environ["GITHUB_ACTOR"],
            "--password-stdin",
            input=token.encode(),
        )
        ref = push(image_id, names)
    release = {
        "revision": revision,
        "image_id": image_id,
        "sbom_sha256": sbom_sha,
        "tags": names,
        "immutable_reference": ref,
    }
    (output / "registry.json").write_text(json.dumps(release, indent=2) + "\n")
    print(ref)


if __name__ == "__main__":
    if sys.argv[1:] == ["inventory"]:
        print(json.dumps(inventory(Path("/"))))
    else:
        revision = os.environ["GITHUB_SHA"]
        require(command("git", "rev-parse", "HEAD") == revision, "Wrong checkout")
        output = Path("dist/release")
        output.mkdir(parents=True, exist_ok=True)
        if sys.argv[1:] == ["qualify"]:
            qualify(os.environ["LEADOPT_GPU_IMAGE"], revision, output)
        elif sys.argv[1:] == ["publish"]:
            publish(revision, output)
        else:
            raise SystemExit("usage: release.py qualify|publish")
