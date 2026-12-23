"""List release order and check the actual crates Cargo would distribute."""
import argparse
import graphlib
import json
import os
from pathlib import Path
import subprocess
import tarfile
import tomllib

root = Path(__file__).resolve().parent
os.chdir(root)
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--order-only", action="store_true")
args = parser.parse_args()


def require(ok, message):
    if not ok:
        raise SystemExit(message)


workspace = tomllib.loads(Path("Cargo.toml").read_text())["workspace"]
version = workspace["package"]["version"]
family = {alias: item for alias, item in workspace["dependencies"].items()
          if isinstance(item, dict) and item.get("package", "").startswith("dubu-cubecl")}
require(len(family) == 22, "review the CubeCL dependency set")
graph = {}
for alias, item in sorted(family.items()):
    name = item["package"]
    package = tomllib.loads((Path(item["path"]) / "Cargo.toml").read_text())
    require(name == package["package"]["name"] == "dubu-" + alias, alias)
    require(item["version"] == "=" + version, name)
    require(package["lib"]["name"] == alias.replace("-", "_"), name)
    graph[name] = set()
    for table in [package, *package.get("target", {}).values()]:
        for section in ("dependencies", "build-dependencies", "dev-dependencies"):
            for key, dep in table.get(section, {}).items():
                if key not in family:
                    continue
                # Cargo strips unversioned development paths such as tile -> cubecl.
                if section == "dev-dependencies" and "path" in dep and "version" not in dep:
                    continue
                require(dep.get("workspace"), f"{name}: unexpected source for {key}")
                graph[name].add(family[key]["package"])
order = list(graphlib.TopologicalSorter(graph).static_order())
print("\n".join(order), flush=True)
if args.order_only:
    raise SystemExit(0)

subprocess.run(["cargo", "package", "--locked", "--no-verify",
                *[arg for name in order for arg in ("-p", name)]], check=True)
meta = json.loads(subprocess.check_output(
    ["cargo", "metadata", "--no-deps", "--format-version", "1", "--locked"]))
out = Path(meta["target_directory"]) / "package"
revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
for alias, item in family.items():
    name = item["package"]
    stem = f"{name}-{version}"
    source = Path(item["path"])
    with tarfile.open(out / (stem + ".crate")) as archive:
        def read(path):
            return archive.extractfile(f"{stem}/{path}").read().replace(b"\r\n", b"\n")

        manifest = tomllib.loads(read("Cargo.toml").decode())
        require(json.loads(read(".cargo_vcs_info.json"))["git"] == {"sha1": revision}, name)
        for lic in ("LICENSE-APACHE", "LICENSE-MIT"):
            require(read(lic) == Path(lic).read_bytes().replace(b"\r\n", b"\n"), name)
        for path in [*(source / "src").rglob("*.rs"), *source.glob("build.rs")]:
            require(read(path.relative_to(source).as_posix()) ==
                    path.read_bytes().replace(b"\r\n", b"\n"), str(path))
        seen = set()
        for table in [manifest, *manifest.get("target", {}).values()]:
            for section in ("dependencies", "build-dependencies", "dev-dependencies"):
                for key, dep in table.get(section, {}).items():
                    require("git" not in dep and "path" not in dep, key)
                    if key in family:
                        require(dep.get("package") == "dubu-" + key and
                                dep["version"] == "=" + version, key)
                        seen.add(dep["package"])
        require(seen == graph[name], name)
print(f"Checked {len(order)} archives at {revision}")
