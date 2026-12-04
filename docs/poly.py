"""Build release tags and main with sphinx-polyversion."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from string import Template

from sphinx_polyversion.api import apply_overrides
from sphinx_polyversion.driver import DefaultDriver
from sphinx_polyversion.environment import Environment
from sphinx_polyversion.git import Git, GitRef, GitRefType, file_predicate
from sphinx_polyversion.sphinx import CommandBuilder, Placeholder

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "docs" / "_build" / "versioned"
SEQUENTIAL = True
MOCK = False
LIVE_PORT = None
RELEASE_PATTERN = r"v(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)"


def release_key(name: str) -> tuple[int, ...]:
    match = re.fullmatch(RELEASE_PATTERN, name)
    if match is None:
        raise ValueError(f"Not a stable release tag: {name}")
    return tuple(map(int, match.groups()))


def git(root, *args):
    return subprocess.check_output(["git", *args], cwd=root, text=True).strip()


class DocumentationGit(Git):
    async def retrieve(self, root):
        remotes = git(root, "remote").splitlines()
        remote = "origin" if "origin" in remotes else next(iter(remotes), None)
        tag_prefix = "refs/tags"
        if remote:
            # Fetch authoritative releases without overwriting local tags.
            tag_prefix = "refs/nomad_docs/tags"
            git(
                root,
                "fetch",
                "--no-tags",
                "--prune",
                "--no-prune-tags",
                remote,
                f"+refs/tags/*:{tag_prefix}/*",
                f"+refs/heads/main:refs/remotes/{remote}/main",
            )

        tags = git(
            root,
            "for-each-ref",
            "--format=%(refname)%09%(objectname)%09%(creatordate:iso-strict)",
            tag_prefix,
        )
        releases = []
        for line in tags.splitlines():
            ref, obj, date = line.split("\t")
            name = ref.removeprefix(f"{tag_prefix}/")
            if re.fullmatch(RELEASE_PATTERN, name):
                releases.append(
                    GitRef(name, obj, ref, GitRefType.TAG, datetime.fromisoformat(date))
                )

        branches = await Git("main", "(?!)", remote=remote or "origin").retrieve(root)
        if not branches:
            branches = await Git("main", "(?!)").retrieve(root)
        if not releases or not branches:
            raise RuntimeError(
                "Versioned docs require main and at least one stable release tag."
            )
        revisions = (
            *sorted(releases, key=lambda ref: release_key(ref.name)),
            *branches,
        )
        has_docs = file_predicate(["docs/conf.py", "pyproject.toml", "uv.lock"])
        for ref in revisions:
            if not await has_docs(root, ref):
                raise RuntimeError(f"Missing documentation build inputs in {ref.name}")
        return revisions


def prepare_checkout(path: Path, root: Path) -> None:
    """Apply shared presentation to the temporary checkout, including old tags."""
    docs = path / "docs"
    shutil.copy2(ROOT / "docs" / "nomad_versioning.py", docs / "nomad_versioning.py")
    if (docs / "agent_skills_docs.py").is_file():
        shutil.copy2(ROOT / "docs" / "agent_skills_docs.py", docs)
    shared = docs / "_versioned"
    if shared.is_dir():
        shutil.rmtree(shared)
    shutil.copytree(ROOT / "docs" / "_versioned", shared)
    with (docs / "conf.py").open("a", encoding="utf-8") as config:
        config.write(
            "\n# Shared presentation supplied by docs/poly.py.\n"
            "from nomad_versioning import configure\n"
            "configure(globals())\n"
        )

    # Only hydrate recordings, not the large HDF5 notebook datasets.
    pointer = b"version https://git-lfs.github.com/spec/v1\n"
    for recording in docs.rglob("*.cast"):
        contents = recording.read_bytes()
        if contents.startswith(pointer):
            contents = subprocess.check_output(
                ["git", "lfs", "smudge"],
                input=contents,
                cwd=root,
                env={**os.environ, "GIT_LFS_SKIP_SMUDGE": "0"},
            )
            if contents.startswith(pointer):
                raise RuntimeError(f"Could not download recording: {recording}")
            recording.write_bytes(contents)


def sphinx_command(python, source, output):
    return [
        python,
        "-m",
        "sphinx",
        "-W",
        "--keep-going",
        "-a",
        "-b",
        "html",
        source,
        output,
    ]


def snapshot_builder():
    source = Placeholder.SOURCE_DIR
    sphinx = sphinx_command("python", source, Placeholder.OUTPUT_DIR)
    uv = ["uv", "run", "--frozen", "--no-dev", "--group", "docs"]
    return CommandBuilder("docs", [*uv, "--project", source, *sphinx])


def release_names(refs):
    tags = (ref.name for ref in refs if ref.type_ == GitRefType.TAG)
    return sorted(tags, key=release_key, reverse=True)


def version_data(driver, ref, environment):
    releases = release_names(driver.targets)
    data = {
        "current": ref.name,
        "latest": releases[0],
        "releases": releases,
    }
    checkout = getattr(driver, "checkout", None)
    if checkout is not None:
        data["checkout_version"] = checkout.name
        data["checkout"] = (
            checkout.ref.removeprefix("refs/heads/")
            if checkout.ref != "HEAD"
            else checkout.obj[:12]
        )
        if checkout.name.startswith("pr-"):
            data["checkout"] = f"PR #{checkout.name.removeprefix('pr-')}"
        if ref == checkout:
            data["source_ref"] = checkout.obj
    return data


class DocumentationDriver(DefaultDriver):
    checkout_name = None

    def __init__(self, root, output, *, builder=None, pull_request=None):
        if pull_request:
            self.checkout_name = f"pr-{int(pull_request)}"
        super().__init__(
            root,
            output,
            vcs=DocumentationGit("main", RELEASE_PATTERN),
            env=Environment,
            builder=builder or snapshot_builder(),
            data_factory=version_data,
        )

    async def init(self):
        await super().init()
        if not self.checkout_name:
            return
        commit, date = git(self.root, "log", "-1", "--format=%H%n%cI").splitlines()
        ref = git(self.root, "rev-parse", "--symbolic-full-name", "HEAD")
        self.checkout = GitRef(
            self.checkout_name,
            commit,
            ref,
            GitRefType.BRANCH,
            datetime.fromisoformat(date),
        )
        self.targets = (*self.targets, self.checkout)

    async def init_environment(self, path, rev):
        prepare_checkout(path, self.root)
        return await super().init_environment(path, rev)

    def build_failed(self, rev, exc_info):
        # DefaultDriver only logs failures; never publish a partial site.
        raise RuntimeError(f"Documentation build failed for {rev.name}") from exc_info[
            1
        ]

    def write_version_pages(self):
        pages = {
            ref.name: json.loads(
                (self.output_dir / ref.name / "pages.json").read_text()
            )
            for ref in self.builds
        }
        manifest = self.output_dir / "version-pages.js"
        pending = manifest.with_suffix(".tmp")
        pending.write_text(
            f"window.nomadVersionPages = {json.dumps(pages)};\n", encoding="utf-8"
        )
        pending.replace(manifest)

    async def build_root(self):
        latest = release_names(self.builds)[0]
        for ref in self.builds:
            if not (self.output_dir / ref.name / "index.html").is_file():
                raise RuntimeError(f"Missing built index for {ref.name}")
        await super().build_root()
        self.write_version_pages()
        link = self.output_dir / "latest"
        link.unlink(missing_ok=True)
        link.symlink_to(latest, target_is_directory=True)
        target = (
            "latest" if self.checkout_name in (None, "local") else self.checkout_name
        )
        self.write_redirect(target)

    def write_redirect(self, target):
        template = ROOT / "docs" / "_versioned" / "index.html"
        html = Template(template.read_text(encoding="utf-8")).substitute(target=target)
        (self.output_dir / "index.html").write_text(html, encoding="utf-8")


class LocalDriver(DocumentationDriver):
    """Add the current working tree alongside the published revisions."""

    checkout_name = "local"

    def build_working_tree(self, *, check):
        data = version_data(self, self.checkout, None)
        output = self.output_dir / self.checkout.name
        result = subprocess.run(
            sphinx_command(sys.executable, self.root / "docs", output),
            env={**os.environ, "NOMAD_DOCS_PREVIEW": json.dumps(data)},
            check=check,
        )
        if result.returncode == 0 and self.checkout in self.builds:
            self.write_version_pages()

    async def build_revision(self, rev):
        if rev == self.checkout:
            self.build_working_tree(check=True)
            self.build_succeeded(rev, None)
        else:
            await super().build_revision(rev)

    def serve(self, port):
        from livereload import Server

        self.write_redirect("local")
        server = Server()
        server.watcher.ignore_dirs("_build", "__pycache__", ".venv")
        server.watch(
            str(self.root / "docs"), lambda: self.build_working_tree(check=False)
        )
        server.serve(root=str(self.output_dir), host="127.0.0.1", port=port)


def main():
    apply_overrides(globals())
    if MOCK:
        raise ValueError("Use make -C docs html for a single working-tree build.")
    # Git's worktree checkout should leave large LFS datasets as pointers.
    os.environ["GIT_LFS_SKIP_SMUDGE"] = "1"
    driver_class = (
        LocalDriver if LIVE_PORT or not os.environ.get("CI") else DocumentationDriver
    )
    driver = driver_class(
        ROOT, Path(OUTPUT_DIR).resolve(), pull_request=os.environ.get("NOMAD_DOCS_PR")
    )
    driver.run(sequential=SEQUENTIAL)
    if LIVE_PORT:
        driver.serve(int(LIVE_PORT))


# sphinx-polyversion imports its configuration as a module.
if __name__ == "__main__" or Path(sys.argv[0]).name == "sphinx-polyversion":
    main()
