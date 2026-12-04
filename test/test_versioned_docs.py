"""Publication invariants for the versioned documentation site."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("sphinx_polyversion")

from sphinx_polyversion.git import GitRef, GitRefType
from sphinx_polyversion.sphinx import CommandBuilder
from sphinx_polyversion.utils import import_file

DOCS = Path(__file__).resolve().parents[1] / "docs"
poly = import_file(DOCS / "poly.py")
git = poly.git
configure = import_file(DOCS / "nomad_versioning.py").configure


def revision(name, kind=GitRefType.TAG):
    return GitRef(name, "", "", kind, datetime(2026, 1, 1, tzinfo=UTC))


@pytest.fixture
def vcs():
    return poly.DocumentationGit("main", poly.RELEASE_PATTERN)


@pytest.fixture
def repository(tmp_path):
    git(tmp_path, "init", "-b", "main")
    git(tmp_path, "config", "user.name", "Docs Test")
    git(tmp_path, "config", "user.email", "docs@example.invalid")
    (tmp_path / "docs").mkdir()
    for file in ("docs/conf.py", "pyproject.toml", "uv.lock"):
        (tmp_path / file).touch()
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-m", "Initial release")
    for tag in ("v1.9.0", "v1.10.0", "v2.0.0rc1", "v2.0.0-beta.1", "unreleased"):
        git(tmp_path, "tag", tag)
    old_main = git(tmp_path, "rev-parse", "HEAD")
    git(tmp_path, "commit", "--allow-empty", "-m", "Remote main")
    git(tmp_path, "update-ref", "refs/remotes/origin/main", "HEAD")
    git(tmp_path, "reset", "--soft", old_main)
    return tmp_path


def test_selects_stable_tags_and_remote_main(repository, vcs):
    refs = asyncio.run(vcs.retrieve(repository))
    assert [ref.name for ref in refs] == ["v1.9.0", "v1.10.0", "main"]
    assert refs[-1].obj == git(repository, "rev-parse", "origin/main")
    assert refs[-1].obj != git(repository, "rev-parse", "main")


def test_fetches_remote_tags_without_replacing_local_tags(
    repository, tmp_path_factory, vcs
):
    remote = tmp_path_factory.mktemp("remote")
    git(remote, "init", "--bare", "-b", "main")
    git(repository, "remote", "add", "origin", str(remote))
    git(repository, "push", "origin", "main", "--tags")
    local_tag = git(repository, "rev-parse", "v1.9.0")
    git(repository, "commit", "--allow-empty", "-m", "Next release")
    release = git(repository, "rev-parse", "HEAD")
    git(
        repository,
        "push",
        "origin",
        "HEAD:main",
        "HEAD:refs/tags/v1.11.0",
        "+HEAD:refs/tags/v1.9.0",
    )

    refs = asyncio.run(vcs.retrieve(repository))
    assert {ref.name: ref.obj for ref in refs} == {
        "v1.9.0": release,
        "v1.10.0": local_tag,
        "v1.11.0": release,
        "main": release,
    }
    assert git(repository, "rev-parse", "v1.9.0") == local_tag


@pytest.mark.parametrize("detached", [False, True])
def test_local_checkout_has_its_own_version(repository, detached):
    git(repository, "checkout", "-b", "feature/docs")
    if detached:
        git(repository, "checkout", "--detach")
    driver = poly.LocalDriver(repository, repository / "site")
    asyncio.run(driver.init())
    assert [ref.name for ref in driver.targets] == [
        "v1.9.0",
        "v1.10.0",
        "main",
        "local",
    ]
    head = git(repository, "rev-parse", "HEAD")
    for ref in driver.targets:
        data = poly.version_data(driver, ref, None)
        assert data["checkout"] == (head[:12] if detached else "feature/docs")
        assert data["latest"] == "v1.10.0"
    assert poly.version_data(driver, driver.checkout, None)["source_ref"] == head


def test_pull_request_preview_is_separate_from_published_versions(repository):
    git(repository, "checkout", "-b", "feature/docs")
    git(repository, "commit", "--allow-empty", "-m", "Proposed docs")
    head = git(repository, "rev-parse", "HEAD")
    driver = poly.DocumentationDriver(repository, repository / "site")
    asyncio.run(driver.init())
    assert "pr-42" not in [ref.name for ref in driver.targets]
    driver = poly.DocumentationDriver(repository, repository / "site", pull_request=42)
    asyncio.run(driver.init())
    assert driver.checkout.obj == head
    assert driver.checkout in driver.targets
    for ref in driver.targets:
        data = poly.version_data(driver, ref, None)
        assert data["checkout_version"] == "pr-42"
        assert data["checkout"] == "PR #42"
        assert data["latest"] == "v1.10.0"
    assert poly.version_data(driver, driver.checkout, None)["source_ref"] == head


@pytest.mark.parametrize(
    ("snapshot", "expected"),
    [
        ({}, "checkout-sha"),
        ({"current": "v1.9.0"}, "v1.9.0"),
        ({"current": "pr-42", "source_ref": "pr-head"}, "pr-head"),
    ],
)
def test_generated_skill_prompt_uses_page_ref(
    tmp_path, monkeypatch, snapshot, expected
):
    skill = tmp_path / "skills" / "example"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("# Example\n")
    docs = tmp_path / "docs"
    (docs / "deployments").mkdir(parents=True)
    monkeypatch.delenv("NOMAD_DOCS_PREVIEW", raising=False)
    monkeypatch.delenv("POLYVERSION_DATA", raising=False)
    if snapshot:
        monkeypatch.setenv("POLYVERSION_DATA", json.dumps(snapshot))
    generator = import_file(DOCS / "agent_skills_docs.py")
    generator.write_generated_agent_skills_docs(
        project_root=tmp_path,
        docs_root=docs,
        source_repository="https://example.org/nomad",
        source_branch="checkout-sha",
    )
    page = (docs / "deployments" / "agent-skills.md").read_text()
    assert (
        f"Download the skill from https://example.org/nomad/tree/{expected}/skills/example"
        in page
    )


def test_missing_main_or_releases_fails(repository, vcs):
    git(repository, "tag", "-d", "v1.9.0", "v1.10.0")
    with pytest.raises(RuntimeError, match="at least one stable release tag"):
        asyncio.run(vcs.retrieve(repository))


def test_latest_uses_numeric_release_order():
    refs = [
        revision("v1.10.0"),
        revision("v1.9.0"),
        revision("main", GitRefType.BRANCH),
    ]
    data = poly.version_data(SimpleNamespace(targets=refs), refs[-1], None)
    assert data == {
        "current": "main",
        "latest": "v1.10.0",
        "releases": ["v1.10.0", "v1.9.0"],
    }
    with pytest.raises(ValueError):
        poly.release_key("v2.0.0rc1")


def test_root_redirect_and_relative_symlink_update(tmp_path):
    driver = poly.DocumentationDriver(tmp_path, tmp_path)
    driver.builds = [revision("v1.9.0"), revision("main", GitRefType.BRANCH)]
    for ref in [*driver.builds, revision("v1.10.0")]:
        (tmp_path / ref.name).mkdir()
        (tmp_path / ref.name / "index.html").write_text(ref.name)
        (tmp_path / ref.name / "pages.json").write_text(json.dumps(["index.html"]))
    (tmp_path / "main" / "guides").mkdir()
    (tmp_path / "main" / "guides" / "new.html").touch()
    (tmp_path / "main" / "pages.json").write_text(
        json.dumps(["guides/new.html", "index.html"])
    )
    (tmp_path / "main" / "guides" / "obsolete.html").touch()
    asyncio.run(driver.build_root())
    manifest = (tmp_path / "version-pages.js").read_text()
    assert json.loads(
        manifest.removeprefix("window.nomadVersionPages = ").strip(";\n")
    ) == {
        "main": ["guides/new.html", "index.html"],
        "v1.9.0": ["index.html"],
    }
    assert (tmp_path / "latest").is_symlink()
    assert (tmp_path / "latest").readlink() == Path("v1.9.0")

    driver.builds.append(revision("v1.10.0"))
    asyncio.run(driver.build_root())
    assert (tmp_path / "latest").readlink() == Path("v1.10.0")
    assert (tmp_path / "latest" / "index.html").read_text() == "v1.10.0"
    assert (tmp_path / "v1.9.0" / "index.html").read_text() == "v1.9.0"
    assert 'content="0; url=latest/"' in (tmp_path / "index.html").read_text()


def test_incremental_manifest_after_rename(tmp_path):
    source = tmp_path / "source"
    output = tmp_path / "local"
    source.mkdir()
    (source / "conf.py").write_text(
        f"import sys\nsys.path.insert(0, {str(DOCS)!r})\nextensions = ['nomad_versioning']\n"
    )
    index = source / "index.rst"
    index.write_text("Guide\n=====\n\n.. toctree::\n\n   old\n")
    old = source / "old.rst"
    old.write_text("Page\n====\n")
    command = poly.sphinx_command(sys.executable, source, output)
    subprocess.run(command, check=True)
    assert "old.html" in json.loads((output / "pages.json").read_text())

    old.rename(source / "new.rst")
    index.write_text(index.read_text().replace("   old", "   new"))
    subprocess.run(command, check=True)
    pages = json.loads((output / "pages.json").read_text())
    assert "old.html" not in pages
    assert {"index.html", "new.html", "search.html", "genindex.html"} <= set(pages)


def test_failed_revision_prevents_publication(repository, tmp_path):
    output = tmp_path / "site"
    command = [sys.executable, "-c", "raise SystemExit(1)"]
    driver = poly.DocumentationDriver(
        repository, output, builder=CommandBuilder(".", command)
    )
    with pytest.raises(RuntimeError, match="Documentation build failed for v1.9.0"):
        driver.run(sequential=True)
    assert not (output / "latest").exists()
    assert not (output / "index.html").exists()


@pytest.mark.parametrize("current", ["main", "v1.9.0", "v1.10.0", "local"])
def test_version_presentation_and_source_links(monkeypatch, current):
    repository = "https://github.com/lanl/nomad"
    data = {"current": current, "latest": "v1.10.0", "releases": ["v1.10.0", "v1.9.0"]}
    if current == "local":
        data["source_ref"] = "abc1234"
    ref = data.get("source_ref", current)
    monkeypatch.setenv("POLYVERSION_DATA", json.dumps(data))
    namespace = {
        "source_repository": repository,
        "html_theme_options": {"sidebar_hide_name": True},
        "extlinks": {"repo_file": (f"{repository}/blob/v1.10.0/%s", "%s")},
    }
    configure(namespace)
    options = namespace["html_theme_options"]
    assert options["sidebar_hide_name"] is True
    assert options["source_branch"] == ref
    assert f"/blob/{ref}/docs/" in options["source_view_link"]
    assert namespace["extlinks"]["repo_file"] == (f"{repository}/blob/{ref}/%s", "%s")
    assert bool(options.get("announcement")) == (current != "v1.10.0")
    assert namespace["nb_execution_mode"] == "off"
