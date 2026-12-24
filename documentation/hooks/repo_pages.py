"""MkDocs hook for the smid site: publish repository files as pages and fix links.

The site's docs_dir is the repository's docs/ directory. This hook adds pages
built from files outside it (the repository README as the home page, CLAIMS.md,
CHANGELOG.md, CONTRIBUTING.md) and moves docs/README.md to contents.md so the
home page can be the repository README.

Every relative link and image path is resolved against the file it appears in
and then rewritten: to the matching site page when the target is published on
the site, otherwise to an absolute GitHub URL (blob/ for files, tree/ for
directories), so `mkdocs build --strict` accepts links to ops/, LICENSE and
other repository paths.
"""

from __future__ import annotations

import posixpath
import re
from pathlib import Path

from mkdocs.structure.files import File

REPO = Path(__file__).resolve().parents[2]
GITHUB = "https://github.com/skelf-labs/smid"

# repository path -> (site page, title or None)
GENERATED = {
    "README.md": "index.md",
    "docs/README.md": "contents.md",
    "CLAIMS.md": "project/claims.md",
    "CHANGELOG.md": "project/changelog.md",
    "CONTRIBUTING.md": "project/contributing.md",
}
SITE_TO_REPO = {site: repo for repo, site in GENERATED.items()}

# (pattern, is_raw_html): MkDocs turns page.md into page/ only in Markdown
# links, so links in raw HTML get the directory URL here.
_PATTERNS = (
    (re.compile(r"(\]\()([^)\s]+)(\))"), False),
    (re.compile(r'((?:href|src)=")([^"]+)(")'), True),
    (re.compile(r"^(\[[^\]]+\]:[ \t]*)(\S+)()", re.MULTILINE), False),
)


def _repo_path_of(site_page: str) -> str:
    return SITE_TO_REPO.get(site_page, f"docs/{site_page}")


def _site_target(repo_target: str) -> str | None:
    """Site page or asset for a repository path, or None if it is not on the site."""
    if repo_target in GENERATED:
        return GENERATED[repo_target]
    full = REPO / repo_target
    if repo_target.startswith("docs/"):
        if full.is_dir() and (full / "README.md").is_file():
            return f"{repo_target[5:].rstrip('/')}/README.md"
        if full.is_file():
            return repo_target[5:]
    return None


def _url_path(site_path: str) -> str:
    """Served path of a page (directory URLs) or asset, without a trailing slash."""
    if not site_path.endswith(".md"):
        return site_path
    stem = site_path[: -len(".md")]
    head, _, name = stem.rpartition("/")
    return head if name in ("index", "README") else stem


def _rewrite_one(target: str, site_page: str, raw_html: bool) -> str:
    if re.match(r"^[a-z][a-z0-9+.-]*:", target, re.IGNORECASE) or target.startswith(("#", "/")):
        return target
    path, sep, anchor = target.partition("#")
    if not path:
        return target
    here = posixpath.dirname(_repo_path_of(site_page))
    repo_target = posixpath.normpath(posixpath.join(here, path))
    site = _site_target(repo_target)
    if site is not None:
        if raw_html:
            new = posixpath.relpath(_url_path(site) or ".", _url_path(site_page) or ".")
            if site.endswith(".md"):
                new = "./" if new == "." else new + "/"
        else:
            new = posixpath.relpath(site, posixpath.dirname(site_page) or ".")
    else:
        kind = "tree" if (REPO / repo_target).is_dir() else "blob"
        new = f"{GITHUB}/{kind}/main/{repo_target}"
    return new + (sep + anchor if anchor else "")


def on_files(files, config):
    readme = files.get_file_from_path("README.md")
    if readme is not None:
        files.remove(readme)
    for repo_path, site_page in GENERATED.items():
        content = (REPO / repo_path).read_text(encoding="utf-8")
        files.append(File.generated(config, site_page, content=content))
    return files


def on_page_markdown(markdown, page, config, files):
    site_page = page.file.src_uri
    for pattern, raw_html in _PATTERNS:
        markdown = pattern.sub(
            lambda m: m.group(1) + _rewrite_one(m.group(2), site_page, raw_html) + m.group(3),
            markdown,
        )
    return markdown


def on_page_context(context, page, config, nav):
    repo_path = SITE_TO_REPO.get(page.file.src_uri)
    if repo_path:
        page.edit_url = f"{GITHUB}/edit/main/{repo_path}"
    return context
