#!/usr/bin/env python3
"""Validate links and bounded documentation contracts, not all prose semantics."""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[2]

MAINTAINED_PATHS = (
    ROOT / "README.md",
    ROOT / "docs" / "index.md",
)

MAINTAINED_GLOBS = (
    "docs/en/**/*.md",
    "docs/cn/**/*.md",
    "docs/en/**/*.markdown",
    "docs/cn/**/*.markdown",
)

FENCED_CODE_RE = re.compile(r"```.*?```|~~~.*?~~~", re.DOTALL)
PYTHON_FENCE_RE = re.compile(
    r"```(?:python|py)\s*\n(.*?)```",
    re.DOTALL | re.IGNORECASE,
)
INLINE_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
REFERENCE_LINK_RE = re.compile(r"^\s*\[[^\]]+\]:\s*(\S+)", re.MULTILINE)
HTML_LINK_RE = re.compile(r"(?:href|src)=[\"']([^\"']+)[\"']", re.IGNORECASE)

BANNED_TEXT = {
    "README.md": (
        "## Important Statistical Contracts",
        "## PR #79 Final Validation",
        "## Backend Execution Status",
        "sklearn.base.clone() support",
        "intentional CPU boundaries are limited to",
        "### Real-Data Performance",
    ),
    "docs/index.md": (
        "USAGE_CN.md",
        "CoxPHCV` (Skeleton",
    ),
}

BANNED_CURRENT_STATUS = (
    "PARTIAL_REMOTE_PENDING",
    "physical CUDA validation remains pending",
    "physical CuPy/Torch CUDA validation remains pending",
    "真实 CUDA 验证仍待完成",
)

HISTORICAL_PARTS = (
    "/releases/",
    "changelog",
    "history",
)

# Deliberately scoped to the cleaned CV layers. These patterns catch known
# audience regressions; they cannot replace a full editorial/semantic review.
CV_AUDIENCE_PATHS = {
    f"docs/{language}/guides/{page}.md"
    for language in ("en", "cn")
    for page in ("cross-validation", "cross-validation-design")
}
CV_PRIVATE_IDENTIFIERS = (
    "_effective_cv_device", "_array_identity_token", "_compute_cv_scores",
    "_make_lasso_cv_auto_cache_key", "STATGPU_LASSO_CV_CACHE_SIZE",
)
MAINTAINER_INSTRUCTION_RE = re.compile(
    r"\b(?:maintainers?|contributors?|developers?)\s+"
    r"(?:should|must|need to)\b.{0,220}"
    r"\b(?:tests?|testing|fixtures?|ci|review|approv\w*)\b"
    r"|(?:维护者|开发者|贡献者).{0,40}(?:应当|应该|必须|需要|应)"
    r".{0,180}(?:测试|回归|CI|审批|审查|夹具)",
    re.IGNORECASE,
)

SKIP_SCHEMES = (
    "http://",
    "https://",
    "mailto:",
    "tel:",
    "data:",
    "javascript:",
)


def iter_maintained_files() -> list[Path]:
    files = set(MAINTAINED_PATHS)
    for pattern in MAINTAINED_GLOBS:
        files.update(ROOT.glob(pattern))
    return sorted(path for path in files if path.is_file())


def strip_fenced_code(text: str) -> str:
    return FENCED_CODE_RE.sub("", text)


def normalize_link_target(raw_target: str) -> str:
    target = raw_target.strip()
    if target.startswith("<") and target.endswith(">"):
        target = target[1:-1]
    # Markdown permits an optional quoted title after whitespace.
    target = target.split(maxsplit=1)[0]
    target = unquote(target)
    target = target.split("#", 1)[0]
    target = target.split("?", 1)[0]
    return target


def iter_link_targets(text: str) -> list[str]:
    searchable = strip_fenced_code(text)
    targets = [match.group(1) for match in INLINE_LINK_RE.finditer(searchable)]
    targets.extend(match.group(1) for match in REFERENCE_LINK_RE.finditer(searchable))
    targets.extend(match.group(1) for match in HTML_LINK_RE.finditer(searchable))
    return targets


def validate_links(path: Path, text: str) -> list[str]:
    errors: list[str] = []
    for raw_target in iter_link_targets(text):
        target = normalize_link_target(raw_target)
        if not target or target.startswith(("#",) + SKIP_SCHEMES):
            continue

        if target in ("/dashboard", "/dashboard/",
                      "/dashboard/data/benchmark_data.json",
                      "/dashboard/data/parse_report.json",
                      "/dashboard/data/source_inventory.json"):
            # The independent dashboard app is assembled after VitePress.
            # Its actual output is checked by scripts/verify-site.mjs.
            continue
        if target.startswith(("/en/", "/cn/")):
            locale_root = (ROOT / "docs" / target.lstrip("/").split("/", 1)[0]).resolve()
            resolved = (ROOT / "docs" / target.lstrip("/")).resolve()
            try:
                resolved.relative_to(locale_root)
            except ValueError:
                errors.append(
                    f"{path.relative_to(ROOT)}: locale route escapes {locale_root.relative_to(ROOT)}: {raw_target}"
                )
                continue
            if target.endswith("/"):
                resolved = resolved / "index.md"
            elif not resolved.suffix:
                resolved = resolved.with_suffix(".md")
            if not resolved.is_file():
                errors.append(
                    f"{path.relative_to(ROOT)}: missing locale route target "
                    f"{raw_target!r} -> {resolved.relative_to(ROOT)}"
                )
            continue
        if target.startswith("/images/"):
            public_images_dir = (ROOT / "docs" / "public" / "images").resolve()
            resolved = (ROOT / "docs" / "public" / target.lstrip("/")).resolve()
            try:
                resolved.relative_to(public_images_dir)
            except ValueError:
                errors.append(
                    f"{path.relative_to(ROOT)}: /images/ link escapes docs/public/images: {raw_target}"
                )
                continue
            if not resolved.is_file():
                errors.append(
                    f"{path.relative_to(ROOT)}: missing /images/ file target "
                    f"{raw_target!r} -> {resolved.relative_to(ROOT)}"
                )
            continue
        if target.startswith("/"):
            resolved = (ROOT / target.lstrip("/")).resolve()
        else:
            resolved = (path.parent / target).resolve()

        try:
            resolved.relative_to(ROOT)
        except ValueError:
            errors.append(f"{path.relative_to(ROOT)}: link escapes repository: {raw_target}")
            continue

        if not resolved.exists():
            errors.append(
                f"{path.relative_to(ROOT)}: missing relative link target "
                f"{raw_target!r} -> {resolved.relative_to(ROOT)}"
            )
    return errors


def validate_archive_counterpart(path: Path) -> list[str]:
    """Require every maintained EN/CN archive to have its bilingual peer."""
    if path.suffix.lower() != ".markdown":
        return []
    rel = path.relative_to(ROOT)
    parts = rel.parts
    if len(parts) < 3 or parts[0] != "docs" or parts[1] not in {"en", "cn"}:
        return []
    other_language = "cn" if parts[1] == "en" else "en"
    counterpart = ROOT / "docs" / other_language / Path(*parts[2:])
    if counterpart.is_file():
        return []
    return [
        f"{rel.as_posix()}: missing bilingual archive counterpart "
        f"{counterpart.relative_to(ROOT).as_posix()}"
    ]


def is_historical(rel: str) -> bool:
    normalized = f"/{rel.lower()}"
    return any(part in normalized for part in HISTORICAL_PARTS)


def validate_cv_audience(path: Path, text: str) -> list[str]:
    """Reject a narrow set of private identifiers and maintainer instructions.

    API names, statistical explanations, code examples and ordinary warnings
    are not subject to a general word ban. Passing is not an audience verdict.
    """
    rel = path.relative_to(ROOT).as_posix()
    if rel not in CV_AUDIENCE_PATHS:
        return []
    errors = [
        f"{rel}: private CV implementation identifier: {token}"
        for token in CV_PRIVATE_IDENTIFIERS if token in text
    ]
    prose = re.sub(r"<!--.*?-->", "", strip_fenced_code(text), flags=re.DOTALL)
    for paragraph in re.split(r"\n\s*\n", prose):
        match = MAINTAINER_INSTRUCTION_RE.search(" ".join(paragraph.split()))
        if match:
            errors.append(f"{rel}: maintainer workflow in public CV prose: {match.group(0)!r}")
    return errors


def validate_content(path: Path, text: str) -> list[str]:
    rel = path.relative_to(ROOT).as_posix()
    errors = validate_cv_audience(path, text)
    for banned in BANNED_TEXT.get(rel, ()):
        if banned in text:
            errors.append(f"{rel}: banned release-facing text remains: {banned!r}")

    if rel.startswith("docs/") and not is_historical(rel):
        for banned in BANNED_CURRENT_STATUS:
            if banned in text:
                errors.append(f"{rel}: stale global validation status remains: {banned!r}")
    return errors


def normalize_python_fence(code: str) -> str:
    """Strip doctest prompts while preserving ordinary Python indentation."""
    lines: list[str] = []
    for line in code.splitlines():
        if line.startswith((">>> ", "... ")):
            line = line[4:]
        lines.append(line)
    return "\n".join(lines)


def validate_python_fences(path: Path, text: str) -> list[str]:
    """Require maintained Python examples to be syntactically valid."""
    rel = path.relative_to(ROOT).as_posix()
    if is_historical(rel):
        return []

    errors: list[str] = []
    for index, match in enumerate(PYTHON_FENCE_RE.finditer(text), start=1):
        code = normalize_python_fence(match.group(1))
        try:
            ast.parse(code)
        except SyntaxError as exc:
            errors.append(
                f"{rel}: Python fence {index} is invalid at line "
                f"{exc.lineno}: {exc.msg}"
            )
    return errors


def main() -> int:
    errors: list[str] = []
    files = iter_maintained_files()
    for path in files:
        text = path.read_text(encoding="utf-8")
        errors.extend(validate_links(path, text))
        errors.extend(validate_archive_counterpart(path))
        errors.extend(validate_content(path, text))
        errors.extend(validate_python_fences(path, text))

    if errors:
        print("Documentation contract check failed:", file=sys.stderr)
        for error in errors:
            print(f"- {error}", file=sys.stderr)
        return 1

    print(f"Documentation contract check passed for {len(files)} files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
