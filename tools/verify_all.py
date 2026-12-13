#!/usr/bin/env python3
"""Unified verification gate for Signal (web + Python + model parity)."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def check_asset_versions() -> None:
    sw_text = (ROOT / "web" / "sw.js").read_text(encoding="utf-8")
    m = re.search(r'ASSET_VERSION\s*=\s*"(\d+)"', sw_text)
    if not m:
        raise SystemExit("ERROR: ASSET_VERSION not found in web/sw.js")
    expected = m.group(1)

    mismatches: list[str] = []
    for path in sorted((ROOT / "web").rglob("*")):
        if not path.is_file() or path.suffix not in {".html", ".js", ".mjs"}:
            continue
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            for hit in re.finditer(r"\?v=(\d+)", line):
                if hit.group(1) != expected:
                    mismatches.append(f"{path.relative_to(ROOT)}:{lineno}: ?v={hit.group(1)} != ?v={expected}")
    # A module missing from the precache list breaks the app only offline.
    for module in sorted((ROOT / "web" / "src").glob("*.js")):
        if f"./src/{module.name}?v=" not in sw_text:
            mismatches.append(f"web/sw.js: {module.name} is not precached")
    if mismatches:
        raise SystemExit("Asset version mismatch:\n" + "\n".join(mismatches))
    print(f"[ok] Asset query versions match sw.js ASSET_VERSION={expected}; every module precached")


def check_dom_ids() -> None:
    html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    js = (ROOT / "web" / "src" / "main.js").read_text(encoding="utf-8")
    html_ids = set(re.findall(r'id="([^"]+)"', html))
    dom_block = re.search(r"const dom = Object\.fromEntries\(\s*\[(.*?)\]\.map", js, re.S)
    if not dom_block:
        raise SystemExit("ERROR: dom map not found in web/src/main.js")
    dom_ids = set(re.findall(r'"([^"]+)"', dom_block.group(1)))
    el_ids = set(re.findall(r'\bel\("([^"]+)"\)', js))
    all_ids = dom_ids | el_ids
    missing = sorted(all_ids - html_ids)
    if missing:
        raise SystemExit(f"ERROR: Missing DOM IDs in web/index.html: {missing}")
    print(f"[ok] DOM ID integrity verified ({len(all_ids)} IDs)")


def run(cmd: list[str], label: str) -> None:
    print(f"[run] {label}: {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=ROOT)
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)


def main() -> int:
    check_asset_versions()
    check_dom_ids()

    js_files = [str(p.relative_to(ROOT)) for p in sorted((ROOT / "web" / "src").glob("*.js"))]
    for js_file in js_files:
        proc = subprocess.run(["node", "--check", js_file], cwd=ROOT)
        if proc.returncode != 0:
            return proc.returncode
    print(f"[ok] node --check passed for {len(js_files)} JS modules")

    test_files = [str(p.relative_to(ROOT)) for p in sorted((ROOT / "web" / "test").glob("*.test.mjs"))]
    run(["node", "--test", *test_files], "Node unit tests")
    run([sys.executable, "-m", "pytest", "tests/", "-q"], "Python pytest suite")
    run([sys.executable, "tools/check_web_parity.py"], "Python/Web ML parity")
    run([sys.executable, "tools/check_rules_parity.py"], "Python/Web rule parity")
    run([sys.executable, "tools/diagnose_model.py"], "Model diagnostics")
    run([sys.executable, "tools/eval_pipeline.py"], "End-to-end recognizer accuracy")
    print("\nALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
