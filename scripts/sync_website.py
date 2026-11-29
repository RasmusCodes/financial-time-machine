"""Copy the terminal into the personal website: website/apps/financial-time-machine/ (+ page source and cover).

    python scripts/sync_website.py ../website

* web/ -> <website>/apps/financial-time-machine/ (tests excluded), with a content hash as version:
  - <script src="...js"> and <link href="...css"> get ?v=<hash>
  - relative ES-module imports inside .js files get ?v=<hash> (module URLs are cached by browsers)
  - window.FTM_ASSET_VERSION = "<hash>" is injected so the app appends it to data fetches
* site/financial-time-machine.md -> <website>/content/projects/financial-time-machine.md (iframe src ?v= updated)
* docs/figures/cover.png -> <website>/content/media/financial-time-machine/cover.png
"""
from __future__ import annotations

import hashlib
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SLUG = "financial-time-machine"


def content_hash(folder: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(folder.rglob("*")):
        if p.is_file() and "test" not in p.relative_to(folder).parts:
            h.update(p.relative_to(folder).as_posix().encode())
            h.update(p.read_bytes())
    return h.hexdigest()[:10]


def main():
    site = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else (ROOT.parent / "website").resolve()
    src = ROOT / "web"
    dst = site / "apps" / SLUG
    v = content_hash(src)
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("test", "*.md", "__pycache__"))
    imp = re.compile(r"""((?:import|export)[^'"]*?from\s*|import\s*\(\s*|import\s+)(['"])(\.{1,2}/[^'"?]+\.js)\2""")
    for js in dst.rglob("*.js"):
        txt = js.read_text(encoding="utf-8")
        new = imp.sub(lambda m: f"{m.group(1)}{m.group(2)}{m.group(3)}?v={v}{m.group(2)}", txt)
        if new != txt:
            js.write_text(new, encoding="utf-8")
    idx = dst / "index.html"
    html = idx.read_text(encoding="utf-8")
    html = re.sub(r'((?:src|href)="(?!https?:|//)[^"?]+\.(?:js|css))(\?v=[^"]*)?"', lambda m: f'{m.group(1)}?v={v}"', html)
    inject = f'<script>window.FTM_ASSET_VERSION="{v}";</script>'
    if "FTM_ASSET_VERSION" not in html:
        html = html.replace("</head>", f"{inject}\n</head>", 1)
    idx.write_text(html, encoding="utf-8")
    page_src = ROOT / "site" / f"{SLUG}.md"
    if page_src.exists():
        page = page_src.read_text(encoding="utf-8")
        page = re.sub(rf"/apps/{SLUG}/index\.html\?embed=1(&v=[0-9a-f]+)?", f"/apps/{SLUG}/index.html?embed=1&v={v}", page)
        (site / "content" / "projects" / f"{SLUG}.md").write_text(page, encoding="utf-8")
    media = site / "content" / "media" / SLUG
    media.mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / "docs" / "figures" / "cover.png", media / "cover.png")
    n = sum(1 for p in dst.rglob("*") if p.is_file())
    mb = sum(p.stat().st_size for p in dst.rglob("*") if p.is_file()) / 1e6
    print(f"synced {n} files ({mb:.1f} MB) to {dst} with version {v}")


if __name__ == "__main__":
    main()
