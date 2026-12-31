"""List each page in sitemap.xml under its real address (project.post-render in _quarto.yml).

Quarto writes folder/index.html there, while the page's own canonical link says folder/. Search
engines then see two addresses for one page.
"""

import os
from pathlib import Path

sitemap = Path(os.environ["QUARTO_PROJECT_OUTPUT_DIR"]) / "sitemap.xml"
if sitemap.exists():
    sitemap.write_text(sitemap.read_text().replace("/index.html</loc>", "/</loc>"))
