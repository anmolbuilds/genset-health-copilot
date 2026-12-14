"""Inline core.js and the exported model into web/index.html (single self-contained file)."""
from pathlib import Path
root = Path(__file__).resolve().parents[1]
html = (root / "web/index.src.html").read_text()
html = html.replace("/*CORE*/", (root / "web/core.js").read_text().replace("</script", "<\\/script"))
html = html.replace("/*MODEL*/", (root / "models/genset_models.json").read_text())
(root / "web/index.html").write_text(html)
print("web/index.html", len(html) // 1024, "KB")
