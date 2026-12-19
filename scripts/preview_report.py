"""Render a preview page for visual checks (lower half: worth list + score table)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from paper_radar.config import Config
from paper_radar.report import build_brief, render_html
from paper_radar.store import Store


def main(day: str, out: str, keep_focus: int = 0) -> None:
    cfg = Config.load()
    store = Store(cfg.db_path)
    brief = build_brief(day, store, cfg, {"generated_at": "preview"})
    brief["focus"] = brief["focus"][:keep_focus]
    html = render_html(brief)
    html = html.replace('<details class="table-wrap">', '<details class="table-wrap" open>')
    Path(out).write_text(html, encoding="utf-8")
    print("wrote", out, len(html), "bytes")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 0)
