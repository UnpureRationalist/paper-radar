"""Dev helper: inspect score distribution and topic coverage for a day."""
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from paper_radar.config import Config
from paper_radar.store import Store


def main(day: str) -> None:
    cfg = Config.load()
    store = Store(cfg.db_path)
    rows = store.get_day_scores(day)
    if not rows:
        print("no data for", day)
        return
    finals = [r["final"] for r in rows]
    print(f"day={day} n={len(rows)}")
    print(f"final: min={min(finals):.3f} p50={statistics.median(finals):.3f} max={max(finals):.3f}")
    qs = sorted(finals)
    for q in (0.5, 0.75, 0.9, 0.95, 0.99):
        print(f"  p{int(q*100)}={qs[int(q*(len(qs)-1))]:.3f}")

    for dim in ("relevance", "novelty", "rigor", "impact", "clarity"):
        vals = [r["dims"].get(dim, 0) for r in rows]
        print(f"{dim:10s} mean={statistics.mean(vals):.3f} p90={sorted(vals)[int(0.9*(len(vals)-1))]:.3f}")

    topic_counts = {}
    for row in rows:
        for t in row.get("topics") or []:
            topic_counts[t] = topic_counts.get(t, 0) + 1
    print("topics:")
    for name, count in sorted(topic_counts.items(), key=lambda kv: -kv[1]):
        print(f"  {count:4d}  {name}")

    tiers = {}
    for row in rows:
        tiers[row["tier"]] = tiers.get(row["tier"], 0) + 1
    print("tiers:", tiers)
    print("top 8:")
    for row in rows[:8]:
        print(f"  {row['rank']:>2} {row['final']:.3f} {row['title'][:90]}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "2026-12-10")
