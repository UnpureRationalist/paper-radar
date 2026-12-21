"""Command line interface for Paper Radar."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import Config, write_default_config
from .fulltext import load_fulltext
from .llm import build_client
from .models import Paper, TIER_LABELS_ZH
from .pipeline import run_backfill, run_digest
from .qa import answer_question, format_answer
from .scoring import Scored
from .store import Store
from .summarize import deep_read
from .utils import log, resolve_day


def _setup_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001
            pass


def _open_path(path: str) -> None:
    try:
        if os.name == "nt":
            os.startfile(path)  # type: ignore[attr-defined]
        else:
            import webbrowser

            webbrowser.open("file://" + str(Path(path).resolve()))
    except Exception as exc:  # noqa: BLE001
        log(f"无法自动打开：{exc}")


# ---------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------
def cmd_digest(args: argparse.Namespace, cfg: Config) -> int:
    day = resolve_day(args.day, args.lag)
    result = run_digest(
        cfg,
        day,
        offline=args.offline,
        use_llm=not args.no_llm,
        with_fulltext=not args.no_fulltext,
        force=args.force,
        llm_top=args.top,
    )
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    if result.get("skipped"):
        print()
        print(f"=== {result['day']} 已有日报，跳过生成 ===")
        print(f"已存在：{result['paths']['html']}")
        return 0

    meta = result["meta"]
    shown_day = result["day"]
    print()
    print(f"=== {shown_day} · 论文雷达 ===")
    if shown_day != day:
        print(f"（{day} 尚无公告数据，已自动回退到 {shown_day}）")
    print(
        f"候选 {meta['candidates']} · 评分 {meta['scored']} · 全文 {meta['fulltext']} · "
        f"耗时 {meta['elapsed_sec']}s · 模型 {meta['llm_model']}"
    )
    print()
    for item in result["focus"]:
        print(f"  {item['rank']:>2}. [{item['score']:.2f}] {item['title']}")
        if item.get("one_liner"):
            print(f"      {item['one_liner']}")
    if result["worth"]:
        print()
        print("  也值得关注：")
        for item in result["worth"]:
            print(f"  {item['rank']:>2}. [{item['score']:.2f}] {item['title']}")
    print()
    print(f"HTML 报告：{result['paths']['html']}")
    print(f"JSON 数据：{result['paths']['json']}")
    if args.open or cfg.p("report.open_after", False):
        _open_path(result["paths"]["html"])
    return 0


def cmd_ask(args: argparse.Namespace, cfg: Config) -> int:
    store = Store(cfg.db_path)
    llm = build_client(cfg)
    use_llm = not args.no_llm
    if use_llm and not llm.available:
        log(f"LLM 不可用（{llm.reason_unavailable()}），使用抽取式回答")

    if args.interactive:
        history: List[Dict[str, str]] = []
        print("进入追问模式，输入 exit 退出。")
        while True:
            try:
                question = input("\n问> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not question or question.lower() in ("exit", "quit", "q"):
                break
            result = answer_question(
                store, cfg, question, paper_id=args.paper, k=args.k,
                llm=llm, use_llm=use_llm, history=history,
            )
            print()
            print(format_answer(result))
            history.append({"role": "user", "content": question})
            history.append({"role": "assistant", "content": result["answer"]})
        store.close()
        return 0

    if not args.question:
        print("请提供问题，或使用 --interactive", file=sys.stderr)
        return 2
    question = " ".join(args.question)
    result = answer_question(
        store, cfg, question, paper_id=args.paper, k=args.k, llm=llm, use_llm=use_llm
    )
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print()
        print(format_answer(result))
        print()
        print(f"检索词：{', '.join(result['terms'][:12])} · 模式：{result['mode']}")
    store.close()
    return 0


def cmd_show(args: argparse.Namespace, cfg: Config) -> int:
    store = Store(cfg.db_path)
    paper = store.get_paper(args.paper_id)
    if not paper:
        print(f"本地没有 {args.paper_id}，先运行 digest 或用完整 arXiv ID。", file=sys.stderr)
        store.close()
        return 1
    rows = store.conn.execute(
        "SELECT * FROM scores WHERE paper_id=? ORDER BY day DESC LIMIT 1", (args.paper_id,)
    ).fetchall()
    print()
    print(paper["title"])
    print(f"arXiv:{paper['id']} · {paper['primary_category']} · {paper['published']}")
    print(f"作者：{', '.join(paper['authors'][:6])}{' et al.' if len(paper['authors']) > 6 else ''}")
    if paper.get("code_url"):
        print(f"代码：{paper['code_url']}")
    print()
    print("摘要：")
    print(paper["abstract"])
    if rows:
        row = dict(rows[0])
        dims = json.loads(row.get("dims") or "{}")
        print()
        print(
            f"评分（{row['day']}）：综合 {row['final']:.2f} · "
            + " · ".join(f"{k} {v:.2f}" for k, v in dims.items())
        )
        if row.get("one_liner"):
            print(f"一句话：{row['one_liner']}")
        if row.get("risks"):
            print(f"疑点：{row['risks']}")

    summary = store.get_summary(args.paper_id)
    if args.deep:
        llm = build_client(cfg)
        paper_obj = Paper.from_dict(paper)
        fulltext = load_fulltext(cfg, paper_obj)
        summary = deep_read(cfg, llm, paper_obj, fulltext)
    if summary:
        print()
        print("--- 解读 ---")
        print(summary)
    store.close()
    return 0


def cmd_list(args: argparse.Namespace, cfg: Config) -> int:
    day = resolve_day(args.day, args.lag)
    store = Store(cfg.db_path)
    rows = store.get_day_scores(day)
    if not rows and args.day is None:
        latest = store.stats().get("latest_day")
        if latest:
            day = latest
            rows = store.get_day_scores(day)
    if not rows:
        print(f"{day} 没有数据。可用日期：{store.stats().get('latest_day') or '无'}", file=sys.stderr)
        store.close()
        return 1
    limit = args.limit or 20
    print(f"{day} · 共 {len(rows)} 篇，显示前 {min(limit, len(rows))} 篇")
    for row in rows[:limit]:
        tier = TIER_LABELS_ZH.get(row.get("tier", "rest"), "候选")
        print(f"{row['rank']:>3}. [{row['final']:.2f}] ({tier}) {row['title']}  [{row['paper_id']}]")
    store.close()
    return 0


def cmd_feedback(args: argparse.Namespace, cfg: Config) -> int:
    store = Store(cfg.db_path)
    if args.rating not in ("up", "down"):
        print("--rating 只能是 up 或 down", file=sys.stderr)
        store.close()
        return 2
    store.add_feedback(args.paper_id, args.rating, note=args.note or "", day=resolve_day(args.day, args.lag))
    counts = store.feedback_counts().get(args.paper_id, {})
    print(f"已记录：{args.paper_id} -> {args.rating}（累计 up {counts.get('up',0)} / down {counts.get('down',0)}）")
    store.close()
    return 0


def cmd_stats(args: argparse.Namespace, cfg: Config) -> int:
    store = Store(cfg.db_path)
    stats = store.stats()
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    rows = store.conn.execute("SELECT day, status, meta FROM runs ORDER BY day DESC LIMIT 5").fetchall()
    if rows:
        print("\n最近运行：")
        for row in rows:
            meta = json.loads(row["meta"] or "{}")
            effective = meta.get("effective_day") or row["day"]
            print(
                f"  {row['day']} {row['status']} -> {effective} "
                f"candidates={meta.get('candidates')} llm={meta.get('llm_model')}"
            )
    store.close()
    return 0


def cmd_fetch(args: argparse.Namespace, cfg: Config) -> int:
    from .fetch_arxiv import fetch_day
    from .fetch_hf import fetch_signals

    day = resolve_day(args.day, args.lag)
    papers = fetch_day(cfg, day, offline=args.offline, force=args.force)
    signals = fetch_signals(cfg, day, offline=args.offline, force=args.force)
    print(f"{day}: {len(papers)} 篇论文，{len(signals)} 条 HF 信号")
    return 0


def cmd_backfill(args: argparse.Namespace, cfg: Config) -> int:
    result = run_backfill(
        cfg,
        days=args.days,
        end_day=args.end,
        offline=args.offline,
        use_llm=not args.no_llm,
        with_fulltext=not args.no_fulltext,
        llm_top=args.top,
        force=args.force,
    )
    if args.publish:
        from .site import build_site

        out = Path(args.publish)
        if not out.is_absolute():
            out = cfg.root / out
        entries = build_site(cfg.reports_dir, out, cfg=cfg)
        result["site"] = str(out)
        result["site_days"] = len(entries)

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    print()
    print("回溯完成：新生成 %s 期，已有 %s 期" % (len(result["days"]), len(result.get("existing", []))))
    for day in result["days"]:
        print("  ✓", day)
    if result.get("existing"):
        print("  已有（跳过）：" + ", ".join(result["existing"]))
    if result["skipped"]:
        print("跳过（无数据）：" + ", ".join(result["skipped"]))
    if result["failed"]:
        print("失败：" + ", ".join(result["failed"]))
    if args.publish:
        print("站点：%s" % result["site"])
    return 0


def cmd_publish(args: argparse.Namespace, cfg: Config) -> int:
    from .site import build_site

    out = Path(args.out) if args.out else (cfg.root / "site")
    if not out.is_absolute():
        out = cfg.root / out
    entries = build_site(
        cfg.reports_dir,
        out,
        cfg=cfg,
        repo_url=args.repo_url or "https://github.com/UnpureRationalist/paper-radar",
        keep_days=args.prune_days or 0,
    )
    print(
        json.dumps(
            {
                "site": str(out),
                "days": len(entries),
                "latest": entries[0]["day"] if entries else "",
                "index": str(out / "index.html"),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def cmd_init(args: argparse.Namespace, cfg: Config) -> int:
    target = Path(args.dir or ".") / "config.yaml"
    if target.exists() and not args.force:
        print(f"{target} 已存在（加 --force 覆盖）")
        return 1
    write_default_config(target)
    print(f"已写入 {target}。下一步：设置 DEEPSEEK_API_KEY，然后运行 `python -m paper_radar digest`")
    return 0


# ---------------------------------------------------------------------------
# parser
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="paper_radar",
        description="Paper Radar · 每天从 arXiv 里挑出与你方向最相关的论文，并支持溯源追问",
    )
    parser.add_argument("--config", help="配置文件路径（默认 ./config.yaml）")
    sub = parser.add_subparsers(dest="command")

    def add_day(p: argparse.ArgumentParser) -> None:
        p.add_argument("-d", "--day", help="目标日期 YYYY-MM-DD（默认今天）")
        p.add_argument("--lag", type=int, default=0, help="往前推几天，例如 2 表示 T+2")

    d = sub.add_parser("digest", help="抓取 + 排序 + 摘要 + 生成日报")
    add_day(d)
    d.add_argument("--offline", action="store_true", help="只用本地缓存")
    d.add_argument("--force", action="store_true", help="忽略缓存重新抓取")
    d.add_argument("--no-llm", action="store_true", help="只用规则排序与抽取式摘要")
    d.add_argument("--no-fulltext", action="store_true", help="不抓全文")
    d.add_argument("--top", type=int, help="送 LLM 精评的篇数上限")
    d.add_argument("--json", action="store_true", help="输出 JSON（给 agent 用）")
    d.add_argument("--open", action="store_true", help="生成后打开 HTML")

    a = sub.add_parser("ask", help="对已索引论文做溯源问答")
    a.add_argument("question", nargs="*", help="问题")
    a.add_argument("--paper", help="只在某篇论文内检索")
    a.add_argument("-k", type=int, default=8, help="引用片段数")
    a.add_argument("--no-llm", action="store_true", help="只返回检索证据")
    a.add_argument("--json", action="store_true")
    a.add_argument("--interactive", action="store_true", help="多轮追问")

    s = sub.add_parser("show", help="查看单篇论文与已存解读")
    s.add_argument("paper_id")
    s.add_argument("--deep", action="store_true", help="基于全文重新生成深读笔记")

    l = sub.add_parser("list", help="列出某天的排名")
    add_day(l)
    l.add_argument("--limit", type=int, default=20)

    f = sub.add_parser("feedback", help="记录喜欢/不喜欢，用于后续调权重")
    f.add_argument("paper_id")
    f.add_argument("--rating", required=True, choices=["up", "down"])
    f.add_argument("--note", default="")
    add_day(f)

    sub.add_parser("stats", help="本地库统计")

    fe = sub.add_parser("fetch", help="只抓取，不排序")
    add_day(fe)
    fe.add_argument("--offline", action="store_true")
    fe.add_argument("--force", action="store_true")

    i = sub.add_parser("init", help="生成默认 config.yaml")
    i.add_argument("--dir", default=".")
    i.add_argument("--force", action="store_true")

    b = sub.add_parser("backfill", help="回溯最近若干天，逐日生成日报（可一次补齐一周）")
    b.add_argument("--days", type=int, default=7, help="生成多少期日报（默认 7）")
    b.add_argument("--end", help="结束日期 YYYY-MM-DD（默认今天）")
    b.add_argument("--offline", action="store_true")
    b.add_argument("--no-llm", action="store_true")
    b.add_argument("--no-fulltext", action="store_true")
    b.add_argument("--top", type=int)
    b.add_argument("--force", action="store_true", help="忽略已有日报，强制重新生成")
    b.add_argument("--json", action="store_true")
    b.add_argument("--publish", nargs="?", const="site", default=None, help="同时重建静态站点")

    p = sub.add_parser("publish", help="把已生成的日报汇总为静态站点（GitHub Pages）")
    p.add_argument("--out", help="输出目录（默认项目根目录下的 site/）")
    p.add_argument("--prune-days", type=int, default=0, help="只保留最近 N 天的报告（0 = 全保留）")
    p.add_argument("--repo-url", default="", help="站点上展示的仓库地址")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    _setup_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = Config.load(args.config)

    if not args.command:
        parser.print_help()
        return 0

    handlers = {
        "digest": cmd_digest,
        "ask": cmd_ask,
        "show": cmd_show,
        "list": cmd_list,
        "feedback": cmd_feedback,
        "stats": cmd_stats,
        "fetch": cmd_fetch,
        "backfill": cmd_backfill,
        "publish": cmd_publish,
        "init": cmd_init,
    }
    try:
        return handlers[args.command](args, cfg)
    except KeyboardInterrupt:
        print("\n已中断", file=sys.stderr)
        return 130
    except Exception as exc:  # noqa: BLE001
        log(f"失败：{exc}")
        if os.environ.get("PAPER_RADAR_DEBUG"):
            raise
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
