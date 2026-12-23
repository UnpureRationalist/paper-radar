"""Offline smoke tests for the ranking, storage and rendering primitives."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from paper_radar.config import Config
from paper_radar.features import Features, Lexicon, compute_features, detect_venue, extract_code_url
from paper_radar.llm_cache import LLMCache
from paper_radar.models import Paper, Score
from paper_radar.pipeline import existing_report_meta
from paper_radar.qa import base_terms
from paper_radar.report import mini_md
from paper_radar.scoring import Scored, assign_tiers, llm_rubric
from paper_radar.store import Store
from paper_radar.summarize import summarize_papers
from paper_radar.utils import chunk_text, mathify, mathify_html, resolve_day


INFRA_ABSTRACT = (
    "We present a serving system for large language models that reduces KV cache memory by 4x "
    "using paged attention and continuous batching. On 8 H100 GPUs we improve throughput by 1.8x "
    "and cut time-to-first-token by 37% versus vLLM, with an ablation over cache eviction policies. "
    "Code is available at https://github.com/example/kvserve."
)
MED_ABSTRACT = (
    "We study hippocampal segmentation in rodent MRI. A convolutional network is trained on 120 scans "
    "and improves Dice score by 2 points over the U-Net baseline in a single-site evaluation."
)


def make_paper(pid="2612.00001", title="KV cache serving", abstract=INFRA_ABSTRACT, **kw):
    return Paper(id=pid, title=title, abstract=abstract, categories=["cs.DC"], primary_category="cs.DC", **kw)


class RankingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = Config.load()
        cls.lex = Lexicon(cls.cfg)

    def test_weights_normalised(self):
        weights = self.cfg.weights
        self.assertAlmostEqual(sum(weights.values()), 1.0, places=6)

    def test_relevance_prefers_infra_over_medical(self):
        infra = compute_features(make_paper(), self.lex, self.cfg)
        med = compute_features(
            make_paper(pid="2612.00002", title="Hippocampal segmentation", abstract=MED_ABSTRACT),
            self.lex,
            self.cfg,
        )
        self.assertGreater(infra.dims["relevance"], med.dims["relevance"])
        self.assertGreater(infra.dims["relevance"], 0.5)
        self.assertLess(med.dims["relevance"], 0.2)

    def test_code_and_venue_detection(self):
        paper = make_paper(comment="Accepted at OSDI 2026")
        self.assertIn("github.com", extract_code_url(paper))
        self.assertEqual(detect_venue(paper, self.cfg.p("scoring.venues", [])), "OSDI")

    def test_heuristic_final_in_range(self):
        features = compute_features(make_paper(), self.lex, self.cfg)
        score = __import__("paper_radar.features", fromlist=["heuristic_score"]).heuristic_score(
            features.dims, self.cfg.weights, make_paper(), self.cfg
        )
        self.assertGreaterEqual(score, 0.0)
        self.assertLessEqual(score, 1.0)

    def test_tiers(self):
        scored = []
        for i in range(20):
            value = round(0.95 - i * 0.03, 3)
            scored.append(
                Scored(
                    paper=make_paper(pid="2612.%05d" % i),
                    features=Features(dims={}),
                    score=Score(paper_id="2612.%05d" % i, day="2026-01-01", final=value),
                )
            )
        assign_tiers(scored, self.cfg)
        tiers = [s.score.tier for s in scored]
        self.assertEqual(tiers.count("focus"), 5)
        self.assertEqual(tiers.count("worth"), 12)
        self.assertEqual(scored[0].score.rank, 1)


class TextTests(unittest.TestCase):
    def test_chunk_text_splits_long_text(self):
        text = ("Sentence about KV cache and serving. " * 200).strip()
        chunks = chunk_text(text, size=600, overlap=100)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(c) <= 800 for c in chunks))

    def test_mini_md(self):
        html = mini_md("### 一句话\n这是 **重点**。\n\n- a\n- b")
        self.assertIn("<h4>一句话</h4>", html)
        self.assertIn("<strong>重点</strong>", html)
        self.assertIn("<li>a</li>", html)

    def test_terms_include_glossary_expansion(self):
        terms = base_terms("KV cache 压缩有哪些方法")
        self.assertIn("compression", terms)
        self.assertIn("cache", terms)
        self.assertNotIn("缩有", terms)

    def test_resolve_day(self):
        self.assertEqual(resolve_day("2026-12-10", 2), "2026-12-08")

    def test_mathify(self):
        self.assertEqual(mathify("$N_F M_{\\mathrm{gpu}}$"), "\\(N_F M_{\\mathrm{gpu}}\\)")
        self.assertEqual(mathify("M$^2$-Merge"), "M\\(^2\\)-Merge")
        self.assertEqual(mathify("$α$-Smith"), "\\(α\\)-Smith")
        self.assertEqual(mathify("$$x^2$$"), "\\[x^2\\]")
        currency = "price $4.79/H100-h and $0.10/instance"
        self.assertEqual(mathify(currency), currency)

    def test_mathify_html_skips_scripts(self):
        html = '<p>cost $4.79 and $0.10</p><p>$x^2$</p><script>var a="$x$";</script>'
        out = mathify_html(html)
        self.assertIn("cost $4.79 and $0.10", out)
        self.assertIn("\\(x^2\\)", out)
        self.assertIn('var a="$x$";', out)


class StoreTests(unittest.TestCase):
    def test_fts_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp) / "test.db")
            store.save_chunks(
                "2612.00001",
                [
                    {"section": "Abstract", "text": "We reduce KV cache memory with paged attention."},
                    {"section": "Results", "text": "Throughput improves by 1.8x on H100 clusters."},
                ],
            )
            hits = store.search_chunks(["cache", "throughput"], limit=5)
            self.assertTrue(hits)
            self.assertEqual(hits[0]["paper_id"], "2612.00001")
            store.close()

    def test_feedback_counters(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp) / "test.db")
            store.add_feedback("2612.00001", "up", note="useful")
            store.add_feedback("2612.00001", "down")
            counts = store.feedback_counts()["2612.00001"]
            self.assertEqual(counts, {"up": 1, "down": 1})
            store.close()


class FakeLLM:
    def __init__(self, cache):
        self.available = True
        self.cache = cache
        self.prompt_version = "test"
        self.calls = 0

    def model_for(self, role):
        return "fake-model"

    def chat(self, messages, role="scoring", max_tokens=None, json_mode=False):
        self.calls += 1
        return "### 要解决的问题\nfake summary"

    def chat_json(self, messages, role="scoring", max_tokens=None):
        self.calls += 1
        return {
            "scores": [
                {
                    "i": 1,
                    "relevance": 4,
                    "novelty": 3,
                    "rigor": 4,
                    "impact": 4,
                    "clarity": 4,
                    "one_liner": "fake",
                }
            ]
        }


class LLMCacheTests(unittest.TestCase):
    def test_cache_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = LLMCache(Path(tmp) / "llm")
            key = cache.make_key("scoring", "p1", {"x": 1})
            self.assertIsNone(cache.get(key))
            cache.put(key, {"dims": {"relevance": 4}, "one_liner": "x"})
            self.assertEqual(cache.get(key)["one_liner"], "x")
            self.assertEqual(cache.hits, 1)
            self.assertEqual(cache.misses, 1)

    def test_scoring_uses_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config.load()
            cache = LLMCache(Path(tmp) / "llm")
            llm = FakeLLM(cache)
            papers = [make_paper()]
            first = llm_rubric(cfg, llm, papers, limit=1)
            second = llm_rubric(cfg, llm, papers, limit=1)
            self.assertEqual(llm.calls, 1)
            self.assertEqual(first, second)

    def test_only_selected_tiers_get_llm_summaries(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config.load()
            cache = LLMCache(Path(tmp) / "llm")
            llm = FakeLLM(cache)
            p1 = make_paper(pid="2612.00001")
            p2 = make_paper(pid="2612.00002", title="second paper")
            out = summarize_papers(
                cfg, llm, [p1, p2], {}, {}, {}, use_llm=True, llm_ids={p1.id}
            )
            self.assertEqual(llm.calls, 1)
            self.assertIn(p1.id, out)
            self.assertIn(p2.id, out)


class SiteTests(unittest.TestCase):
    def test_build_site_copies_reports_and_builds_index(self):
        from paper_radar.site import build_site

        with tempfile.TemporaryDirectory() as tmp:
            reports = Path(tmp) / "reports"
            day_dir = reports / "2026" / "01" / "02"
            day_dir.mkdir(parents=True)
            (day_dir / "brief.html").write_text("<html>ok</html>", encoding="utf-8")
            (day_dir / "meta.json").write_text(
                json.dumps(
                    {
                        "generated_at": "x",
                        "candidates": 3,
                        "focus_count": 1,
                        "worth_count": 0,
                        "top": [{"rank": 1, "title": "T", "score": 0.5}],
                    }
                ),
                encoding="utf-8",
            )
            site = Path(tmp) / "site"
            entries = build_site(reports, site)
            self.assertEqual(entries[0]["day"], "2026-01-02")
            self.assertTrue((site / "index.html").exists())
            self.assertTrue((site / "latest.html").exists())
            self.assertTrue((site / "reports" / "2026" / "01" / "02" / "brief.html").exists())
            self.assertTrue((site / "favicon.svg").exists())
            self.assertTrue((site / "favicon.ico").exists())
            self.assertTrue((site / "backtotop.js").exists())
            self.assertIn("reports/2026/01/02/brief.html", (site / "latest.html").read_text(encoding="utf-8"))
            self.assertIn('rel="icon"', (site / "index.html").read_text(encoding="utf-8"))

    def test_pagination_and_back_link(self):
        from paper_radar.site import build_site

        with tempfile.TemporaryDirectory() as tmp:
            reports = Path(tmp) / "reports"
            for day in ("2026-01-03", "2026-01-02", "2026-01-01"):
                year, month, day_num = day.split("-")
                day_dir = reports / year / month / day_num
                day_dir.mkdir(parents=True)
                (day_dir / "brief.html").write_text(
                    '<!doctype html><html><head><title>x</title></head>'
                    '<body><div class="page">old report</div></body></html>',
                    encoding="utf-8",
                )
                (day_dir / "meta.json").write_text(
                    json.dumps(
                        {
                            "generated_at": "x",
                            "candidates": 3,
                            "focus_count": 1,
                            "worth_count": 0,
                            "top": [{"rank": 1, "title": "T", "score": 0.5}],
                        }
                    ),
                    encoding="utf-8",
                )

            cfg = Config.load()
            cfg.set("report.archive_page_size", 2)
            site = Path(tmp) / "site"
            entries = build_site(reports, site, cfg=cfg)
            self.assertEqual(len(entries), 3)

            index = (site / "index.html").read_text(encoding="utf-8")
            self.assertIn("page/2/index.html", index)
            self.assertIn("reports/2026/01/03/brief.html", index)
            self.assertNotIn("reports/2026/01/01/brief.html", index)

            page2 = (site / "page" / "2" / "index.html").read_text(encoding="utf-8")
            self.assertIn("../../reports/2026/01/01/brief.html", page2)
            self.assertIn("../../index.html", page2)
            self.assertIn("第 2 / 2 页", page2)

            report_html = (site / "reports" / "2026" / "01" / "03" / "brief.html").read_text(encoding="utf-8")
            self.assertIn("返回首页", report_html)
            self.assertIn('rel="icon"', report_html)
            self.assertIn("backtotop.js", report_html)
            self.assertIn("mathjax@3", report_html)


class SkipLogicTests(unittest.TestCase):
    def test_existing_report_rules(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config.load()
            cfg.set("report.dir", str(Path(tmp) / "reports"))
            day = "2026-01-03"
            report_dir = Path(cfg.reports_dir) / "2026" / "01" / "03"
            report_dir.mkdir(parents=True)
            (report_dir / "brief.html").write_text("x", encoding="utf-8")

            (report_dir / "meta.json").write_text(
                json.dumps({"llm_model": "deepseek-chat"}), encoding="utf-8"
            )
            self.assertIsNotNone(existing_report_meta(cfg, day, llm_available=True))
            self.assertIsNone(existing_report_meta(cfg, day, llm_available=True, force=True))

            (report_dir / "meta.json").write_text(
                json.dumps({"llm_model": "heuristic"}), encoding="utf-8"
            )
            self.assertIsNone(existing_report_meta(cfg, day, llm_available=True))
            self.assertIsNotNone(existing_report_meta(cfg, day, llm_available=False))

            (report_dir / "brief.html").unlink()
            self.assertIsNone(existing_report_meta(cfg, day, llm_available=False))


if __name__ == "__main__":
    unittest.main()
