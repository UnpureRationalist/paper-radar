"""Mock OpenAI-compatible server for testing the LLM path without an API key.

Run:  python scripts/mock_llm.py [port]
Then: PAPER_RADAR_LLM_BASE_URL=http://127.0.0.1:8765 DEEPSEEK_API_KEY=mock \
      python -m paper_radar digest --day 2026-12-10 --top 4 --no-fulltext
"""
import json
import re
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SUMMARY = """### 一句话
这篇 mock 论文把 KV cache 的换入换出做成了可抢占的流水线。

### 要解决的问题
现有 serving 系统在长上下文场景下显存不足，换出会阻塞 decode。

### 方法核心
- 把 KV cache 按 block 分片，支持异步换出。
- 用 SLO 感知的调度器决定换出顺序。

### 关键结果
- 在 8 张 H100 上，TTFT 降低 37%，吞吐提升 1.8x（mock 数据）。

### 为什么值得你关注
直接对应你关注的推理服务方向：显存瓶颈 + 调度策略都可能迁移到现有 vLLM 部署。

### 局限与疑点
- mock 数据，仅用于验证渲染链路。
"""

QA_ANSWER = "结论：现有工作主要从 KV cache 压缩、前缀复用和换出三个方向入手 [P1][P2]。以上为 mock 回答，用于验证引用渲染。"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # noqa: A003
        sys.stderr.write("[mock] " + fmt % args + "\n")

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        messages = body.get("messages") or []
        system = messages[0].get("content", "") if messages else ""
        user = messages[-1].get("content", "") if messages else ""

        if "打分" in system:
            indexes = [int(m) for m in re.findall(r'"i":\s*(\d+)', user)]
            scores = [
                {
                    "i": i,
                    "relevance": 4,
                    "novelty": 3,
                    "rigor": 4,
                    "impact": 4,
                    "clarity": 5,
                    "one_liner": f"模拟结论 #{i}：把调度与显存管理解耦。",
                    "why": "mock 理由：与推理服务方向直接相关，但实验规模需要核实。",
                    "risks": "mock 风险：仅在模拟器上验证。",
                }
                for i in indexes
            ]
            content = json.dumps({"scores": scores}, ensure_ascii=False)
        elif "检索词" in system:
            content = json.dumps({"terms": ["kv cache", "compression", "serving"]})
        elif "论文阅读助手" in system:
            content = QA_ANSWER
        elif "论文卡片" in system or "精读" in system:
            content = SUMMARY
        else:
            content = "### 一句话\nmock 默认回复。"

        payload = json.dumps(
            {
                "id": "mock",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": content}}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 80},
            },
            ensure_ascii=False,
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"mock LLM listening on http://127.0.0.1:{port}", flush=True)
    server.serve_forever()
