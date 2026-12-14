"""Build docs/PROJECT_DOCUMENTATION.pdf and SVG diagrams with headless Chrome.

Usage (project root):
    python docs/build_docs.py --tests "110 passed, 1 skipped" [--chrome PATH]

* Injects Mermaid sources from docs/architecture_diagrams/*.mmd into the HTML template.
* Fills measured numbers from data/processed/{benchmark,evaluation}_report.json.
* Renders with Chrome (Mermaid loaded from jsDelivr, so network access is needed).
* Exports each rendered diagram to docs/architecture_diagrams/<name>.svg.
"""

from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
DIAGRAMS = DOCS / "architecture_diagrams"
TEMPLATE = DOCS / "source" / "PROJECT_DOCUMENTATION.html"
PROCESSED = ROOT / "data" / "processed"
CHROME_CANDIDATES = [
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "google-chrome", "chromium", "chromium-browser",
]


def find_chrome(explicit: str | None) -> str:
    for candidate in [explicit, *CHROME_CANDIDATES]:
        if candidate and (Path(candidate).exists() or shutil.which(candidate)):
            return candidate
    raise SystemExit("Chrome/Chromium not found; pass --chrome")


def table(rows: list[tuple[str, str]], headers: tuple[str, str] = ("Metric", "Value")) -> str:
    body = "".join(f"<tr><td>{html.escape(k)}</td><td>{html.escape(v)}</td></tr>" for k, v in rows)
    return f"<table><tr><th>{headers[0]}</th><th>{headers[1]}</th></tr>{body}</table>"


def bench_sections() -> tuple[str, str]:
    path = PROCESSED / "benchmark_report.json"
    if not path.exists():
        return "Run <code>scripts/benchmark_resources.py</code> to generate measurements.", ""
    r = json.loads(path.read_text())
    hw = r["hardware"]
    context = (
        f"Hardware: {hw['platform']}, {hw['logical_cores']} logical cores, {hw['total_memory_gb']} GB RAM, "
        f"Python {hw['python']}, torch {hw.get('torch')}, CUDA {'yes' if hw.get('cuda_available') else 'no'} "
        f"(embedding device: {r['model_load']['device']}). Workload: 3 sample PDFs, 20 queries, extractive mode."
    )
    rows = [
        ("Process RSS before model load", f"{r['baseline_rss_mb']} MB"),
        ("Embedding model load", f"{r['model_load']['seconds']} s, RSS {r['model_load']['rss_after_mb']} MB"),
    ]
    for t in r["embedding_throughput"]:
        rows.append((f"Embedding throughput, batch {t['batch_size']}",
                     f"{t['texts_per_second']} texts/s, mean CPU {t['mean_cpu_percent']}%"))
    ing = r["ingestion"]
    if isinstance(ing, dict):
        rows += [
            ("Ingestion (3 PDFs, %d pages → %d chunks)" % (ing["pages"], ing["chunks"]),
             f"{ing['seconds']} s total, {ing['embedding_seconds']} s embedding, {ing['chunks_per_second']} chunks/s"),
            ("Ingestion CPU / RSS after", f"mean {ing['mean_cpu_percent']}%, RSS {ing['rss_after_mb']} MB"),
        ]
    if isinstance(r.get("retrieval_latency"), dict):
        ret, chat = r["retrieval_latency"], r["chat_latency"]
        rows += [
            ("Retrieval latency (20 queries)", f"p50 {ret['p50_ms']} ms, p95 {ret['p95_ms']} ms"),
            ("End-to-end chat latency (extractive)", f"p50 {chat['p50_ms']} ms, p95 {chat['p95_ms']} ms"),
            ("Query-time process CPU", f"mean {r['query_cpu']['mean_cpu_percent']}%"),
        ]
        for name, stats in r.get("agent_latency", {}).items():
            rows.append((f"Agent {name.removeprefix('agent.')}", f"p50 {stats['p50_ms']} ms"))
    rows.append(("Peak process RSS", f"{r['peak_rss_mb']} MB"))
    return context, table(rows)


def eval_table() -> str:
    path = PROCESSED / "evaluation_report.json"
    if not path.exists():
        return "<p>Run <code>scripts/evaluate_rag.py</code> to generate metrics.</p>"
    r = json.loads(path.read_text())
    fmt = lambda v: "n/a" if v is None else str(v)  # noqa: E731
    rows = [
        ("Mode / corpus", f"{r['provider']} · {r['documents']} documents · {r['chunks']} chunks · top-k {r['top_k']} · min score {r['min_score']}"),
        ("Retrieval hit rate @k (12 questions)", fmt(r["retrieval_hit_rate_at_k"])),
        ("Mean reciprocal rank", fmt(r["mrr"])),
        ("Context keyword relevance", fmt(r["keyword_context_rate"])),
        ("Mean top-chunk cosine similarity", fmt(r["mean_top_similarity"])),
        ("Answer grounding score", fmt(r["grounding_score"])),
        ("Citation correctness", fmt(r["citation_correctness"])),
        ("Unsupported answer rate", fmt(r["unsupported_answer_rate"])),
        ("Abstention on out-of-corpus questions (3)", fmt(r["abstention_rate"])),
        ("Emergency precision / recall (15 cases)", f"{fmt(r['emergency_precision'])} / {fmt(r['emergency_recall'])}"),
        ("Emergency level accuracy", fmt(r["emergency_level_accuracy"])),
        ("Chat latency p50 / p95", f"{r['chat_latency']['p50_ms']} ms / {r['chat_latency']['p95_ms']} ms"),
        ("Process RSS during evaluation", f"{r['resources']['process_rss_mb']} MB"),
    ]
    return table(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tests", required=True, help='pytest summary, e.g. "110 passed, 1 skipped"')
    parser.add_argument("--chrome")
    args = parser.parse_args()
    chrome = find_chrome(args.chrome)

    page = TEMPLATE.read_text(encoding="utf-8")
    names = []
    for mmd in sorted(DIAGRAMS.glob("*.mmd")):
        names.append(mmd.stem)
        page = page.replace("{{DIAGRAM:%s}}" % mmd.stem, html.escape(mmd.read_text(encoding="utf-8"), quote=False))
    context, bench = bench_sections()
    passed = re.match(r"(\d+)", args.tests)
    page = (page.replace("{{DATE}}", dt.date.today().strftime("%d %B %Y"))
                .replace("{{TEST_COUNT}}", passed.group(1) if passed else args.tests)
                .replace("{{TEST_RESULT}}", html.escape(args.tests))
                .replace("{{BENCH_CONTEXT}}", context)
                .replace("{{BENCH_TABLE}}", bench)
                .replace("{{EVAL_TABLE}}", eval_table()))
    leftover = re.findall(r"\{\{[A-Z_:0-9a-z]+\}\}", page)
    if leftover:
        raise SystemExit(f"Unfilled placeholders: {leftover}")

    with tempfile.TemporaryDirectory() as tmp:
        rendered = Path(tmp) / "doc.html"
        rendered.write_text(page, encoding="utf-8")
        common = [chrome, "--headless=new", "--disable-gpu", "--no-first-run", "--hide-scrollbars",
                  "--run-all-compositor-stages-before-draw", "--virtual-time-budget=20000",
                  f"--user-data-dir={tmp}/profile"]
        pdf = DOCS / "PROJECT_DOCUMENTATION.pdf"
        subprocess.run([*common, "--no-pdf-header-footer", f"--print-to-pdf={pdf}", rendered.as_uri()],
                       check=True, capture_output=True, timeout=180)
        dom = subprocess.run([*common, "--dump-dom", rendered.as_uri()],
                             check=True, capture_output=True, text=True, timeout=180).stdout

    svgs = re.findall(r'<pre class="mermaid"[^>]*>(<svg.*?</svg>)</pre>', dom, flags=re.S)
    if len(svgs) != len(names):
        raise SystemExit(f"Rendered {len(svgs)} diagrams, expected {len(names)} (network access to jsDelivr?)")
    order = re.findall(r"\{\{DIAGRAM:([0-9a-z_]+)\}\}", TEMPLATE.read_text(encoding="utf-8"))
    for name, svg in zip(order, svgs):
        if 'xmlns="http://www.w3.org/2000/svg"' not in svg[:300]:
            svg = svg.replace("<svg", '<svg xmlns="http://www.w3.org/2000/svg"', 1)
        svg = svg.replace("<br>", "<br/>")
        (DIAGRAMS / f"{name}.svg").write_text(svg, encoding="utf-8")
    print(f"PDF: {pdf} ({pdf.stat().st_size // 1024} KB); SVG diagrams: {len(svgs)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
