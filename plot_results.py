#!/usr/bin/env python3
"""수집한 vllm_bench.json(JSON Lines)으로 비교 차트와 요약표를 만든다.

    python plot_results.py --results ./results/<run-id>/results/vllm_bench.json \
                           --out-dir ./charts

산출물:
    quant-bench-ttft.png        동시성별 Median TTFT (로그 스케일)
    quant-bench-tpot.png        동시성별 Median TPOT
    quant-bench-throughput.png  동시성별 출력 토큰 처리량
    summary.md                  블로그에 그대로 붙일 수 있는 마크다운 표
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                        # noqa: E402

PALETTE = ["#4C6EF5", "#12B886", "#F08C00", "#E64980", "#7950F2"]


def short_label(model_id: str) -> str:
    """모델 ID에서 양자화 방식을 뽑아 짧은 라벨로 만든다."""
    name = model_id.split("/")[-1]
    for pattern, label in (
        (r"gptq.*int4|int4.*gptq", "GPTQ-Int4"),
        (r"awq", "AWQ-Int4"),
        (r"fp8", "FP8-dynamic"),
        (r"int8|w8a8", "INT8-W8A8"),
    ):
        if re.search(pattern, name, re.I):
            return label
    return "BF16"


def load_rows(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    if not rows:
        raise SystemExit(f"결과가 비어 있습니다: {path}")
    return rows


def pick(row: dict, *keys, default=0.0) -> float:
    for k in keys:
        if row.get(k) is not None:
            return float(row[k])
    return default


def grouped_bar(rows, labels, concs, value_fn, ylabel, title, out_path, fmt, logy=False):
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(concs))
    width = min(0.26, 0.8 / len(labels))
    offsets = np.linspace(-width * (len(labels) - 1) / 2, width * (len(labels) - 1) / 2, len(labels))

    for i, label in enumerate(labels):
        values = []
        for c in concs:
            match = [r for r in rows if short_label(r["model_id"]) == label
                     and int(r.get("max_concurrency") or 0) == c]
            values.append(value_fn(match[-1]) if match else 0.0)
        bars = ax.bar(x + offsets[i], values, width, label=label,
                      color=PALETTE[i % len(PALETTE)], edgecolor="none")
        top = max(values) if values else 1
        for bar, v in zip(bars, values):
            if v > 0:
                ax.text(bar.get_x() + bar.get_width() / 2,
                        v * 1.03 if logy else v + top * 0.015,
                        fmt.format(v), ha="center", va="bottom", fontsize=8, color="#495057")

    ax.set_xticks(x)
    ax.set_xticklabels([f"concurrency {c}" for c in concs])
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=13, pad=12)
    if logy:
        ax.set_yscale("log")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.legend(frameon=False, ncol=len(labels), loc="upper left")
    ax.margins(y=0.18)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"저장: {out_path}")


def write_summary(rows, labels, concs, out_path: Path, meta_path: Path | None) -> None:
    lines = ["| 모델 | 동시성 | Median TTFT (ms) | P99 TTFT (ms) | Median TPOT (ms) | Output tok/s | 총 소요(s) |",
             "|---|---|---|---|---|---|---|"]
    for label in labels:
        for c in concs:
            match = [r for r in rows if short_label(r["model_id"]) == label
                     and int(r.get("max_concurrency") or 0) == c]
            if not match:
                continue
            r = match[-1]
            lines.append(
                f"| {label} | {c} | {pick(r, 'median_ttft_ms', 'p50_ttft_ms'):,.1f} | "
                f"{pick(r, 'p99_ttft_ms'):,.1f} | {pick(r, 'median_tpot_ms', 'p50_tpot_ms'):,.1f} | "
                f"{pick(r, 'output_throughput', 'output_token_throughput'):,.1f} | "
                f"{pick(r, 'duration'):,.1f} |")

    if meta_path and meta_path.exists():
        lines += ["", "**엔진 메타(실측)**", "",
                  "| 모델 | GPU KV cache | 디스크상 가중치 |", "|---|---|---|"]
        for m in json.loads(meta_path.read_text()):
            lines.append(f"| {short_label(m['model_id'])} | {m.get('gpu_kv_cache', '-')} | "
                         f"{m.get('disk_gib', '-')} GiB |")

    out_path.write_text("\n".join(lines) + "\n")
    print(f"저장: {out_path}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True, help="vllm_bench.json 경로 (JSON Lines)")
    ap.add_argument("--out-dir", default="./charts")
    ap.add_argument("--title-suffix", default="Qwen2.5-7B-Instruct on NVIDIA L4")
    args = ap.parse_args()

    results_path = Path(args.results)
    rows = load_rows(results_path)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    concs = sorted({int(r.get("max_concurrency") or 0) for r in rows})
    order = {"BF16": 0, "FP8-dynamic": 1, "INT8-W8A8": 2, "GPTQ-Int4": 3, "AWQ-Int4": 4}
    labels = sorted({short_label(r["model_id"]) for r in rows}, key=lambda x: order.get(x, 99))
    print(f"모델 {len(labels)}종 × 동시성 {concs} = {len(rows)}건")

    grouped_bar(rows, labels, concs,
                lambda r: pick(r, "median_ttft_ms", "p50_ttft_ms"),
                "Median TTFT (ms, log scale)", f"Median TTFT by concurrency  ({args.title_suffix})",
                out_dir / "quant-bench-ttft.png", "{:.0f}", logy=True)
    grouped_bar(rows, labels, concs,
                lambda r: pick(r, "median_tpot_ms", "p50_tpot_ms"),
                "Median TPOT (ms)", f"Median TPOT by concurrency  ({args.title_suffix})",
                out_dir / "quant-bench-tpot.png", "{:.1f}")
    grouped_bar(rows, labels, concs,
                lambda r: pick(r, "output_throughput", "output_token_throughput"),
                "Output token throughput (tok/s)",
                f"Output token throughput by concurrency  ({args.title_suffix})",
                out_dir / "quant-bench-throughput.png", "{:.0f}")

    write_summary(rows, labels, concs, out_dir / "summary.md",
                  results_path.with_name("engine_meta.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
