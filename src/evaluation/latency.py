"""Latency statistics per pipeline stage, from benchmark runs or from the JSON log."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

# display order; anything else is listed after these
STAGES = (
    "embed_ms", "search_ms", "bm25_ms", "rerank_ms",
    "llm_prompt_ms", "llm_generation_ms", "llm_ms", "total_ms",
)


@dataclass(frozen=True)
class Stats:
    count: int
    median: float
    p95: float
    max: float


def percentile(values: Iterable[float], q: float) -> float:
    """Nearest-rank percentile: always one of the measured values. q in (0, 100]."""
    ordered = sorted(values)
    if not ordered:
        raise ValueError("no values")
    if not 0 < q <= 100:
        raise ValueError("q must be in (0, 100]")
    return ordered[math.ceil(q / 100 * len(ordered)) - 1]


def median(values: Iterable[float]) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("no values")
    mid = len(ordered) // 2
    return ordered[mid] if len(ordered) % 2 else (ordered[mid - 1] + ordered[mid]) / 2


def stats(values: Iterable[float]) -> Stats:
    values = list(values)
    return Stats(len(values), median(values), percentile(values, 95), max(values))


def stage_stats(samples: Iterable[Mapping[str, float]]) -> dict[str, Stats]:
    """Stats for every stage that appears in at least one sample."""
    by_stage: dict[str, list[float]] = defaultdict(list)
    for sample in samples:
        for stage, value in sample.items():
            if isinstance(value, (int, float)):
                by_stage[stage].append(float(value))
    order = {s: i for i, s in enumerate(STAGES)}
    names = sorted(by_stage, key=lambda s: (order.get(s, len(STAGES)), s))
    return {name: stats(by_stage[name]) for name in names}


def read_log(path: str | Path) -> list[dict]:
    """JSON lines from LOG_FILE. Lines that aren't JSON objects are skipped."""
    events = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(entry, dict):
            events.append(entry)
    return events


@dataclass
class LogSummary:
    requests: dict[str, Stats]  # "POST /ask" -> duration stats
    request_status: dict[str, dict[int, int]]  # "POST /ask" -> {200: 12, 404: 1}
    answer_stages: dict[str, Stats]
    retrieval_stages: dict[str, Stats]
    abstained_without_llm: int


def summarize_log(events: Iterable[Mapping]) -> LogSummary:
    durations: dict[str, list[float]] = defaultdict(list)
    status: dict[str, dict[int, int]] = defaultdict(lambda: defaultdict(int))
    answers: list[dict] = []
    retrievals: list[dict] = []
    abstained = 0
    for e in events:
        event = e.get("event")
        if event == "request":
            # paths with a filename in them are grouped together
            path = "/documents/{filename}" if str(e.get("path", "")).startswith("/documents/") else e.get("path")
            key = f"{e.get('method')} {path}"
            durations[key].append(float(e.get("duration_ms", 0)))
            status[key][int(e.get("status", 0))] += 1
        elif event == "answer":
            answers.append({**e.get("timings_ms", {}), "total_ms": e.get("total_ms", 0)})
        elif event == "retrieve":
            retrievals.append({**e.get("timings_ms", {}), "total_ms": e.get("total_ms", 0)})
        elif event == "abstain":
            abstained += 1
    return LogSummary(
        requests={k: stats(v) for k, v in sorted(durations.items())},
        request_status={k: dict(sorted(v.items())) for k, v in sorted(status.items())},
        answer_stages=stage_stats(answers),
        retrieval_stages=stage_stats(retrievals),
        abstained_without_llm=abstained,
    )


def format_table(rows: Mapping[str, Stats], unit: str = "ms") -> str:
    """Plain text table; ms values of 1000 or more are shown in seconds."""

    def fmt(v: float) -> str:
        if unit == "ms" and v >= 1000:
            return f"{v / 1000:.2f} s"
        return f"{v:.1f} {unit}".rstrip()

    width = max([len(k) for k in rows] + [5])
    lines = [f"{'stage':<{width}}  {'n':>4}  {'median':>10}  {'p95':>10}  {'max':>10}"]
    for name, s in rows.items():
        lines.append(f"{name:<{width}}  {s.count:>4}  {fmt(s.median):>10}  {fmt(s.p95):>10}  {fmt(s.max):>10}")
    return "\n".join(lines)
