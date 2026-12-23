"""Keep the committed paper tables and headline numbers reproducible offline."""

import json
import re
from pathlib import Path

import pytest

from ebrag.benchmarks.experiments.c4_render_tables import RENDERERS

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("source", RENDERERS)
def test_committed_table_matches_report(source):
    destination, render = RENDERERS[source]
    report = json.loads((ROOT / "reports" / source).read_text(encoding="utf-8"))
    expected = (ROOT / "paper" / "results" / destination).read_bytes()
    assert render(report).encode("utf-8") == expected, destination


def retrieval_report():
    return json.loads(
        (ROOT / "reports" / "c4_retrieval_realism.json").read_text(encoding="utf-8")
    )


def test_readme_retrieval_headline_matches_report():
    report = retrieval_report()
    assert report["n_corpus_passages"] == 100
    assert report["k"] == 5
    assert f"{report['retrieval']['recall_at_k']:.2f}" == "0.87"
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "corpus=100, k=5, recall@k=0.87" in readme


@pytest.mark.parametrize(
    ("detector", "flag", "precision", "latency"),
    [
        ("cross_encoder_nli", "0.43", "0.85", "0.16"),
        ("llm_bare", "0.09", "0.93", "4.05"),
        ("llm_answer_relevant", "0.08", "0.89", "5.21"),
    ],
)
def test_readme_detector_numbers_match_report(detector, flag, precision, latency):
    report = retrieval_report()
    metrics = report["by_detector"][detector]["metrics"]
    assert f"{metrics['conflict_flag_rate']:.2f}" == flag
    assert f"{metrics['precision_on_gold']:.2f}" == precision
    assert f"{metrics['mean_latency_s']:.2f}" == latency
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    values = re.escape(f"flag={flag} prec@gold={precision} latency={latency}s")
    assert re.search(
        rf"^\s*{re.escape(detector)}\s+{values}$", readme, flags=re.MULTILINE
    )
