"""ADR-06: the README's results, status and provenance blocks are generated from the committed artifacts."""

from pfo.reports import readme as R


def test_readme_matches_the_artifacts():
    text = R.README.read_text(encoding="utf-8").replace("\r\n", "\n")
    assert R.apply(text, R.generate()) == text, "README.md is out of date: run `pfo-readme` (.\\tasks.ps1 readme)"


def test_generation_is_idempotent_and_keeps_hand_written_text():
    doc = ("intro\n<!-- BEGIN GENERATED: highlights (x) -->\n<!-- END GENERATED: highlights -->\n"
           "<!-- BEGIN GENERATED: results (x) -->\nSTALE-TEXT\n<!-- END GENERATED: results -->\nmiddle\n"
           "<!-- BEGIN GENERATED: status (x) -->\n<!-- END GENERATED: status -->\n"
           "<!-- BEGIN GENERATED: provenance (x) -->\n<!-- END GENERATED: provenance -->\noutro\n")
    once = R.apply(doc, R.generate())
    assert R.apply(once, R.generate()) == once
    assert once.startswith("intro\n") and "\nmiddle\n" in once and once.endswith("outro\n") and "STALE-TEXT" not in once
