"""Phase 6: the v2 dashboard pages render from the committed artifacts without errors."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("page", ["5_Quantum_Lab.py", "6_Router_Decisions.py", "7_Operations.py"])
def test_v2_pages_render(page, monkeypatch):
    monkeypatch.setenv("API_URL", "http://127.0.0.1:9")  # no API: pages must degrade gracefully
    at = AppTest.from_file(str(ROOT / "dashboard" / "pages" / page), default_timeout=60).run()
    assert not at.exception, at.exception
    assert at.title[0].value
