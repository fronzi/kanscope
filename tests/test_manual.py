"""Every chapter of the user manual must run (docs/manual/src). The pykan chapter is skipped without pykan."""
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
CHAPTERS = sorted((ROOT / "docs" / "manual" / "src").glob("[0-9]*.py"))


@pytest.mark.slow
@pytest.mark.parametrize("chapter", CHAPTERS, ids=lambda p: p.stem)
def test_manual_chapter_runs(chapter, tmp_path):
    if "pykan" in chapter.stem and importlib.util.find_spec("kan") is None:
        pytest.skip("pykan not installed")
    from build_manual import run_chapter
    results = run_chapter(chapter, tmp_path)
    assert any(kind == "code" for kind, *_ in results)
