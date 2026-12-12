"""Exercise the offline quick start as published."""

import doctest
from pathlib import Path


def test_readme() -> None:
    """Catch changed output and accidental removal of the example."""
    readme = Path(__file__).resolve().parents[1] / "README.md"
    result = doctest.testfile(str(readme), module_relative=False)
    assert result.attempted >= 6
    assert result.failed == 0
