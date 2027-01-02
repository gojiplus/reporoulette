"""Public annotations must be available to runtime inspection."""

from typing import get_type_hints

from reporoulette import sample_population, sample_snapshot
from reporoulette.samplers.archive import EventWindow


def test_public_annotations_resolve() -> None:
    for method in (sample_population, sample_snapshot, EventWindow.files):
        assert get_type_hints(method)
