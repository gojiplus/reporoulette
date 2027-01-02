"""Public annotations must be available to runtime inspection."""

from typing import get_type_hints

import reporoulette
from reporoulette import sample_population, sample_snapshot
from reporoulette.samplers.archive import EventWindow


def test_public_annotations_resolve() -> None:
    assert "_SAMPLERS" in get_type_hints(reporoulette)
    for method in (sample_population, sample_snapshot, EventWindow.files):
        assert get_type_hints(method)
