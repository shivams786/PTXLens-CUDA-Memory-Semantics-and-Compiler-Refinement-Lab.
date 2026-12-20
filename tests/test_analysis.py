import pytest

from gmml.analysis import interval


def test_intervals():
    pytest.importorskip("scipy")
    for k in [0, 2, 10]:
        for lo, hi in interval(k, 10).values():
            assert 0 <= lo <= k / 10 <= hi <= 1
