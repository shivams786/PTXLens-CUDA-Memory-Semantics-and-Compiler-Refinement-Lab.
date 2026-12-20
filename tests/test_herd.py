import pytest

from gmml.herd import observation


@pytest.mark.parametrize(
    "status,pos,neg,expected",
    [
        ("Never", 0, 2, "forbidden"),
        ("Always", 2, 0, "allowed"),
        ("Sometimes", 1, 1, "allowed"),
    ],
)
def test_observation(status, pos, neg, expected):
    assert (
        observation(f"Observation Example {status} {pos} {neg}", "Example") == expected
    )


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "Observation Other Never 0 2",
        "Observation Example Never 1 2",
        "Observation Example Sometimes 0 0",
    ],
)
def test_reject(bad):
    with pytest.raises(ValueError):
        observation(bad, "Example")
