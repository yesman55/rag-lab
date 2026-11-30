import pytest

from raglab.contract import Route
from raglab.router.classify import classify


@pytest.mark.parametrize(
    ("message", "route"),
    [
        ("hi", "direct"),
        ("Thanks!", "direct"),
        ("what can you do?", "direct"),
        ("What is chunk overlap?", "retrieve"),
        ("hi, how does the tool use loop handle errors?", "retrieve"),
    ],
)
def test_classify(message: str, route: Route) -> None:
    assert classify(message).route == route
