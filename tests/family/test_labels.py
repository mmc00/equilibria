"""Labels computed on reading equal the lists, dicts and sorts they replace."""

import itertools

import numpy as np
import pytest

from equilibria.family.labels import (
    Joined,
    Names,
    PeriodKeys,
    Picked,
    ProductKeys,
    RowKeys,
)

# "a" against "a-b" and "A", a digit, an underscore: orders that a joined name changes
R = ["USA", "EU_28", "EU", "a-b", "a", "A", "x1", "x"]
T = ("base", "check", "shock")


def _sorted_ranks(names):
    order = sorted(range(len(names)), key=names.__getitem__)
    out = np.empty(len(names), dtype=int)
    out[order] = np.arange(len(names))
    return out


def _parts():
    bodies = [(r, i) for r in R for i in ("z", "b") if (r, i) != ("EU", "b")]
    return [
        ("xp", PeriodKeys([R, ["c", "c2"]], T)),
        ("x", PeriodKeys([R], T)),
        ("walras", ProductKeys([])),
        ("pnum", PeriodKeys([], T)),
        ("Xq", RowKeys(bodies, T)),
        ("xpq", RowKeys([()], ("shock",))),
        ("mq", [("b", "base"), ("a", "shock")]),
    ]


def test_names_and_their_ranks_are_those_of_the_written_names():
    names = Names(_parts())
    want = [
        f"{c}[{','.join(k)}]" if k else c for c, keys in _parts() for k in list(keys)
    ]
    assert list(names) == want
    assert [names[i] for i in range(len(names))] == want
    np.testing.assert_array_equal(names.ranks(), _sorted_ranks(want))


@pytest.mark.parametrize("odd", ["a,b", "a]b"])
def test_ranks_with_a_separator_inside_a_label(odd):
    keys = PeriodKeys([["a", odd, "ab"], ["z", "b"]], T)
    names = Names([("x", keys), ("y", RowKeys([(odd,), ("a",)], T))])
    np.testing.assert_array_equal(names.ranks(), _sorted_ranks(list(names)))


@pytest.mark.parametrize(
    "keys", [PeriodKeys([R, ["i", "j"]], T), RowKeys([("a", "b"), ("c", "d")], T)]
)
def test_period_labels_read_as_the_array(keys):
    want = np.array([k[-1] for k in keys], dtype=object)
    got = keys.period_array()
    assert len(got) == len(want)
    for t in (*T, "other"):
        np.testing.assert_array_equal(got == t, want == t)
        np.testing.assert_array_equal(got != t, want != t)
    np.testing.assert_array_equal(np.asarray(got), want)
    mask = np.arange(len(want)) % 3 == 1
    np.testing.assert_array_equal(got[mask], want[mask])
    assert [got[i] for i in range(len(want))] == want.tolist() == list(got)


def test_product_positions_and_codes():
    keys = ProductKeys([R, ["i", "j"]])
    want = list(itertools.product(R, ["i", "j"]))
    assert keys == want
    assert [keys.find(k) for k in want] == list(range(len(want)))
    assert keys.find(("USA", "nope")) == -1
    codes, of = keys.codes(1)
    assert [of[k[1]] for k in want] == codes.tolist()


def test_picked_and_joined():
    names = Names(_parts())
    ids = np.array([5, 0, 7])
    assert Picked(names, ids) == [names[5], names[0], names[7]]
    assert Picked(names, ids)[1:] == [names[0], names[7]]
    assert Joined([("a", "b"), ()]) == ["a,b", ""]
