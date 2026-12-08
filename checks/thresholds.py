"""Check nested-menu row sensitivity against all physical labelings on small releases."""

import json
from collections import Counter
from random import Random

from countviews.nested import Release, prepare_thresholds


def literal_worlds(release):
    """Use public full-table intervals and known values directly."""
    masks = []
    for world in range(1 << len(release.rows)):
        if world.bit_count() != release.positives:
            continue
        labels = [(world >> i) & 1 for i in range(len(release.rows))]
        if any(k is not None and k != y for (_, _, k), y in zip(release.rows, labels)):
            continue
        for side, intervals in enumerate((release.left, release.right)):
            counts = [0] * len(intervals)
            for row, y in zip(release.rows, labels):
                counts[row[side]] += y
            if any(not lo <= x <= hi for x, (lo, hi) in zip(counts, intervals)):
                break
        else:
            masks.append(world)
    assert masks
    return set(masks)


def check_menu(release, menu, counts):
    worlds = literal_worlds(release)
    profile = prepare_thresholds(release, menu)
    previous = 0
    for policy, alerts in enumerate(menu):
        scores = [(alerts & world).bit_count() for world in worlds]
        assert profile.tp_ranges[policy] == (min(scores), max(scores))
        for row, (_, _, known) in enumerate(release.rows):
            if not ((alerts ^ previous) & (1 << row)):
                continue
            costs = [
                (alerts & ~world).bit_count() for world in worlds if world & (1 << row)
            ]
            result = profile.row_minima.get(row)
            if result is None:
                assert not costs
                kind = "known_negative" if known == 0 else "unknown_unreachable"
            else:
                assert result.policy == policy
                assert result.positive_mask in worlds and result.positive_mask & (
                    1 << row
                )
                assert (
                    result.false_positives
                    == (alerts & ~result.positive_mask).bit_count()
                    == min(costs)
                )
                counts["returns_using_outer_quota_arcs"] += int(result.uses_outer_arc)
                if known == 1:
                    kind = "known_positive"
                elif result.false_positives > alerts.bit_count() - max(scores):
                    kind = "unknown_positive_forcing_cost"
                else:
                    kind = "unknown_zero_forcing_cost"
            counts[kind] += 1
        previous = alerts
    counts["marginal_flows"] += 2 * len(menu)
    for recall in range(release.positives + 1):
        for fp in range(len(release.rows) - release.positives + 1):
            expected = set(range(len(menu)))
            possible = False
            for world in worlds:
                scores = [(alerts & world).bit_count() for alerts in menu]
                eligible = [
                    i
                    for i, (alerts, tp) in enumerate(zip(menu, scores, strict=True))
                    if tp >= recall and alerts.bit_count() - tp <= fp
                ]
                if eligible:
                    possible = True
                    best = max(scores[i] for i in eligible)
                    expected.intersection_update(
                        i for i in eligible if scores[i] == best
                    )
                else:
                    expected.clear()
            result = profile.evaluate(recall, fp)
            assert set(result["certain"]) == expected
            assert result["state"] == (
                "Q" if expected else "Pending" if possible else "I"
            )
            for candidate, witness in result["refutations"].items():
                world = witness.positive_mask
                rival = menu[witness.policy]
                assert world in worlds
                assert (rival & ~world).bit_count() <= fp and (
                    rival & world
                ).bit_count() >= recall
                assert (rival & world).bit_count() > (
                    menu[candidate] & world
                ).bit_count()
            counts["zero_regret_menu_risk_cells"] += 1
    counts["releases"] += 1
    counts["enumerated_physical_labelings"] += len(worlds)


def randomized_menu(rng, seed):
    n = 4 + seed % 6
    nl, nr = rng.randint(1, 3), rng.randint(1, 3)
    positive = set(rng.sample(range(n), rng.randint(1, n - 1)))
    rows = tuple(
        (
            rng.randrange(nl),
            rng.randrange(nr),
            int(i in positive) if rng.randrange(5) == 0 else None,
        )
        for i in range(n)
    )
    ends = []
    for side, blocks in enumerate((nl, nr)):
        intervals = []
        for v in range(blocks):
            group = [i for i, row in enumerate(rows) if row[side] == v]
            c = sum(i in positive for i in group)
            intervals.append((rng.randint(0, c), rng.randint(c, len(group))))
        ends.append(tuple(intervals))
    order = list(range(n))
    rng.shuffle(order)
    cuts = sorted(rng.randrange(n + 1) for _ in range(1 + seed % (n + 1)))
    menu = [sum(1 << i for i in order[:t]) for t in cuts]
    return Release(rows, *ends, len(positive)), menu


def run():
    counts = Counter()
    # The upper optimum picks three alerts on a six-cycle. Forcing the
    # rival's one marked opposite edge costs two attainable TP units.
    cycle = tuple((i, r, None) for i in range(3) for r in (i, (i + 1) % 3))
    check_menu(
        Release(cycle, ((1, 1),) * 3, ((1, 1),) * 3, 3), [0, 0b010111, 63], counts
    )
    # Swapping the first two rows passes through source-side interval arcs.
    block = ((0, 0, None), (1, 0, None), (2, 0, None), (0, 0, 0), (1, 0, 1))
    check_menu(Release(block, ((0, 1), (1, 2), (0, 0)), ((2, 2),), 2), [0, 31], counts)
    # Fully known rows and a repeated empty threshold exercise the zero-flow case.
    check_menu(
        Release(((0, 0, 1), (0, 0, 0)), ((1, 1),), ((1, 1),), 1), [0, 0, 3], counts
    )
    rng = Random(371)
    for seed in range(96):
        check_menu(*randomized_menu(rng, seed), counts)
    for key in (
        "unknown_unreachable",
        "unknown_positive_forcing_cost",
        "known_positive",
        "known_negative",
        "returns_using_outer_quota_arcs",
    ):
        assert counts[key] > 0
    return dict(sorted(counts.items()))


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
