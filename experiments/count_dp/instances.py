"""Generate the fixed-count sweep and the six degree-six exact-cover instances."""

from dataclasses import dataclass
from functools import cache
from random import Random

from countviews.quota import CountCatalog, CountRow, Quota


@dataclass(frozen=True)
class Instance:
    name: str
    catalog: CountCatalog
    gate: int
    tolerance: int | None
    optimum: int


def width_instances():
    """Four triangles, sixteen private blocks per vertex and per edge."""
    for b in (1, 3, 7, 15, 31):
        rows, quotas = [], []
        for triangle in range(4):
            vertices = [1 << (3 * triangle + i) for i in range(3)]
            edges = [vertices[i] | vertices[(i + 1) % 3] for i in range(3)]
            for mask in edges + vertices:
                for _ in range(16):
                    node = len(quotas) + 1
                    quotas.append(Quota(0, 2, 2))
                    for mark in (0, 1):
                        rival = int(mark and mask in edges)
                        rows.extend([CountRow(node, rival, 0, mark * mask)] * 2)
        total = 2 * len(quotas)
        catalog = CountCatalog(
            (Quota(None, total, total), *quotas), tuple(rows), ((b, b),) * 12
        )
        # The maximum edge mass on one odd triangle is floor(3b / 2).
        optimum = 4 * (3 * b // 2)
        yield Instance(f"width_k12_b{b:02}", catalog, optimum, optimum, optimum)


def _triples(k, seed, planted):
    rng = Random(seed)
    triples, used = [], set()
    for _ in range(6):
        while True:
            order = rng.sample(range(k), k)
            partition = [tuple(sorted(order[i : i + 3])) for i in range(0, k, 3)]
            if not used.intersection(partition):
                break
        triples.extend(partition)
        used.update(partition)
    protected = k // 3 if planted else 0
    for _ in range(40 * len(triples)):
        x, y = rng.sample(range(protected, len(triples)), 2)
        a, b = triples[x], triples[y]
        i, j = rng.randrange(3), rng.randrange(3)
        if a[i] == b[j] or b[j] in a or a[i] in b:
            continue
        aa = tuple(sorted(a[:i] + a[i + 1 :] + (b[j],)))
        bb = tuple(sorted(b[:j] + b[j + 1 :] + (a[i],)))
        if aa == bb or aa in used or bb in used:
            continue
        used.difference_update((a, b))
        used.update((aa, bb))
        triples[x], triples[y] = aa, bb
    return triples


def _best_cover(k, triples, flags):
    """Independent Algorithm X optimum for the generated cover comparison."""
    masks = [sum(1 << v for v in triple) for triple in triples]
    incident = [[] for _ in range(k)]
    for i, triple in enumerate(triples):
        for vertex in triple:
            incident[vertex].append(i)

    @cache
    def minimum_cost(uncovered):
        if not uncovered:
            return 0
        options = min(
            (
                [i for i in edges if masks[i] & uncovered == masks[i]]
                for v, edges in enumerate(incident)
                if uncovered & (1 << v)
            ),
            key=len,
        )
        candidates = []
        for i in options:
            rest = minimum_cost(uncovered ^ masks[i])
            if rest is not None:
                inactive, active = flags[i]
                candidates.append(rest + active - inactive)
        return min(candidates, default=None)

    delta = minimum_cost((1 << k) - 1)
    if delta is None:
        raise ValueError("the generated hypergraph has no exact cover")
    baseline = sum(inactive for inactive, _ in flags)
    return k - (baseline + delta)


def cover_instances():
    """Use all three recorded seeds in both planted and unconstrained modes."""
    for k, seed in ((24, 74001), (36, 74003), (48, 74005)):
        for mode in ("planted", "random"):
            triples = _triples(k, seed, mode == "planted")
            rng = Random(seed + 14001)
            flags = [(rng.randrange(2), rng.randrange(2)) for _ in triples]
            rows = []
            for node, (triple, pair) in enumerate(zip(triples, flags, strict=True), 1):
                mask = sum(1 << v for v in triple)
                rows.extend(
                    (CountRow(node, 0, pair[0], 0), CountRow(node, 0, pair[1], mask))
                )
            for v in range(k):
                node = len(triples) + 1 + v
                rows.extend((CountRow(node, 1, 0, 0), CountRow(node, 0, 0, 1 << v)))
            pairs = len(rows) // 2
            catalog = CountCatalog(
                (Quota(None, pairs, pairs),) + (Quota(0, 1, 1),) * pairs,
                tuple(rows),
                ((1, 1),) * k,
            )
            optimum = _best_cover(k, triples, flags)
            yield Instance(f"cover_k{k}_s{seed}_{mode}", catalog, k, None, optimum)
