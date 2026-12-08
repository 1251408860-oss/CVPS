"""Find a longest cycle in the occupied cells left after row-level inference."""

from functools import lru_cache

import networkx as nx
import numpy as np

from countviews.flow import closure


@lru_cache(maxsize=64)
def longest_cycle(cells):
    graph = nx.Graph()
    graph.add_edges_from(((0, site), (1, period)) for site, period in cells)
    cycle_rank = (
        graph.number_of_edges() - len(graph) + nx.number_connected_components(graph)
    )
    if cycle_rank == 0:
        return cycle_rank, ()

    left_size = len({site for site, _ in cells})
    upper = 2 * min(left_size, len(graph) - left_size)
    best = ()
    for cycle in nx.simple_cycles(graph):
        if len(cycle) > len(best):
            best = tuple(cycle)
            if len(best) == upper:
                break
    return cycle_rank, best


def remaining_support(groups, left, right, seen, replies):
    """Use only the published margins and the labels of the disclosed rows."""
    known_positives = groups[seen][replies == 1]
    remaining = groups[~seen]
    left_remaining = left - np.bincount(known_positives[:, 0], minlength=len(left))
    right_remaining = right - np.bincount(known_positives[:, 1], minlength=len(right))
    forced, rank = closure(remaining, left_remaining, right_remaining)
    occupied = np.unique(remaining[forced < 0], axis=0)
    cells = tuple(tuple(cell) for cell in occupied.tolist())
    calculated_rank, cycle = longest_cycle(cells)
    if calculated_rank != rank:
        raise ValueError("Inconsistent cycle ranks for the residual support")
    return {"cycle_rank": rank, "circumference": len(cycle), "cycle": cycle}
