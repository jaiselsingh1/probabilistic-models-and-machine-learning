"""Graph elimination on the moral graph of the HW2 matrix factorization model.

Supports the numbers quoted in week13.tex. Each observed rating has a user
factor and an item factor as parents, so moralization links that user to that
item. The moral graph over the latent factors is the bipartite graph of
observed ratings. We run Jordan's UndirectedGraphEliminate (Figure 3.5) under
a few orderings and record the largest elimination clique.

Run from the repository root:  python reader_reports/week13_elimination.py
"""

import numpy as np


def hw2_mask():
    """Regenerate the observed-rating mask from homeworks/hw2/q1_cavi.py."""
    seed, n_users, n_items, k, sigma2 = 20261111, 80, 60, 3, 0.25
    rng = np.random.default_rng(seed)
    true_u = rng.normal(size=(n_users, k))
    true_v = rng.normal(size=(n_items, k))
    latent = true_u @ true_v.T
    latent + rng.normal(0, np.sqrt(sigma2), size=latent.shape)
    return rng.uniform(size=latent.shape) < 0.4


def moral_graph(observed):
    """Users are nodes 0..N-1, items are nodes N..N+M-1."""
    n_users, n_items = observed.shape
    adj = {v: set() for v in range(n_users + n_items)}
    for i, j in zip(*np.nonzero(observed)):
        adj[int(i)].add(n_users + int(j))
        adj[n_users + int(j)].add(int(i))
    return adj


def copy(adj):
    return {v: set(nb) for v, nb in adj.items()}


def eliminate(adj, v):
    """Connect the remaining neighbors of v, remove v, return the clique size."""
    nbrs = adj.pop(v)
    for a in nbrs:
        adj[a].discard(v)
        adj[a] |= nbrs - {a}
    return len(nbrs) + 1


def fixed_order(adj, order):
    adj = copy(adj)
    return max(eliminate(adj, v) for v in order)


def greedy(adj, score):
    adj = copy(adj)
    largest = 0
    while adj:
        v = min(adj, key=lambda u: (score(adj, u), u))
        largest = max(largest, eliminate(adj, v))
    return largest


def degree(adj, v):
    return len(adj[v])


def fill(adj, v):
    nbrs = list(adj[v])
    return sum(1 for a in range(len(nbrs)) for b in range(a + 1, len(nbrs))
               if nbrs[b] not in adj[nbrs[a]])


def clique_lower_bound(adj):
    """Minor-min-width bound: no ordering has a largest clique below this."""
    adj = copy(adj)
    bound = 0
    while len(adj) > 1:
        v = min(adj, key=lambda u: (len(adj[u]), u))
        bound = max(bound, len(adj[v]))
        if not adj[v]:
            adj.pop(v)
            continue
        w = min(adj[v], key=lambda u: (len(adj[u] & adj[v]), u))
        nbrs = adj.pop(v) - {w}
        for a in nbrs:
            adj[a].discard(v)
            adj[a].add(w)
            adj[w].add(a)
        adj[w].discard(v)
    return bound + 1


def main():
    observed = hw2_mask()
    n_users, n_items = observed.shape
    adj = moral_graph(observed)
    users = list(range(n_users))
    items = list(range(n_users, n_users + n_items))
    print(f"users {n_users}, items {n_items}, observed ratings {int(observed.sum())}")
    print(f"ratings per user: min {observed.sum(1).min()}, max {observed.sum(1).max()}")
    print(f"first user eliminated (user 0) creates a clique of {len(adj[0]) + 1}")
    print(f"largest clique, users then items: {fixed_order(adj, users + items)}")
    print(f"largest clique, items then users: {fixed_order(adj, items + users)}")
    print(f"largest clique, greedy min-degree: {greedy(adj, degree)}")
    print(f"largest clique, greedy min-fill:   {greedy(adj, fill)}")
    print(f"lower bound for any ordering:      {clique_lower_bound(adj)}")


if __name__ == "__main__":
    main()
