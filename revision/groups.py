import pandas as pd, itertools, collections
def product_groups(pool, min_words=15, min_shared=2):
    u = pool[pool.review.str.split().str.len() >= min_words]
    cnt = collections.Counter()
    for _, g in u.groupby('review').drugName:
        n = sorted(g.unique())
        for a, b in itertools.combinations(n, 2): cnt[(a, b)] += 1
    parent = {}
    def find(a):
        parent.setdefault(a, a)
        while parent[a] != a: parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for (a, b), c in cnt.items():
        if c >= min_shared:
            ra, rb = find(a), find(b)
            if ra != rb: parent[rb] = ra
    return {n: find(n) for n in pool.drugName.unique()}
