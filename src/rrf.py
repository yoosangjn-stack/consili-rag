"""Reciprocal Rank Fusion over ranked key lists (search B)."""


# @feature F-B04 rrf-fuse
def rrf_fuse(ranked, weights, k):
    """ranked: {method: [key, ...]} best first; weights: {method: w}; keys must be orderable.

    score(key) = sum over methods (name order) of w / (k + rank), rank starting at 1.
    Duplicate keys inside one list count once, at their first rank.
    Order: score desc, best rank among weighted methods asc, key asc. Zero-score keys are dropped.
    """
    if set(ranked) != set(weights):
        raise ValueError("순위 목록과 가중치의 방식 이름이 다릅니다.")
    ranks = {}
    for method in sorted(ranked):
        for position, key in enumerate(ranked[method], 1):
            ranks.setdefault(key, {}).setdefault(method, position)
    fused = []
    for key, by_method in ranks.items():
        score = 0.0
        for method in sorted(by_method):
            score += weights[method] / (k + by_method[method])
        if score <= 0:
            continue
        weighted = [r for m, r in by_method.items() if weights[m] > 0]
        fused.append((key, score, min(weighted), {m: by_method.get(m) for m in sorted(ranked)}))
    fused.sort(key=lambda item: (-item[1], item[2], item[0]))
    return [{"key": key, "score": score, "fused_rank": i, "ranks": method_ranks}
            for i, (key, score, _, method_ranks) in enumerate(fused, 1)]
