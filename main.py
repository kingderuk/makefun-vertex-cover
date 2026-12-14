#!/usr/bin/env python3
"""Exact minimum vertex cover sizes for a batch of graphs (N <= 40).

Per connected component:
  * bipartite  -> maximum matching size (Koenig's theorem)
  * dense      -> maximum clique on the complement (Tomita MCQ,
                  greedy-colouring bound); cover = n - clique
  * otherwise  -> maximum independent set by branch-and-reduce on
                  bitmasks (degree 0/1 reductions, branch on a
                  max-degree vertex, matching bound);
                  cover = n - MIS
"""
import os
import sys
from collections import deque


def solve_component(adj, verts):
    """adj: full adjacency masks; verts: list of vertices of one
    component (size >= 2, no isolated vertices). Returns the size of
    a minimum vertex cover of the component."""
    k = len(verts)
    # Relabel to 0..k-1 for compact masks.
    pos = {v: i for i, v in enumerate(verts)}
    la = [0] * k
    edges2 = 0
    for i, v in enumerate(verts):
        m = 0
        nb = adj[v]
        while nb:
            b = nb & -nb
            m |= 1 << pos[b.bit_length() - 1]
            nb ^= b
        la[i] = m
        edges2 += m.bit_count()

    # --- bipartite test (bitmask BFS colouring) ---
    color = [-1] * k
    color[0] = 0
    q = deque([0])
    bip = True
    while q and bip:
        v = q.popleft()
        cv = color[v] ^ 1
        nb = la[v]
        while nb:
            b = nb & -nb
            u = b.bit_length() - 1
            nb ^= b
            cu = color[u]
            if cu < 0:
                color[u] = cv
                q.append(u)
            elif cu != cv:
                bip = False
                break
    if bip:
        return max_matching(la, color, k)

    avg_deg = edges2 / k
    if avg_deg >= 7:  # MIS small: clique search on complement wins
        return k - max_clique_complement(la, k)
    return k - max_independent_set(la, k)


def max_matching(la, color, k):
    """Kuhn's algorithm from the smaller colour class."""
    left = [i for i in range(k) if color[i] == 0]
    right = [i for i in range(k) if color[i] == 1]
    if len(left) > len(right):
        left, right = right, left
    match_r = [-1] * k
    sys.setrecursionlimit(10000)

    def try_k(u, seen):
        nb = la[u]
        while nb:
            b = nb & -nb
            v = b.bit_length() - 1
            nb ^= b
            if seen[v]:
                continue
            seen[v] = True
            if match_r[v] < 0 or try_k(match_r[v], seen):
                match_r[v] = u
                return True
        return False

    total = 0
    for u in left:
        if try_k(u, [False] * k):
            total += 1
    return total


def max_clique_complement(la, k):
    """Maximum clique on the complement graph: Tomita MCQ with
    bitmask greedy colouring bound."""
    full = (1 << k) - 1
    ca = [full & ~la[i] & ~(1 << i) for i in range(k)]
    best = [1]

    # Greedy clique lower bound: repeatedly take the vertex with the
    # most complement-neighbours among the candidates.
    cand = full
    greedy = 0
    while cand:
        bv, bd = -1, -1
        m = cand
        while m:
            b = m & -m
            v = b.bit_length() - 1
            m ^= b
            d = (ca[v] & cand).bit_count()
            if d > bd:
                bd, bv = d, v
        greedy += 1
        cand &= ca[bv]
    if greedy > best[0]:
        best[0] = greedy

    def expand(depth, P):
        # Greedy colouring of P in the complement graph: order[]
        # with non-decreasing colours[] bounds any clique inside.
        order = []
        colours = []
        uncol = P
        colour = 0
        while uncol:
            colour += 1
            avail = uncol
            while avail:
                b = avail & -avail
                v = b.bit_length() - 1
                order.append(v)
                colours.append(colour)
                uncol &= ~b
                avail &= ~b & ~ca[v]
        for i in range(len(order) - 1, -1, -1):
            if depth + colours[i] <= best[0]:
                return
            v = order[i]
            new_p = P & ca[v]
            # restrict to vertices coloured before position i
            if new_p:
                expand(depth + 1, new_p)
            elif depth + 1 > best[0]:
                best[0] = depth + 1
            P &= ~(1 << v)

    expand(0, full)
    return best[0]


def max_independent_set(la, k):
    """Branch-and-reduce MIS on bitmasks."""
    full = (1 << k) - 1

    # Initial lower bound: greedy min-degree independent set, a few
    # deterministic tie-break variants.
    best = [0]
    for variant in range(3):
        cand = full
        cnt = 0
        while cand:
            bv, bd = -1, 1 << 30
            m = cand
            while m:
                b = m & -m
                v = b.bit_length() - 1
                m ^= b
                d = (la[v] & cand).bit_count()
                if variant == 1:
                    d = d * 64 + v
                elif variant == 2:
                    d = d * 64 + (k - v)
                if d < bd:
                    bd, bv = d, v
            cnt += 1
            cand &= ~(la[bv] | (1 << bv))
        if cnt > best[0]:
            best[0] = cnt

    def search(la, mask, cur):
        # Reductions: degree 0 -> take it; degree 1 -> take the leaf
        # (and drop its neighbour). Repeat until none apply.
        while True:
            if not mask:
                if cur > best[0]:
                    best[0] = cur
                return
            if cur + mask.bit_count() <= best[0]:
                return
            reduced = False
            bv, bd = -1, -1
            m = mask
            while m:
                b = m & -m
                v = b.bit_length() - 1
                m ^= b
                nb = la[v] & mask
                d = nb.bit_count()
                if d > bd:
                    bd, bv = d, v
                if d == 0:
                    mask ^= b
                    cur += 1
                    reduced = True
                    break
                if d == 1:
                    mask &= ~(b | nb)
                    cur += 1
                    reduced = True
                    break
                if d == 2:
                    # Fold v with its two non-adjacent neighbours
                    # u, w into one vertex (reusing v's index):
                    # MIS(G) = MIS(folded) + 1.
                    b1 = nb & -nb
                    u = b1.bit_length() - 1
                    w = (nb ^ b1).bit_length() - 1
                    if not (la[u] >> w) & 1:
                        keep = mask & ~(b | nb)
                        new_adj = (la[u] | la[w]) & keep
                        la2 = list(la)
                        mm = new_adj
                        while mm:
                            bb = mm & -mm
                            x = bb.bit_length() - 1
                            mm ^= bb
                            la2[x] = (la2[x] & ~nb) | b
                        la2[v] = new_adj
                        search(la2, keep | b, cur + 1)
                        return
            if not reduced:
                break

        # Matching bound: MIS <= |mask| - (greedy maximal matching).
        avail = mask
        matching = 0
        while avail:
            b = avail & -avail
            v = b.bit_length() - 1
            nb = la[v] & avail & ~b
            if nb:
                matching += 1
                avail &= ~(b | (nb & -nb))
            else:
                avail ^= b
        if cur + mask.bit_count() - matching <= best[0]:
            return

        # Branch on the max-degree vertex found in the last
        # reduction scan: include it, or exclude it.
        b = 1 << bv
        search(la, mask & ~(la[bv] | b), cur + 1)
        search(la, mask & ~b, cur)

    search(la, full, 0)
    return best[0]


def solve_graph(n, adj):
    seen = [False] * n
    total = 0
    for s in range(n):
        if seen[s] or adj[s] == 0:
            seen[s] = True
            continue
        # Collect the component of s.
        comp = []
        stack = [s]
        seen[s] = True
        while stack:
            v = stack.pop()
            comp.append(v)
            nb = adj[v]
            while nb:
                b = nb & -nb
                u = b.bit_length() - 1
                nb ^= b
                if not seen[u]:
                    seen[u] = True
                    stack.append(u)
        if len(comp) == 2:
            total += 1
        else:
            total += solve_component(adj, comp)
    return total


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    name = None
    for entry in sorted(os.listdir(in_dir)):
        if entry.endswith(".in"):
            name = entry
            break
    if name is None:
        return
    with open(os.path.join(in_dir, name), "rb") as f:
        data = f.read()
    nums = list(map(int, data.split()))
    answers = []
    idx = 0
    t = nums[idx]
    idx += 1
    for _ in range(t):
        n = nums[idx]
        m = nums[idx + 1]
        idx += 2
        adj = [0] * n
        for _ in range(m):
            u = nums[idx]
            v = nums[idx + 1]
            idx += 2
            if u != v:
                adj[u] |= 1 << v
                adj[v] |= 1 << u
        answers.append(str(solve_graph(n, adj)))
    os.makedirs(out_dir, exist_ok=True)
    out_name = name[:-3] + ".out"
    with open(os.path.join(out_dir, out_name), "w") as f:
        f.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()
