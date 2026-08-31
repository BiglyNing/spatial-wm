# Task 43 Stage 2 — pre-flight verification, run before the training arms were trusted

Checks made against the auxiliary generator itself, not against its output summary.

## Label semantics

| check | result |
|---|---|
| `direct` arm: cross-cluster labels equal the full-graph distance | **0 mismatches of 1,963** |
| `direct` arm: same-side labels are subset Dijkstra, not full-graph | 2,670 labels, all subset-derived |
| `skeleton_route` arm: cross labels coincide with the full-graph number | **2 of 2,549** — i.e. not memorisable |
| `skeleton_route` cross-label / full-graph length ratio | median 0.949, p90 0.987 |
| longest hop admitted in an auxiliary subset graph | median 1,163 km, max 1,480 km (operating point p95 hop 494 km) |

## One invariant proposed and withdrawn

"A path through a drawn subset can never be shorter than the full-graph shortest path"
was used as a pool-independent check and **is false**: 4,089 of 6,317 labels violate it.
The reason is not a defect. Locality is evaluated *within the drawn subset* (§3.3), so a
pair that is nobody's global k-nearest neighbour can be a subset k-NN when the subset is
sparse — the skeleton chain is exactly that case. The subset graph therefore holds edges
the global proxy lacks and can route around it. Hop lengths rule out the alternative
explanation that the `winlocal` cap simply exceeds the proxy's 1,603 km absolute cap: no
auxiliary graph contains a hop above 1,480 km.

This is the property the task is built on, restated: the two graphs are not nested, so
neither bounds the other.

## Centre split

Auxiliary cluster centres are drawn from training centres only. Held-out-centre *cities*
do appear as cluster members (501 occurrences in 25 draws), which matches the main
generator: the split is over centres, i.e. regions, not over cities (§28d).
