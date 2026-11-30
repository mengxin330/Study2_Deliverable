"""Hold-slot accounting for Study 2, Step 3.

Turns a learned delay `d` (in time steps) into storage under the model the advisor
specified:

    each router can hold a packet for k time steps.
    The hold slots on the path make the delay.
    A small buffer at the target core makes the remaining delay.

So for a connection whose path is `H` routers long:

    absorbed  = min(d, H * k)          realised by holding packets on the path
    remainder = d - absorbed           realised by a buffer at the target core

Storage, in slots:

    path slots     = H * k             allocated only if the connection needs holding,
                                       i.e. only if d > 0
    buffer slots   = remainder

Both are counted per connection, i.e. per (source spike, target) pair.  Multicast
does **not** reduce this count: each target has its own delay and therefore needs
its own dwell time (README, "Multicast does not reduce hold-slot storage").

The unit is one hold slot holding one packet.  Its width `w` is applied later and
is deliberately not baked in here.
"""
from __future__ import annotations

import numpy as np


def absorb(d, H, k):
    """Delay accounting for one connection.

    Parameters
    ----------
    d : int or array
        Learned delay in time steps (0..42).
    H : int or array
        Number of routers on the path, i.e. hop count.  `H == 0` means both
        endpoints sit on the same core.
    k : int
        Per-router hold depth, in time steps.

    Returns
    -------
    (absorbed, remainder) : both in time steps, same shape as the broadcast of d, H

    Notes
    -----
    * ``H == 0`` — same core, the packet never enters the network, so nothing can be
      held on a path.  Everything goes to the buffer.
    * ``k == 0`` — routers do not hold, so again everything goes to the buffer.
    * ``d == 0`` — no delay to realise, absorbed and remainder are both 0.
    """
    d = np.asarray(d)
    H = np.asarray(H)
    if k < 0:
        raise ValueError(f"hold depth must be >= 0, got {k}")
    if np.any(d < 0):
        raise ValueError("delays must be >= 0")
    if np.any(H < 0):
        raise ValueError("hop counts must be >= 0")

    capacity = H * k                       # time steps the path can absorb
    absorbed = np.minimum(d, capacity)
    # H == 0 or k == 0 makes capacity 0, which already gives absorbed == 0.
    remainder = d - absorbed
    return absorbed, remainder


def slots(d, H, k):
    """Path holding capacity a connection requires, in time steps.

    **One slot holds one packet for one time step**, so a connection absorbing `a`
    time steps needs `a` steps of holding somewhere along its path.  This is *not*
    `H * k`: `k` is the router's maximum depth, not the consumption of every
    connection.

    Note that ``slots + remainder == d`` for every connection, so the *sum over
    connections* does not depend on `k`.  What depends on `k` is **where** the
    delay is stored — see `deploy()` and `capacity()`.

    Returns the per-connection absorbed steps (used by `capacity`).
    """
    d = np.asarray(d)
    H = np.asarray(H)
    absorbed, _ = absorb(d, H, k)
    return absorbed


def deploy(d, H, k):
    """Per-router hold depth a connection actually needs, in time steps.

    How deep must a router on this connection's path hold?  ``ceil(absorbed / H)``,
    capped at ``k``.  This is the quantity that sizes the hardware: a router built
    for depth `k` can serve every connection, but the busiest connection on the
    path decides what is actually used.
    """
    d = np.asarray(d)
    H = np.asarray(H)
    absorbed, _ = absorb(d, H, k)
    with np.errstate(divide="ignore", invalid="ignore"):
        need = np.where(H > 0, np.ceil(absorbed / np.maximum(H, 1)), 0)
    return np.minimum(need, k)


def capacity(d, H, k, n_routers):
    """Total storage, correctly separating shared from dedicated.

    * Hold slots live **inside the routers** and are a *shared* hardware resource:
      a router built with depth `k` can hold any packet for up to `k` steps, and
      different connections use the same slots at different times.  Total:
      ``n_routers * k`` slots.  Independent of how many connections there are.
    * The remainder buffer is **dedicated per connection** (it sits at the target
      core and serves that one connection): ``sum(remainder)`` slots.
    """
    d = np.asarray(d)
    H = np.asarray(H)
    _, remainder = absorb(d, H, k)
    hold = int(n_routers) * int(k)
    buf = int(remainder.sum())
    return {
        "k": k,
        "hold_slots": hold,
        "buffer_slots": buf,
        "total_slots": hold + buf,
        "remainder_steps": float(remainder.sum()),
        "absorbed_steps": float(absorb(d, H, k)[0].sum()),
    }


def total_slots(delays, hops, k):
    """Aggregate over all connections.

    Returns a dict with the totals the report needs.
    """
    d = np.asarray(delays)
    H = np.asarray(hops)
    absorbed, remainder = absorb(d, H, k)
    ps = slots(d, H, k)

    n = d.size
    fully = int(np.sum((d > 0) & (remainder == 0)))
    partial = int(np.sum(remainder > 0))
    unused = int(np.sum(d == 0))

    return {
        "k": k,
        "n_connections": n,
        "absorbed_steps": float(absorbed.sum()),
        "remainder_steps": float(remainder.sum()),
        "total_slots": int(ps.sum()),
        "fully_absorbed": fully,          # remainder == 0
        "partially_absorbed": partial,    # remainder > 0
        "no_delay": unused,               # d == 0
        "same_core": int(np.sum(H == 0)),
    }


def bits(slots_or_total, w):
    """Convert a slot count to bits."""
    if isinstance(slots_or_total, dict):
        slots_or_total = slots_or_total["total_slots"]
    return int(slots_or_total) * int(w)


# ---------------------------------------------------------------- self-check
if __name__ == "__main__":
    # One connection per row: (delay, hops)
    cases = [
        (0, 5),    # no delay            -> 0 slots
        (3, 0),    # same core           -> all buffer
        (3, 5),    # k=3, capacity 15    -> fully absorbed at k=3
        (20, 2),   # k=3, capacity 6     -> 6 absorbed, 14 buffer
        (42, 14),  # longest delay, longest path
    ]
    print(f"{'d':>3} {'H':>3} {'k':>3} | {'absorbed':>9} {'remainder':>10} {'slots':>7}")
    print("-" * 45)
    for d, H in cases:
        for k in (0, 1, 3, 42):
            a, r = absorb(d, H, k)
            s = slots(d, H, k)
            print(f"{d:>3} {H:>3} {k:>3} | {a:>9} {r:>10} {s:>7}")

    print()
    d = np.array([c[0] for c in cases])
    H = np.array([c[1] for c in cases])
    for k in (0, 1, 3, 6):
        t = total_slots(d, H, k)
        print(f"k={k:>2}: slots={t['total_slots']:>5}  "
              f"fully={t['fully_absorbed']}  partial={t['partially_absorbed']}  "
              f"no_delay={t['no_delay']}  same_core={t['same_core']}")
