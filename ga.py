"""
ga.py — Memetic decoder-GA solver for the university timetable.

The challenger to sa.py's Simulated Annealing. Same evaluator, same
cost model — what makes the comparison fair — but a completely
different search strategy:

  * Chromosome = a priority ordering (permutation) of the 142 sessions.
    The chromosome does NOT encode positions directly.
  * Decoder = a greedy builder: it walks the chromosome in order and
    places each session at its currently cheapest legal position
    (lowest delta of the evaluator's total cost, scanning every legal
    (day, start) and a couple of type-correct rooms). Because the
    delta includes the 1000-point hard weight, the decoder strongly
    prefers hard-feasible placements, so timetables come out at
    hard = 0 (or very near it) BY CONSTRUCTION — the GA searches the
    space of build orders, and every build order yields a complete
    timetable.
  * Memetic step: every decoded offspring is polished by a short,
    cold SA-style local search (the same clash-aware relocate / swap /
    room-change moves as sa.py) before it is scored for selection.
  * GA loop: tournament selection, order crossover (OX), swap +
    insertion mutation, elitism (best 2 carried over unchanged).

Time-boxed by wall clock exactly like sa.anneal: run_ga(ev, seconds,
seed). "initial" in the summary is the canonical hardest-first
chromosome decoded with no polish — the GA's analogue of SA's greedy
construction (hard 0, soft 421.6).

Usage:  python ga.py --seconds 30 --seed 1
Outputs: output/solution_ga_seed<seed>.csv and
         output/summary_ga_seed<seed>.json
"""

import argparse, csv, json, math, os, random, time
from dataset import load_dataset
from evaluator import Evaluator
import sa


# ----------------------------------------------------------------------
# Decoder
# ----------------------------------------------------------------------

def _hardness_key(ev, i):
    """How constrained a session is (mirrors sa.construct's ordering):
    labs first, then long blocks, big sections, scarce teachers,
    fewest legal positions."""
    s = ev.sessions[i]
    available = 38 - len(ev.ds.teachers[s.teacher].unavailable)
    return (not s.is_lab, -s.duration, -ev.strength[i],
            available, len(ev.legal[i]))


def hardness_order(ev):
    return sorted(range(ev.n), key=lambda i: _hardness_key(ev, i))


def decode(ev, chrom, rng, rooms_tried=2):
    """Build a complete timetable from a priority ordering.

    Sessions are placed in chromosome order; each goes to the legal
    position with the lowest delta of the evaluator's total cost
    (hard x1000 + soft), so hard-feasible slots win whenever one
    exists. If every remaining position for a session carries a hard
    penalty (a genuinely over-constrained tail), it takes the least
    bad one and the memetic polish / selection pressure deals with
    the residue. Returns (hard, soft) of the built timetable."""
    for i in range(ev.n):
        if ev.day[i] >= 0:
            ev.unplace(i)
    for i in chrom:
        base = ev.total
        best_delta, best_pos = None, None
        positions = list(ev.legal[i])
        rng.shuffle(positions)                 # random tie-breaking
        for (d, st) in positions:
            rooms = list(ev.rooms_for[i])
            rng.shuffle(rooms)
            # rooms that can actually hold the section first (stable
            # sort keeps the shuffle's randomness inside each class)
            rooms.sort(key=lambda rm: ev.room_cap[rm] < ev.strength[i])
            for rm in rooms[:rooms_tried]:
                ev.place(i, d, st, rm)
                delta = ev.total - base
                ev.unplace(i)
                if best_delta is None or delta < best_delta - 1e-12:
                    best_delta, best_pos = delta, (d, st, rm)
        ev.place(i, *best_pos)
    sa.resync(ev)      # maintained totals must agree with a full pass
    return ev.hard, ev.soft


# ----------------------------------------------------------------------
# Memetic polish — a short cold local search reusing sa.py's moves
# ----------------------------------------------------------------------

def _polish(ev, rng, moves, T0=2.0, T_END=0.05):
    """SA-style polish for a fixed number of moves. Cold on purpose:
    the decoder's output is already feasible, so this works on the
    soft scale, exactly like sa.anneal's polish phase."""
    cur = ev.total
    for k in range(moves):
        frac = k / max(1, moves - 1)
        T = T0 * (T_END / T0) ** frac
        delta = sa._random_move(ev, rng, T, cur)
        if delta is not None:
            cur += delta
    sa.resync(ev)
    return ev.hard, ev.soft


def _polish_timed(ev, rng, deadline, T0=3.0, T_END=0.02):
    """Same polish, but runs until a wall-clock deadline (used for the
    final best individual). Keeps and returns the best state seen."""
    best = (ev.hard, ev.soft, list(ev.day), list(ev.start), list(ev.room))
    best_total = ev.total
    cur = best_total
    start = time.time()
    span = max(0.05, deadline - start)
    while True:
        now = time.time()
        if now >= deadline:
            break
        frac = (now - start) / span
        T = T0 * (T_END / T0) ** frac
        delta = sa._random_move(ev, rng, T, cur)
        if delta is None:
            continue
        cur += delta
        if cur < best_total - 1e-9:
            best_total = cur
            best = (ev.hard, ev.soft, list(ev.day), list(ev.start),
                    list(ev.room))
    sa._restore(ev, best)
    return ev.hard, ev.soft


# ----------------------------------------------------------------------
# GA operators (permutations)
# ----------------------------------------------------------------------

def _ox(p1, p2, rng):
    """Order crossover: copy a slice of p1, fill the rest with p2's
    genes in p2's relative order (wrapping around)."""
    n = len(p1)
    a, b = sorted(rng.sample(range(n), 2))
    child = [None] * n
    child[a:b + 1] = p1[a:b + 1]
    have = set(p1[a:b + 1])
    fill = [p2[(b + 1 + k) % n] for k in range(n)]
    fill = [g for g in fill if g not in have]
    gi = 0
    for k in range(n):
        pos = (b + 1 + k) % n
        if child[pos] is None:
            child[pos] = fill[gi]
            gi += 1
    return child


def _mutate(chrom, rng):
    """Swap mutation (1-3 swaps) plus, occasionally, an insertion that
    pulls one session earlier in the build order."""
    if rng.random() < 0.35:
        for _ in range(rng.randint(1, 3)):
            a, b = rng.sample(range(len(chrom)), 2)
            chrom[a], chrom[b] = chrom[b], chrom[a]
    if rng.random() < 0.15:
        src = rng.randrange(len(chrom))
        dst = rng.randrange(len(chrom))
        gene = chrom.pop(src)
        chrom.insert(dst, gene)
    return chrom


def _initial_chromosome(ev, rng, hardness, variant):
    """Seed population: the canonical hardest-first order, a lightly
    perturbed copy, then hardness-biased shuffles (rank + noise)."""
    n = ev.n
    if variant == 0:
        return list(hardness)
    if variant == 1:
        chrom = list(hardness)
        for _ in range(n // 10):
            a = rng.randrange(n - 1)
            chrom[a], chrom[a + 1] = chrom[a + 1], chrom[a]
        return chrom
    rank = {gene: r for r, gene in enumerate(hardness)}
    return sorted(range(n), key=lambda i: rank[i] + rng.uniform(0, n * 0.4))


def _snapshot(ev):
    return (list(ev.day), list(ev.start), list(ev.room))


def _restore_snap(ev, snap):
    days, starts, rooms = snap
    for i in range(ev.n):
        if (ev.day[i], ev.start[i], ev.room[i]) != (days[i], starts[i], rooms[i]):
            ev.place(i, days[i], starts[i], rooms[i])
    sa.resync(ev)


# ----------------------------------------------------------------------
# Main GA loop
# ----------------------------------------------------------------------

def run_ga(ev, seconds, seed, pop_size=None, trace=None):
    """If trace is a list, (elapsed, best_soft) samples are appended to
    it for convergence plots. Purely observational: it consumes no
    randomness and does not change the search in any way."""
    rng = random.Random(seed)
    t_start = time.time()
    deadline = t_start + seconds
    # Reserve the tail of the budget for a final polish of the best
    # individual plus the full-evaluation check.
    reserve = min(0.20 * seconds, 5.0)
    ga_deadline = deadline - reserve
    if pop_size is None:
        pop_size = 12 if seconds >= 10 else 8

    hardness = hardness_order(ev)
    fitness = lambda ind: (ind["hard"], ind["soft"])

    # ---- generation 0: decode the seed population -------------------
    # "initial" = the canonical hardest-first chromosome, decoded,
    # before any polish or selection (cf. SA's greedy construction).
    init_hard, init_soft = decode(ev, hardness, rng)
    if trace is not None:
        trace.append((0.0, round(init_soft, 1)))
    pop = []
    evaluations = 0
    for v in range(pop_size):
        if v > 0 and time.time() > ga_deadline:
            break
        chrom = _initial_chromosome(ev, rng, hardness, v)
        if v == 0:
            hard, soft = init_hard, init_soft   # already decoded above
        else:
            hard, soft = decode(ev, chrom, rng)
        evaluations += 1
        _polish(ev, rng, moves=150)
        pop.append({"chrom": chrom, "hard": ev.hard, "soft": ev.soft,
                    "snap": _snapshot(ev)})
    pop.sort(key=fitness)
    best = dict(pop[0])

    # ---- generations -------------------------------------------------
    generations = 0
    while time.time() < ga_deadline and len(pop) >= 4:
        generations += 1
        pop.sort(key=fitness)
        elites = [dict(ind) for ind in pop[:2]]
        offspring = []
        while len(offspring) < pop_size - len(elites):
            if time.time() > ga_deadline:
                break

            def tournament():
                cand = [rng.choice(pop) for _ in range(3)]
                return min(cand, key=fitness)

            p1, p2 = tournament(), tournament()
            if rng.random() < 0.9:
                child = _ox(p1["chrom"], p2["chrom"], rng)
            else:
                child = list(p1["chrom"])
            _mutate(child, rng)
            decode(ev, child, rng)
            evaluations += 1
            _polish(ev, rng, moves=250)
            ind = {"chrom": child, "hard": ev.hard, "soft": ev.soft,
                   "snap": _snapshot(ev)}
            offspring.append(ind)
            if fitness(ind) < fitness(best):
                best = dict(ind)
        pop = elites + offspring
        if trace is not None and best["hard"] == 0:
            trace.append((round(time.time() - t_start, 2),
                          round(best["soft"], 1)))

    # ---- final polish of the best individual -------------------------
    _restore_snap(ev, best["snap"])
    if time.time() < deadline - 0.05:
        _polish_timed(ev, rng, deadline - 0.02)
    if ev.total < HARD_TOTAL(best):
        best = {"chrom": best["chrom"], "hard": ev.hard, "soft": ev.soft,
                "snap": _snapshot(ev)}
    else:
        _restore_snap(ev, best["snap"])

    # ---- verification: incremental totals must match a full pass -----
    hard_f, soft_f = ev.full_evaluate()
    assert hard_f == ev.hard and abs(soft_f - ev.soft) < 1e-6, \
        f"delta/full mismatch: incremental ({ev.hard}, {ev.soft}) " \
        f"vs full ({hard_f}, {soft_f})"
    if trace is not None:
        trace.append((float(seconds), round(ev.soft, 1)))

    return {
        "seed": seed, "seconds": seconds,
        "generations": generations, "population": len(pop),
        "evaluations": evaluations,
        "initial": {"hard": init_hard, "soft": round(init_soft, 1)},
        "final": {"hard": ev.hard, "soft": round(ev.soft, 1)},
    }


def HARD_TOTAL(ind):
    return 1000 * ind["hard"] + ind["soft"]


def save_solution(ev, seed, outdir="output"):
    os.makedirs(outdir, exist_ok=True)
    room_names = list(ev.ds.rooms)
    path = os.path.join(outdir, f"solution_ga_seed{seed}.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Session", "Course", "Title", "Section", "Teacher",
                    "Day", "Start", "End", "Room", "Type"])
        for i, s in enumerate(ev.sessions):
            w.writerow([s.id, s.code, s.title, s.section, s.teacher,
                        sa.DAY_NAMES[ev.day[i]], sa.START_LABEL[ev.start[i]],
                        sa.END_LABEL[ev.start[i] + s.duration - 1],
                        room_names[ev.room[i]], "Lab" if s.is_lab else "Theory"])
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--data", default="../files/Timetable_Dataset_Template.xlsx")
    args = ap.parse_args()
    ds = load_dataset(args.data)
    ev = Evaluator(ds)
    summary = run_ga(ev, args.seconds, args.seed)
    hard, soft = ev.full_evaluate()
    assert hard == ev.hard and abs(soft - ev.soft) < 1e-6, "delta/full mismatch"
    summary["verified_full_eval"] = {"hard": hard, "soft": round(soft, 1)}
    path = save_solution(ev, args.seed)
    with open(f"output/summary_ga_seed{args.seed}.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    print("solution:", path)


if __name__ == "__main__":
    main()
