"""
sa.py — Simulated Annealing solver for the university timetable.

Pipeline: greedy randomized construction -> SA with three move types
(relocate, position swap, room change) -> adaptive reheating.
Temperature is calibrated from the constructed solution so that an
average uphill move is accepted with probability ~0.7 at the start.

Usage:  python sa.py --seconds 30 --seed 1
Outputs: output/solution_seed<seed>.csv and output/summary_seed<seed>.json
"""

import argparse, csv, json, math, os, random, time
from dataset import load_dataset
from evaluator import Evaluator

START_LABEL = ["8:30", "9:30", "10:30", "11:30", "12:30", "1:30", "2:30", "3:30", "4:30"]
END_LABEL = ["9:25", "10:25", "11:25", "12:25", "1:25", "2:25", "3:25", "4:25", "5:25"]
DAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri"]


def construct(ev, rng):
    """Greedy randomized construction: hardest sessions first (labs,
    long blocks, big sections, scarce teachers), each placed at its
    cheapest legal position (trying a few rooms per position)."""
    ds = ev.ds
    scarcity = {n: 38 - len(t.unavailable) for n, t in ds.teachers.items()}
    order = sorted(range(ev.n),
                   key=lambda i: (not ev.sessions[i].is_lab,
                                  -ev.sessions[i].duration,
                                  -ev.strength[i],
                                  scarcity[ev.sessions[i].teacher]))
    for i in order:
        base_total = ev.total
        best, best_pos = None, None
        for (d, st) in ev.legal[i]:
            rooms = list(ev.rooms_for[i])
            rng.shuffle(rooms)
            for rm in rooms[:3]:
                ev.place(i, d, st, rm)
                delta = ev.total - base_total
                ev.unplace(i)
                if best is None or delta < best:
                    best, best_pos = delta, (d, st, rm)
        ev.place(i, *best_pos)
    return ev


def resync(ev):
    """Reset the maintained soft total from a full evaluation and check
    the incrementally maintained hard total against it."""
    hard, soft = ev.full_evaluate()
    assert hard == ev.hard, (hard, ev.hard)
    ev.soft = soft


def calibrate_T0(ev, rng, samples=200):
    """T0 so an average uphill move is accepted with p ~= 0.7."""
    pos = []
    for _ in range(samples):
        i = rng.randrange(ev.n)
        d, st = rng.choice(ev.legal[i])
        rm = rng.choice(ev.rooms_for[i])
        prev = (ev.day[i], ev.start[i], ev.room[i])
        old = ev.total
        ev.place(i, d, st, rm)
        delta = ev.total - old
        ev.place(i, *prev)
        if delta > 0:
            pos.append(delta)
    # Calibrate on genuinely soft-scale moves only (delta < 100). The
    # greedy construction is already feasible and strong, so SA's job is
    # to polish it: T0 must live on the scale of soft deltas (single
    # digits to tens), not on the 1000-point hard-violation jumps that
    # dominate raw random-move deltas. A hot start would throw away the
    # construction's structure and wander the infeasible region.
    pool = [d for d in pos if d < 100]
    if len(pool) < 5:
        pool = pos
    avg = sum(pool) / len(pool) if pool else 1.0
    return min(30.0, max(2.0, avg / (-math.log(0.7))))


def _restore(ev, best):
    _, _, days, starts, rooms = best
    for i in range(ev.n):
        if (ev.day[i], ev.start[i], ev.room[i]) != (days[i], starts[i], rooms[i]):
            ev.place(i, days[i], starts[i], rooms[i])
    resync(ev)


def _cells_free(ev, i, d, st, room=None):
    """True if session i could sit at (d, st[, room]) without clashing
    with any OTHER session (its own current cells don't count)."""
    s = ev.sessions[i]
    own_day = ev.day[i] == d
    for c in range(st, st + s.duration):
        own = own_day and ev.start[i] <= c < ev.start[i] + s.duration
        if ev.t_grid[ev.t_of[i]][d][c] > (1 if own else 0):
            return False
        if ev.s_grid[ev.sec_of[i]][d][c] > (1 if own else 0):
            return False
        if room is not None and ev.r_grid[room][d][c] > (1 if own and ev.room[i] == room else 0):
            return False
    return True


def _smart_relocate(ev, rng, i):
    """Propose a clash-free relocation: sample legal positions, keep the
    first whose teacher/section cells are free, with a room that is free
    and big enough. Falls back to a plain random placement so the chain
    stays ergodic."""
    for _ in range(8):
        d, st = rng.choice(ev.legal[i])
        if not _cells_free(ev, i, d, st):
            continue
        rooms = list(ev.rooms_for[i])
        rng.shuffle(rooms)
        rooms.sort(key=lambda rm: ev.room_cap[rm] < ev.strength[i])
        for rm in rooms:
            if _cells_free(ev, i, d, st, rm):
                return (d, st, rm)
        return (d, st, rooms[0])
    d, st = rng.choice(ev.legal[i])
    return (d, st, rng.choice(ev.rooms_for[i]))


def _random_move(ev, rng, T, cur_total):
    """One SA move. Returns the accepted delta, or None if rejected
    (state already rolled back)."""
    kind = rng.random()
    i = rng.randrange(ev.n)
    prev_i = (ev.day[i], ev.start[i], ev.room[i])
    j = None
    prev_j = None
    if kind < 0.55:                                   # clash-aware relocate
        ev.place(i, *_smart_relocate(ev, rng, i))
    elif kind < 0.80:                                 # swap positions
        j = rng.randrange(ev.n)
        if j == i:
            return None
        prev_j = (ev.day[j], ev.start[j], ev.room[j])
        if (prev_j[0], prev_j[1]) not in ev.legal_set[i] or \
           (prev_i[0], prev_i[1]) not in ev.legal_set[j]:
            return None                      # a session would not fit there
        ev.place(i, prev_j[0], prev_j[1], ev.room[i])
        ev.place(j, prev_i[0], prev_i[1], ev.room[j])
    else:                                             # room change only
        rm = rng.choice(ev.rooms_for[i])
        ev.place(i, ev.day[i], ev.start[i], rm)
    delta = ev.total - cur_total
    if delta <= 0 or rng.random() < math.exp(-delta / max(T, 1e-9)):
        return delta
    if j is not None:
        ev.place(i, *prev_i)
        ev.place(j, *prev_j)
    else:
        ev.place(i, *prev_i)
    return None


def anneal(ev, seconds, seed, trace=None):
    """If trace is a list, (elapsed, best_soft) samples are appended to
    it for convergence plots. Purely observational: it consumes no
    randomness and does not change the search in any way."""
    rng = random.Random(seed)
    construct(ev, rng)
    resync(ev)
    init_hard, init_soft = ev.hard, ev.soft
    # Experiments showed a cold polish beats a hot anneal here: the
    # greedy construction is already feasible and strong, so SA refines
    # it on the soft scale (T0 ~ 8) instead of melting it.
    T0 = min(calibrate_T0(ev, rng), 8.0)
    T_END = 0.02
    best = (ev.hard, ev.soft, list(ev.day), list(ev.start), list(ev.room))
    best_total = ev.total
    cur_total = best_total
    # Cooling follows the WALL CLOCK, not an iteration estimate: a raw
    # place() probe overestimates the true move rate ~10x, which once
    # left a 30 s run still sitting at T=5.8 at the end.
    loop_start = time.time()
    deadline = loop_start + seconds
    last_sample = loop_start
    if trace is not None:
        trace.append((0.0, round(init_soft, 1)))
    last_best = loop_start
    reheat_until = 0.0
    reheats = 0
    it = 0
    while True:
        now = time.time()
        if now >= deadline:
            break
        if trace is not None and best[0] == 0 and now - last_sample >= 0.2:
            trace.append((round(now - loop_start, 2), round(best[1], 1)))
            last_sample = now
        frac = (now - loop_start) / seconds
        T = T0 * (T_END / T0) ** frac
        if now < reheat_until:
            T = max(T, 0.25 * T0)
        it += 1
        delta = _random_move(ev, rng, T, cur_total)
        if delta is None:
            continue
        cur_total += delta
        if cur_total < best_total - 1e-9:
            best_total = cur_total
            best = (ev.hard, ev.soft, list(ev.day), list(ev.start), list(ev.room))
            last_best = now
        elif now - last_best > 0.15 * seconds and now >= reheat_until and reheats < 6:
            reheat_until = now + 0.10 * seconds
            reheats += 1
    _restore(ev, best)
    if trace is not None:
        trace.append((float(seconds), round(ev.soft, 1)))
    return {
        "seed": seed, "seconds": seconds, "iterations": it,
        "moves_per_sec": round(it / seconds),
        "initial": {"hard": init_hard, "soft": round(init_soft, 1)},
        "final": {"hard": ev.hard, "soft": round(ev.soft, 1)},
        "reheats": reheats,
    }


def save_solution(ev, seed, outdir="output"):
    os.makedirs(outdir, exist_ok=True)
    room_names = list(ev.ds.rooms)
    path = os.path.join(outdir, f"solution_seed{seed}.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Session", "Course", "Title", "Section", "Teacher",
                    "Day", "Start", "End", "Room", "Type"])
        for i, s in enumerate(ev.sessions):
            w.writerow([s.id, s.code, s.title, s.section, s.teacher,
                        DAY_NAMES[ev.day[i]], START_LABEL[ev.start[i]],
                        END_LABEL[ev.start[i] + s.duration - 1],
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
    summary = anneal(ev, args.seconds, args.seed)
    hard, soft = ev.full_evaluate()
    assert hard == ev.hard and abs(soft - ev.soft) < 1e-6, "delta/full mismatch"
    summary["verified_full_eval"] = {"hard": hard, "soft": round(soft, 1)}
    path = save_solution(ev, args.seed)
    with open(f"output/summary_seed{args.seed}.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    print("solution:", path)


if __name__ == "__main__":
    main()
