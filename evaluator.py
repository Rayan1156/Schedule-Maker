"""
evaluator.py — The shared cost model for the timetable solvers.

Both algorithms (Simulated Annealing and the memetic GA) score timetables
through THIS evaluator, which is what makes their comparison fair.

Time model
----------
A day has slot indices 0..8. Indices 0..7 are the normal day
(8:30 AM - 4:25 PM). Index 8 is the lab-extension hour (4:30-5:25 PM):
only lab sessions may cover it, and no session may end past it.
Friday (day 4) indices 4 and 5 are blocked for everyone (Jumma break).

Hard constraints (each violation counted in slot units, weight HARD_W)
----------------------------------------------------------------------
  * teacher / room / section clash (two sessions in the same grid cell)
  * room capacity smaller than the section strength
  * lab in a lecture room or theory in a lab room
  * teacher scheduled in a slot they marked unavailable

Soft constraints (weighted penalty, weights justified in the report)
--------------------------------------------------------------------
  * section daily gaps (idle slots inside a section's day)      W_GAP
  * more than 3 consecutive slots for a section or a teacher    W_CONSEC
  * a course's two weekly sessions landing on the same day      W_SAMEDAY
  * a section scattered across rooms within one day             W_ROOMSWITCH
  * theory sessions covering the last slot of the day           W_LASTSLOT
  * early-morning sessions for teachers who flagged against it  W_EARLY
  * teacher daily-load imbalance (sum of squared daily hours)   W_LOAD

Incremental (delta) evaluation
------------------------------
The evaluator maintains occupancy grids (teacher / room / section) and
per-day soft components. Moving one session only recomputes the grid
cells it touches and the day-components of its own teacher and section,
so a move costs microseconds instead of a full re-score. full_evaluate()
recomputes everything from scratch and must always agree with the
incrementally maintained total — the solvers assert this.
"""

from dataset import BLOCKED

HARD_W = 1000
W_GAP, W_CONSEC, W_SAMEDAY = 2, 3, 5
W_ROOMSWITCH, W_LASTSLOT, W_EARLY, W_LOAD = 1, 2, 3, 0.3

SLOTS_EXT = 9                      # indices 0..8 (8 = lab extension hour)
BLOCKED_IDX = {(d, s - 1) for (d, s) in BLOCKED}   # to 0-based indices


def legal_positions(duration, is_lab):
    """All (day, start) a session may occupy: inside the day, never
    covering a blocked slot, theory never touching the extension hour."""
    out = []
    for day in range(5):
        for start in range(SLOTS_EXT):
            cells = range(start, start + duration)
            if start + duration > SLOTS_EXT:
                continue
            if any((day, c) in BLOCKED_IDX for c in cells):
                continue
            if not is_lab and start + duration > 8:
                continue
            out.append((day, start))
    return out


class Evaluator:
    def __init__(self, ds):
        self.ds = ds
        self.sessions = ds.sessions
        self.n = len(self.sessions)
        # index the entities
        self.t_idx = {name: i for i, name in enumerate(ds.teachers)}
        self.s_idx = {name: i for i, name in enumerate(ds.sections)}
        self.r_idx = {name: i for i, name in enumerate(ds.rooms)}
        self.room_cap = [ds.rooms[n].capacity for n in ds.rooms]
        self.room_lab = [ds.rooms[n].type == "Lab" for n in ds.rooms]
        self.strength = [ds.sections[s.section].strength for s in self.sessions]
        self.t_of = [self.t_idx[s.teacher] for s in self.sessions]
        self.sec_of = [self.s_idx[s.section] for s in self.sessions]
        self.unavail = [ {(d, s - 1) for (d, s) in ds.teachers[s.teacher].unavailable}
                         for s in self.sessions]
        self.no_early = [ds.teachers[s.teacher].no_early_morning for s in self.sessions]
        self.legal = [legal_positions(s.duration, s.is_lab) for s in self.sessions]
        self.legal_set = [set(p) for p in self.legal]
        self.rooms_for = []        # room indices of the right type per session
        for s in self.sessions:
            self.rooms_for.append([self.r_idx[n] for n, r in ds.rooms.items()
                                   if (r.type == "Lab") == s.is_lab])
        # course groups: (code, section) -> session indices (for W_SAMEDAY)
        self.group_of = []
        groups = {}
        for i, s in enumerate(self.sessions):
            groups.setdefault((s.code, s.section), []).append(i)
        self.groups = list(groups.values())
        for i, s in enumerate(self.sessions):
            self.group_of.append(groups[(s.code, s.section)])
        # placement state
        self.day = [-1] * self.n
        self.start = [-1] * self.n
        self.room = [-1] * self.n
        # occupancy grids [entity][day][slot] -> count
        self.t_grid = [[[0] * SLOTS_EXT for _ in range(5)] for _ in self.t_idx]
        self.r_grid = [[[0] * SLOTS_EXT for _ in range(5)] for _ in self.r_idx]
        self.s_grid = [[[0] * SLOTS_EXT for _ in range(5)] for _ in self.s_idx]
        # sessions per (entity, day) for soft components
        self.sec_day = {}
        self.teach_day = {}
        self.sec_comp = {}
        self.teach_comp = {}
        self.group_comp = {}
        self.hard = 0
        self.soft = 0.0

    # ---------- component calculators (from current placement) ----------
    def _entity_day_comp(self, sess_ids, is_teacher, ent):
        """Soft cost of one entity's one day, from its sessions' slots."""
        cells = set()
        rooms = set()
        last_theory = 0
        early = 0
        for i in sess_ids:
            st, dur = self.start[i], self.sessions[i].duration
            cells.update(range(st, st + dur))
            rooms.add(self.room[i])
            if not self.sessions[i].is_lab and st + dur - 1 == 7:
                last_theory += 1
            if is_teacher and self.no_early[i] and st == 0:
                early += 1
        if not cells:
            return 0.0
        ordered = sorted(cells)
        gaps = (ordered[-1] - ordered[0] + 1) - len(ordered)
        consec, run, prev = 0, 0, -2
        for c in ordered:
            run = run + 1 if c == prev + 1 else 1
            prev = c
            if run > 3:
                consec += 1
        cost = W_GAP * gaps + W_CONSEC * consec + W_LASTSLOT * last_theory
        if is_teacher:
            cost += W_LOAD * len(cells) ** 2 + W_EARLY * early
        else:
            cost += W_ROOMSWITCH * max(0, len(rooms) - 1)
        return cost

    def _group_comp(self, g):
        if len(g) < 2:
            return 0.0
        days = {self.day[i] for i in g}
        return 0.0 if len(days) == len(g) else W_SAMEDAY * (len(g) - len(days))

    def _session_violation(self, i, day, start, room):
        """Hard units from capacity / room type / availability for one
        session placed at (day, start, room)."""
        s = self.sessions[i]
        v = 0
        if self.room_cap[room] < self.strength[i]:
            v += s.duration
        if self.room_lab[room] != s.is_lab:
            v += s.duration
        v += sum(1 for c in range(start, start + s.duration)
                 if (day, c) in self.unavail[i])
        return v

    # ---------- placement machinery ----------
    def _grid_touch(self, i, day, start, delta):
        """Add delta (+1 place / -1 remove) to session i's grid cells,
        adjusting the clash part of the hard cost."""
        s = self.sessions[i]
        grids = ((self.t_grid, self.t_of[i]), (self.r_grid, self.room[i]),
                 (self.s_grid, self.sec_of[i]))
        for grid, ent in grids:
            row = grid[ent][day]
            for c in range(start, start + s.duration):
                k = row[c]
                if delta > 0 and k >= 1:
                    self.hard += 1
                if delta < 0 and k >= 2:
                    self.hard -= 1
                row[c] = k + delta

    def place(self, i, day, start, room):
        """Place (or move) session i. Maintains hard/soft incrementally."""
        sec_key_old = (self.sec_of[i], self.day[i])
        teach_key_old = (self.t_of[i], self.day[i])
        sec_key_new = (self.sec_of[i], day)
        teach_key_new = (self.t_of[i], day)
        gkey = i  # group component is keyed by any member; use group tuple id
        gk = id(self.group_of[i])
        # subtract old components
        for k in {sec_key_old, sec_key_new}:
            self.soft -= self.sec_comp.get(k, 0.0)
        for k in {teach_key_old, teach_key_new}:
            self.soft -= self.teach_comp.get(k, 0.0)
        self.soft -= self.group_comp.get(gk, 0.0)
        # remove old placement
        if self.day[i] >= 0:
            self.hard -= self._session_violation(i, self.day[i], self.start[i], self.room[i])
            old_room = self.room[i]
            self._grid_touch(i, self.day[i], self.start[i], -1)
            self.sec_day[sec_key_old].discard(i)
            self.teach_day[teach_key_old].discard(i)
            self.room[i] = old_room
        # add new placement
        self.day[i], self.start[i], self.room[i] = day, start, room
        self._grid_touch(i, day, start, +1)
        self.hard += self._session_violation(i, day, start, room)
        self.sec_day.setdefault(sec_key_new, set()).add(i)
        self.teach_day.setdefault(teach_key_new, set()).add(i)
        # add new components
        for k in {sec_key_old, sec_key_new}:
            v = self._entity_day_comp(self.sec_day.get(k, ()), False, k)
            self.sec_comp[k] = v
            self.soft += v
        for k in {teach_key_old, teach_key_new}:
            v = self._entity_day_comp(self.teach_day.get(k, ()), True, k)
            self.teach_comp[k] = v
            self.soft += v
        v = self._group_comp(self.group_of[i])
        self.group_comp[gk] = v
        self.soft += v


    def unplace(self, i):
        """Remove session i completely (exact inverse of place())."""
        if self.day[i] < 0:
            return
        sec_key = (self.sec_of[i], self.day[i])
        teach_key = (self.t_of[i], self.day[i])
        gk = id(self.group_of[i])
        self.soft -= self.sec_comp.get(sec_key, 0.0)
        self.soft -= self.teach_comp.get(teach_key, 0.0)
        self.soft -= self.group_comp.get(gk, 0.0)
        self.hard -= self._session_violation(i, self.day[i], self.start[i], self.room[i])
        self._grid_touch(i, self.day[i], self.start[i], -1)
        self.sec_day[sec_key].discard(i)
        self.teach_day[teach_key].discard(i)
        self.day[i] = self.start[i] = self.room[i] = -1
        v = self._entity_day_comp(self.sec_day.get(sec_key, ()), False, sec_key)
        self.sec_comp[sec_key] = v
        self.soft += v
        v = self._entity_day_comp(self.teach_day.get(teach_key, ()), True, teach_key)
        self.teach_comp[teach_key] = v
        self.soft += v
        v = self._group_comp(self.group_of[i])
        self.group_comp[gk] = v
        self.soft += v

    @property
    def total(self):
        return HARD_W * self.hard + self.soft

    # ---------- verification ----------
    def full_evaluate(self):
        """Recompute (hard, soft) from the placement arrays alone."""
        tg = [[[0] * SLOTS_EXT for _ in range(5)] for _ in self.t_idx]
        rg = [[[0] * SLOTS_EXT for _ in range(5)] for _ in self.r_idx]
        sg = [[[0] * SLOTS_EXT for _ in range(5)] for _ in self.s_idx]
        hard = 0
        sec_day, teach_day = {}, {}
        for i, s in enumerate(self.sessions):
            d, st = self.day[i], self.start[i]
            for grid, ent in ((tg, self.t_of[i]), (rg, self.room[i]), (sg, self.sec_of[i])):
                for c in range(st, st + s.duration):
                    grid[ent][d][c] += 1
            hard += self._session_violation(i, d, st, self.room[i])
            sec_day.setdefault((self.sec_of[i], d), set()).add(i)
            teach_day.setdefault((self.t_of[i], d), set()).add(i)
        for grid in (tg, rg, sg):
            for ent in grid:
                for row in ent:
                    hard += sum(max(0, k - 1) for k in row)
        soft = 0.0
        for k, ids in sec_day.items():
            soft += self._entity_day_comp(ids, False, k)
        for k, ids in teach_day.items():
            soft += self._entity_day_comp(ids, True, k)
        for g in self.groups:
            soft += self._group_comp(g)
        return hard, soft
