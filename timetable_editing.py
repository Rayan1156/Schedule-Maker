"""
timetable_editing.py — Post-solve timetable editing for the app.

Once SA has produced a timetable, a user still needs to adjust it by
hand: move a session to another slot, swap two sessions, undo a change.
This module is the engine for that, plus the rule-based command parser
behind the app's little chat assistant ("move 12 to Tue 9:30",
"swap 12 and 30", "score", "undo", ...).

Everything works through evaluator.Evaluator's place/unplace, so the
hard/soft score after an edit is the same score the solvers optimise —
an edit that creates a clash shows up immediately as hard > 0 instead
of being silently allowed.

Snapshots are plain (day, start, room) array copies; restore() unplaces
every session and re-places it from the snapshot, then verifies the
incremental totals against full_evaluate().
"""

import re

from evaluator import HARD_W
from sa import DAY_NAMES, END_LABEL, START_LABEL

DAY_ALIASES = {}
for _i, _name in enumerate(["monday", "tuesday", "wednesday",
                            "thursday", "friday"]):
    DAY_ALIASES[_name] = _i
    DAY_ALIASES[_name[:3]] = _i
TIME_TO_START = {label: i for i, label in enumerate(START_LABEL)}


# ----------------------------------------------------------------------
# Snapshots / undo
# ----------------------------------------------------------------------
def snapshot(ev):
    return (list(ev.day), list(ev.start), list(ev.room))


def restore(ev, snap):
    days, starts, rooms = snap
    for i in range(ev.n):
        ev.unplace(i)
    for i in range(ev.n):
        if days[i] >= 0:
            ev.place(i, days[i], starts[i], rooms[i])
    hard, soft = ev.full_evaluate()
    assert hard == ev.hard and abs(soft - ev.soft) < 1e-6, \
        "restore: incremental/full evaluation mismatch"
    return hard, soft


# ----------------------------------------------------------------------
# Describing sessions
# ----------------------------------------------------------------------
def room_name(ev, i):
    return list(ev.ds.rooms)[ev.room[i]] if ev.room[i] >= 0 else "—"


def describe(ev, i):
    s = ev.sessions[i]
    if ev.day[i] < 0:
        when = "not placed"
    else:
        when = (f"{DAY_NAMES[ev.day[i]]} "
                f"{START_LABEL[ev.start[i]]}-"
                f"{END_LABEL[ev.start[i] + s.duration - 1]} "
                f"in {room_name(ev, i)}")
    return (f"#{s.id} {s.code} ({'Lab' if s.is_lab else 'Theory'}) · "
            f"{s.section} · {s.teacher} · {when}")


def find_by_code(ev, code):
    code = code.strip().upper()
    return [i for i, s in enumerate(ev.sessions) if s.code.upper() == code]


# ----------------------------------------------------------------------
# Move / swap — preview (no commit) and apply (commit)
# ----------------------------------------------------------------------
def preview_move(ev, i, day, start, room):
    """Score of the timetable if session i moved; state is restored."""
    snap = snapshot(ev)
    before = (ev.hard, ev.soft)
    ev.place(i, day, start, room)
    after = ev.full_evaluate()
    restore(ev, snap)
    return before, after


def apply_move(ev, i, day, start, room):
    ev.place(i, day, start, room)
    return ev.full_evaluate()


def _swap_targets(ev, a, b, swap_rooms):
    """Where a and b would land, or None if a position is not legal
    for the other session (duration / lab / blocked-slot rules)."""
    pa = (ev.day[b], ev.start[b])
    pb = (ev.day[a], ev.start[a])
    if pa not in ev.legal_set[a] or pb not in ev.legal_set[b]:
        return None
    ra = ev.room[b] if swap_rooms else ev.room[a]
    rb = ev.room[a] if swap_rooms else ev.room[b]
    if swap_rooms and (ra not in ev.rooms_for[a] or rb not in ev.rooms_for[b]):
        return None
    return (pa[0], pa[1], ra), (pb[0], pb[1], rb)


def preview_swap(ev, a, b, swap_rooms=False):
    targets = _swap_targets(ev, a, b, swap_rooms)
    if targets is None:
        return None
    (da, sa_, ra), (db, sb, rb) = targets
    snap = snapshot(ev)
    before = (ev.hard, ev.soft)
    ev.unplace(a)
    ev.unplace(b)
    ev.place(a, da, sa_, ra)
    ev.place(b, db, sb, rb)
    after = ev.full_evaluate()
    restore(ev, snap)
    return before, after


def apply_swap(ev, a, b, swap_rooms=False):
    targets = _swap_targets(ev, a, b, swap_rooms)
    if targets is None:
        return None
    (da, sa_, ra), (db, sb, rb) = targets
    ev.unplace(a)
    ev.unplace(b)
    ev.place(a, da, sa_, ra)
    ev.place(b, db, sb, rb)
    return ev.full_evaluate()


def score_line(hard, soft):
    return f"hard {hard}, soft {soft:.1f}"


# ----------------------------------------------------------------------
# Chat-assistant command parser (rule-based, no external API)
# ----------------------------------------------------------------------
HELP = (
    "I can edit the current timetable. Try:\n"
    "• `move 12 to Tue 9:30` — move session 12 (add `in B2` to set the room)\n"
    "• `move 12 to Tue slot 3`\n"
    "• `swap 12 and 30` — swap two sessions' times (`swap rooms too` "
    "also exchanges their rooms)\n"
    "• `show 12` — where a session sits now\n"
    "• `find CS101` — sessions of a course code\n"
    "• `score` — current hard/soft score\n"
    "• `undo` — take back the last edit\n"
    "Session numbers are the #IDs in the session table."
)


def _parse_day(text):
    for alias, idx in DAY_ALIASES.items():
        if re.search(rf"\b{alias}\b", text):
            return idx
    return None


def _parse_start(text):
    m = re.search(r"slot\s*(\d)", text)
    if m:
        idx = int(m.group(1)) - 1
        return idx if 0 <= idx <= 7 else None
    m = re.search(r"(\d{1,2}):(\d{2})", text)
    if m:
        label = f"{int(m.group(1))}:{m.group(2)}"
        return TIME_TO_START.get(label)
    return None


def parse_command(text):
    """Parse one chat message into an action dict (or {'cmd': 'unknown'})."""
    t = " " + text.strip().lower() + " "
    if any(w in t for w in (" help ", " commands ", " what can you do ")):
        return {"cmd": "help"}
    if " undo " in t:
        return {"cmd": "undo"}
    if " score " in t or " violations " in t:
        return {"cmd": "score"}
    m = re.search(r"swap\s+(?:session\s*)?(\d+)\s+(?:and|with)\s+(?:session\s*)?(\d+)",
                  t)
    if m:
        return {"cmd": "swap", "a": int(m.group(1)), "b": int(m.group(2)),
                "rooms": "room" in t}
    m = re.search(r"move\s+(?:session\s*)?(\d+)\s+to\s+(.+)", t)
    if m:
        rest = m.group(2)
        room = None
        rm = re.search(r"\bin\s+([a-z0-9\-]+)\s*$", rest)
        if rm:
            room = rm.group(1).upper()
        return {"cmd": "move", "i": int(m.group(1)),
                "day": _parse_day(rest), "start": _parse_start(rest),
                "room_name": room}
    m = re.search(r"(?:show|where is)\s+(?:session\s*)?(\d+)", t)
    if m:
        return {"cmd": "show", "i": int(m.group(1))}
    m = re.search(r"find\s+([a-z]{2,}\d{2,})", t)
    if m:
        return {"cmd": "find", "code": m.group(1).upper()}
    return {"cmd": "unknown"}


def id_to_index(ev, session_id):
    for i, s in enumerate(ev.sessions):
        if s.id == session_id:
            return i
    return None
