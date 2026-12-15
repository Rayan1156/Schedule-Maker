"""
server.py — Flask backend for the JavaScript timetable-scheduler UI.

The Python solvers are NOT ported: this server imports the project's
own modules (dataset.py, evaluator.py, sa.py, ga.py,
timetable_editing.py) from the parent code/ folder and exposes them
over JSON. The page in static/index.html is the primary UI; the
Streamlit app (../app.py) stays untouched as the fallback and still
owns data entry (add/edit courses, teachers, rooms, sections).

Run model: single-user, local. The server holds the loaded dataset,
the current Evaluator (the live solution) and an undo stack in
memory. A lock serialises requests so a 30 s solver run and an edit
can never interleave on the same Evaluator.

    pip install flask openpyxl
    python server.py            # http://127.0.0.1:5000

Two helpers are copied verbatim from app.py because they are pure
functions trapped in a Streamlit file: breakdown() (the soft-term
decomposition the Constraint-breakdown view draws) and repair() /
_greedy_place_affected() (the Re-schedule tab's disruption repair).
The chat assistant is app.py's execute_chat_command() re-based on
this server's state instead of st.session_state — the parser and the
edit operations themselves are timetable_editing.py's, unchanged.
"""

import copy
import csv
import io
import os
import sys
import tempfile
import threading

from flask import Flask, jsonify, request, send_from_directory

HERE = os.path.dirname(os.path.abspath(__file__))
CODE_DIR = os.path.dirname(HERE)
sys.path.insert(0, CODE_DIR)

from dataset import load_dataset                      # noqa: E402
from evaluator import (                               # noqa: E402
    BLOCKED_IDX, W_CONSEC, W_EARLY, W_GAP, W_LASTSLOT, W_LOAD,
    W_ROOMSWITCH, W_SAMEDAY, Evaluator,
)
from ga import run_ga                                 # noqa: E402
from sa import DAY_NAMES, END_LABEL, START_LABEL, anneal  # noqa: E402
from timetable_editing import (                       # noqa: E402
    HELP, apply_move, apply_swap, describe, find_by_code, id_to_index,
    parse_command, restore, score_line, snapshot,
)

DEFAULT_DATA = os.path.join(CODE_DIR, "Timetable_Dataset.xlsx")

# Deploy shim: the dataset ships base64-encoded (text-only push); decode once.
if not os.path.exists(DEFAULT_DATA):
    import base64 as _b64
    with open(DEFAULT_DATA + ".b64", "rb") as _f:
        _raw = _b64.b64decode(_f.read())
    with open(DEFAULT_DATA, "wb") as _f:
        _f.write(_raw)
os.makedirs(os.path.join(CODE_DIR, "output"), exist_ok=True)

app = Flask(__name__, static_folder=None)
LOCK = threading.Lock()


# ----------------------------------------------------------------------
# Server state (single user, in memory)
# ----------------------------------------------------------------------
class State:
    def __init__(self):
        self.ds = load_dataset(DEFAULT_DATA)
        self.dataset_name = os.path.basename(DEFAULT_DATA)
        self.ev = None            # current Evaluator (the live solution)
        self.summary = None       # last solver summary (+ "algorithm")
        self.algorithm = "sa"     # last selected algorithm ("sa"/"ga")
        self.seed = 1
        self.seconds = 30
        self.undo = []            # [(label, snapshot), ...]
        self.edit_log = []        # human-readable edit history


STATE = State()


# ----------------------------------------------------------------------
# Copied from app.py (pure functions — see module docstring)
# ----------------------------------------------------------------------
def breakdown(ev):
    """Soft-cost breakdown by term, recomputed from the placement.

    Uses the same weights as evaluator.py. Hard violations are reported
    separately (ev.hard); a clean run has hard = 0 and everything below
    is soft penalty only.
    """
    out = {"Daily gaps (section + teacher days)": 0.0, ">3 consecutive": 0.0,
           "Room switching": 0.0,
           "Theory in last slot": 0.0, "Same-day course sessions": 0.0,
           "Teacher daily-load imbalance": 0.0, "Early-morning penalty": 0.0}
    sec_day, teach_day = {}, {}
    for i, s in enumerate(ev.sessions):
        sec_day.setdefault((s.section, ev.day[i]), []).append(i)
        teach_day.setdefault((s.teacher, ev.day[i]), []).append(i)
    for (sec, _d), ids in sec_day.items():
        cells, rooms = set(), set()
        for i in ids:
            cells.update(range(ev.start[i], ev.start[i] + ev.sessions[i].duration))
            rooms.add(ev.room[i])
            if not ev.sessions[i].is_lab and \
                    ev.start[i] + ev.sessions[i].duration - 1 == 7:
                # The evaluator counts a last-slot theory session in BOTH
                # the section-day and the teacher-day component.
                out["Theory in last slot"] += W_LASTSLOT
        ordered = sorted(cells)
        out["Daily gaps (section + teacher days)"] += W_GAP * (
            (ordered[-1] - ordered[0] + 1) - len(ordered))
        run, prev = 0, -2
        for c in ordered:
            run = run + 1 if c == prev + 1 else 1
            prev = c
            if run > 3:
                out[">3 consecutive"] += W_CONSEC
        out["Room switching"] += W_ROOMSWITCH * max(0, len(rooms) - 1)
    for (tch, _d), ids in teach_day.items():
        cells = set()
        for i in ids:
            s = ev.sessions[i]
            cells.update(range(ev.start[i], ev.start[i] + s.duration))
            if not s.is_lab and ev.start[i] + s.duration - 1 == 7:
                out["Theory in last slot"] += W_LASTSLOT
            if ev.ds.teachers[tch].no_early_morning and ev.start[i] == 0:
                out["Early-morning penalty"] += W_EARLY
        ordered = sorted(cells)
        # The evaluator also charges a teacher's idle gaps, same as a
        # section's — a teacher with a hole in their day pays for it too.
        out["Daily gaps (section + teacher days)"] += W_GAP * (
            (ordered[-1] - ordered[0] + 1)
            - len(ordered)) if cells else 0.0
        run, prev = 0, -2
        for c in ordered:
            run = run + 1 if c == prev + 1 else 1
            prev = c
            if run > 3:
                out[">3 consecutive"] += W_CONSEC
        out["Teacher daily-load imbalance"] += W_LOAD * len(cells) ** 2
    for g in ev.groups:
        if len(g) < 2:
            continue
        days = {ev.day[i] for i in g}
        out["Same-day course sessions"] += W_SAMEDAY * (len(g) - len(days)) \
            if len(days) < len(g) else 0.0
    return {k: round(v, 1) for k, v in out.items()}


def _greedy_place_affected(ev, affected):
    """Cheapest-legal re-placement for sessions already unplaced on ev.
    Returns (placed, failed) index lists."""
    affected = sorted(affected,
                      key=lambda i: (-ev.sessions[i].duration,
                                     -ev.strength[i]))
    placed, failed = [], []
    for i in affected:
        base = ev.total
        best, best_pos = None, None
        for (d, st) in ev.legal[i]:
            for rm in ev.rooms_for[i]:
                ev.place(i, d, st, rm)
                delta = ev.total - base
                ev.unplace(i)
                if best is None or delta < best:
                    best, best_pos = delta, (d, st, rm)
        if best_pos is None:
            failed.append(i)
        else:
            ev.place(i, *best_pos)
            placed.append(i)
    return placed, failed


def repair(ev, kind, name, substitute=None):
    """Repair a timetable after a disruption, moving only what it hits.

    * Room closed: the affected sessions keep their teacher and section
      and are re-placed in another room/time. The evaluator is mutated
      in place and returned.
    * Teacher dropped out: the affected sessions are reassigned to
      `substitute`; they are rebuilt on a fresh evaluator over a copied
      dataset, every unaffected session frozen at its old slot, and
      only the affected ones re-placed. Returns (report, new_ev).
    """
    if kind == "Teacher":
        if not substitute or substitute == name:
            raise ValueError("pick a substitute teacher (not the one "
                             "who dropped out)")
        affected = [i for i, s in enumerate(ev.sessions)
                    if s.teacher == name]
        before_hard, before_soft = ev.full_evaluate()
        ds2 = copy.deepcopy(ev.ds)
        for i in affected:
            ds2.sessions[i].teacher = substitute
        ev2 = Evaluator(ds2)
        keep = set(range(ev.n)) - set(affected)
        for i in sorted(keep):
            ev2.place(i, ev.day[i], ev.start[i], ev.room[i])
        placed, failed = _greedy_place_affected(ev2, affected)
        after_hard, after_soft = ev2.full_evaluate()
        sub_hours = sum(s.duration for s in ev2.sessions
                        if s.teacher == substitute)
        sub_cap = ev2.ds.teachers[substitute].max_load
        report = {"affected": len(affected), "placed": len(placed),
                  "failed": len(failed),
                  "failed_sessions": [
                      ev2.sessions[i].code + " / " + ev2.sessions[i].section
                      for i in failed],
                  "before": (before_hard, round(before_soft, 1)),
                  "after": (after_hard, round(after_soft, 1)),
                  "substitute": substitute,
                  "substitute_load": (sub_hours, sub_cap)}
        return report, ev2

    # Room closed.
    room_names = list(ev.ds.rooms)
    affected = [i for i in range(ev.n) if room_names[ev.room[i]] == name]
    before_hard, before_soft = ev.full_evaluate()
    for i in affected:
        ev.unplace(i)
    # The closed room must not be offered as a destination.
    closed_idx = ev.r_idx[name]
    rooms_for_backup = ev.rooms_for
    ev.rooms_for = [[rm for rm in rooms if rm != closed_idx]
                    for rooms in ev.rooms_for]
    try:
        placed, failed = _greedy_place_affected(ev, affected)
    finally:
        ev.rooms_for = rooms_for_backup
    after_hard, after_soft = ev.full_evaluate()
    report = {"affected": len(affected), "placed": len(placed),
              "failed": len(failed),
              "failed_sessions": [ev.sessions[i].code + " / " +
                                  ev.sessions[i].section for i in failed],
              "before": (before_hard, round(before_soft, 1)),
              "after": (after_hard, round(after_soft, 1))}
    return report, ev


# ----------------------------------------------------------------------
# State serialisation
# ----------------------------------------------------------------------
def state_payload():
    ds = STATE.ds
    payload = {
        "counts": {
            "offerings": ds.offerings,
            "distinct_codes": ds.distinct_codes,
            "sessions": len(ds.sessions),
            "sections": len(ds.sections),
            "teachers": len(ds.teachers),
            "rooms": len(ds.rooms),
        },
        "days": DAY_NAMES,
        "slots": [{"start": START_LABEL[i], "end": END_LABEL[i],
                   "label": f"{START_LABEL[i]}–{END_LABEL[i]}"}
                  for i in range(9)],
        "blocked": sorted([list(p) for p in BLOCKED_IDX]),
        "sections": list(ds.sections),
        "teachers": list(ds.teachers),
        "rooms": list(ds.rooms),
        "teachers_meta": {
            n: {"expertise": t.expertise, "max_load": t.max_load,
                "type": t.type, "rank": t.rank,
                "no_early_morning": t.no_early_morning}
            for n, t in ds.teachers.items()},
        "rooms_meta": {
            n: {"capacity": r.capacity, "type": r.type, "floor": r.floor}
            for n, r in ds.rooms.items()},
        "sections_meta": {
            n: {"semester": s.semester, "strength": s.strength}
            for n, s in ds.sections.items()},
        "algorithm": STATE.algorithm,
        "dataset_file": STATE.dataset_name,
        "has_solution": STATE.ev is not None,
        "summary": STATE.summary,
        "score": None,
        "breakdown": None,
        "sessions": [],
        "undo_depth": len(STATE.undo),
        "edit_log": STATE.edit_log[-30:],
    }
    ev = STATE.ev
    if ev is not None:
        hard, soft = ev.full_evaluate()
        payload["score"] = {"hard": hard, "soft": round(soft, 1)}
        payload["breakdown"] = breakdown(ev)
        room_names = list(ds.rooms)
        rows = []
        for i, s in enumerate(ev.sessions):
            rows.append({
                "id": s.id, "code": s.code, "title": s.title,
                "section": s.section, "teacher": s.teacher,
                "room": room_names[ev.room[i]] if ev.room[i] >= 0 else None,
                "day": ev.day[i], "start": ev.start[i],
                "duration": s.duration,
                "is_lab": s.is_lab,
                "type": "Lab" if s.is_lab else "Theory",
                "start_label": START_LABEL[ev.start[i]] if ev.start[i] >= 0 else None,
                "end_label": (END_LABEL[ev.start[i] + s.duration - 1]
                              if ev.start[i] >= 0 else None),
            })
        payload["sessions"] = rows
    return payload


def push_undo(label):
    STATE.undo.append((label, snapshot(STATE.ev)))


def sync_summary():
    ev = STATE.ev
    hard, soft = ev.full_evaluate()
    if STATE.summary is not None:
        STATE.summary = {**STATE.summary,
                         "final": {"hard": hard, "soft": round(soft, 1)}}
    return hard, soft


def do_undo():
    if not STATE.undo:
        return None
    label, snap = STATE.undo.pop()
    restore(STATE.ev, snap)
    sync_summary()
    STATE.edit_log.append(f"Undid: {label}")
    return label


def run_solver(algorithm, seed, seconds):
    """Fresh Evaluator + solver run; replaces the current solution
    exactly like app.py's sidebar Run button (undo/edit history reset)."""
    ev = Evaluator(STATE.ds)
    if algorithm == "ga":
        summary = run_ga(ev, float(seconds), int(seed))
    else:
        summary = anneal(ev, float(seconds), int(seed))
    summary["algorithm"] = algorithm.upper()
    hard, soft = ev.full_evaluate()
    assert hard == ev.hard and abs(soft - ev.soft) < 1e-6, \
        "delta/full evaluation mismatch"
    STATE.ev = ev
    STATE.summary = summary
    STATE.algorithm = algorithm
    STATE.seed, STATE.seconds = int(seed), seconds
    STATE.undo = []
    STATE.edit_log = []
    return summary


# ----------------------------------------------------------------------
# Routes
# ----------------------------------------------------------------------
@app.get("/")
def index():
    return send_from_directory(os.path.join(HERE, "static"), "index.html")


@app.get("/api/state")
def api_state():
    with LOCK:
        return jsonify(state_payload())


@app.post("/api/dataset")
def api_dataset():
    """Swap the dataset the JS app solves on, from the UI itself.

    Accepts a multipart upload (field "file", a .xlsx workbook in the
    template's layout: Sections / Teachers / Availability / Rooms /
    Courses sheets, data rows from row 4, code in column B) or a JSON
    body {"restore": true} to go back to the project's template file.

    The new workbook is loaded and checked BEFORE anything is swapped,
    so a bad file leaves the current dataset and solution untouched:
    it must parse, produce at least one session, and every session
    must reference a real section and teacher (a broken reference
    would crash the Evaluator). Brief minimums (101 offerings etc.)
    are NOT enforced here — a smaller test workbook is a legitimate
    thing to try — but they are reported as a warning. Swapping
    clears the current solution, undo stack and edit log, exactly
    like the Streamlit app's uploader does; the uploaded file is
    kept at code/output/uploaded_dataset.xlsx, the same place the
    Streamlit app keeps it.
    """
    with LOCK:
        # Restore the template dataset.
        if request.is_json:
            body = request.get_json(silent=True) or {}
            if body.get("restore"):
                try:
                    ds = load_dataset(DEFAULT_DATA)
                except Exception as exc:  # pragma: no cover - template is known good
                    return jsonify({"error": f"could not reload the template dataset: {exc}"}), 500
                STATE.ds = ds
                STATE.dataset_name = os.path.basename(DEFAULT_DATA)
                STATE.ev = None
                STATE.summary = None
                STATE.undo = []
                STATE.edit_log = []
                payload = state_payload()
                payload["message"] = (f"Restored {STATE.dataset_name} — "
                                      f"{ds.offerings} offerings · {len(ds.sessions)} sessions. "
                                      "Run the solver again.")
                return jsonify(payload)
            return jsonify({"error": "send a .xlsx file (field 'file') or {\"restore\": true}"}), 400

        f = request.files.get("file")
        if f is None or not f.filename:
            return jsonify({"error": "no file received — pick a .xlsx workbook first"}), 400
        if not f.filename.lower().endswith(".xlsx"):
            return jsonify({"error": "that file isn't a .xlsx workbook"}), 400

        tmp = tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False)
        try:
            f.save(tmp.name)
            tmp.close()
            try:
                ds = load_dataset(tmp.name)
            except Exception as exc:
                return jsonify({
                    "error": (f"could not read that workbook as a timetable dataset: {exc}. "
                              "It needs the template's sheets (Sections, Teachers, "
                              "Availability, Rooms, Courses) with data rows from row 4."),
                    **state_payload()}), 400
            if not ds.sessions:
                return jsonify({
                    "error": ("this workbook produced 0 sessions — its Courses sheet looks "
                              "empty or in a different layout (the loader expects course "
                              "rows from row 4, code in column B). Nothing was changed."),
                    **state_payload()}), 400
            broken = [s.id for s in ds.sessions
                      if s.section not in ds.sections or s.teacher not in ds.teachers]
            if broken:
                return jsonify({
                    "error": (f"{len(broken)} session(s) reference a section or teacher "
                              "that isn't in this workbook (first bad session IDs: "
                              f"{broken[:5]}). Fix the Courses sheet and try again — "
                              "nothing was changed."),
                    **state_payload()}), 400

            warnings = []
            if ds.offerings < 101 or len(ds.sections) < 16 or len(ds.teachers) < 35:
                warnings.append(
                    f"below the brief's minimums ({ds.offerings} offerings, "
                    f"{len(ds.sections)} sections, {len(ds.teachers)} teachers) — "
                    "fine for testing, not for submission")
            from collections import defaultdict as _dd
            hours = _dd(int)
            for s in ds.sessions:
                hours[s.teacher] += s.duration
            over = [n for n, h in hours.items() if h > ds.teachers[n].max_load]
            if over:
                warnings.append(f"{len(over)} teacher(s) over their load cap "
                                f"({', '.join(over[:3])}) — the solver will report "
                                "hard violations for those")

            saved = os.path.join(CODE_DIR, "output", "uploaded_dataset.xlsx")
            os.makedirs(os.path.dirname(saved), exist_ok=True)
            with open(tmp.name, "rb") as src, open(saved, "wb") as dst:
                dst.write(src.read())
            STATE.ds = ds
            STATE.dataset_name = f.filename
            STATE.ev = None
            STATE.summary = None
            STATE.undo = []
            STATE.edit_log = []
            payload = state_payload()
            payload["message"] = (
                f"Loaded {f.filename} — {ds.offerings} offerings "
                f"({ds.distinct_codes} distinct codes) · {len(ds.sessions)} sessions · "
                f"{len(ds.sections)} sections · {len(ds.teachers)} teachers · "
                f"{len(ds.rooms)} rooms. Previous solution cleared — run the solver again.")
            payload["warnings"] = warnings
            return jsonify(payload)
        finally:
            if os.path.exists(tmp.name):
                os.unlink(tmp.name)


@app.post("/api/run")
def api_run():
    body = request.get_json(force=True, silent=True) or {}
    algorithm = str(body.get("algorithm", "sa")).lower()
    if algorithm not in ("sa", "ga"):
        return jsonify({"error": "algorithm must be 'sa' or 'ga'"}), 400
    seed = int(body.get("seed", 1))
    seconds = body.get("seconds", 30)
    with LOCK:
        summary = run_solver(algorithm, seed, seconds)
        payload = state_payload()
    payload["run_summary"] = summary
    return jsonify(payload)


@app.post("/api/move")
def api_move():
    body = request.get_json(force=True, silent=True) or {}
    with LOCK:
        ev = STATE.ev
        if ev is None:
            return jsonify({"error": "no solution yet — run the solver first"}), 400
        i = id_to_index(ev, int(body.get("session_id", -1)))
        if i is None:
            return jsonify({"error": f"no session with ID {body.get('session_id')}"}), 404
        day, start = int(body["day"]), int(body["start"])
        if (day, start) not in ev.legal_set[i]:
            return jsonify({
                "error": "that slot isn't legal for this session "
                         "(duration, lab hours or the Friday break rule it out)",
                **state_payload()}), 400
        before_hard, before_soft = ev.full_evaluate()
        snap = snapshot(ev)  # undo point = state BEFORE the move
        # Room choice: keep the session's room if it scores best at the
        # target; otherwise take the best-scoring type-correct room —
        # the click sets the time, the engine picks the room.
        best = None
        for rm in ev.rooms_for[i]:
            ev.place(i, day, start, rm)
            cand = (ev.hard, ev.soft, rm)
            if best is None or cand < best:
                best = cand
        ev.place(i, day, start, best[2])
        STATE.undo.append((f"move #{ev.sessions[i].id}", snap))
        hard, soft = ev.full_evaluate()
        sync_summary()
        STATE.edit_log.append(f"Move: {describe(ev, i)}")
        payload = state_payload()
        payload["warning"] = (
            f"⚠️ This move raised hard violations "
            f"({before_hard} → {hard}) — Undo takes it back."
            if hard > before_hard else None)
        payload["message"] = f"Moved — now {score_line(hard, soft)}."
        return jsonify(payload)


@app.post("/api/swap")
def api_swap():
    body = request.get_json(force=True, silent=True) or {}
    with LOCK:
        ev = STATE.ev
        if ev is None:
            return jsonify({"error": "no solution yet — run the solver first"}), 400
        a = id_to_index(ev, int(body.get("a", -1)))
        b = id_to_index(ev, int(body.get("b", -1)))
        if a is None or b is None:
            return jsonify({"error": "one of those session IDs doesn't exist"}), 404
        if a == b:
            return jsonify({"error": "pick two different sessions"}), 400
        before_hard, _ = ev.full_evaluate()
        snap = snapshot(ev)
        res = apply_swap(ev, a, b, swap_rooms=bool(body.get("swap_rooms", False)))
        if res is None:
            return jsonify({
                "error": "can't swap those two — a session wouldn't fit the "
                         "other's slot (different duration, lab rules or the "
                         "Friday break). Nothing was changed.",
                **state_payload()}), 400
        STATE.undo.append((f"swap #{ev.sessions[a].id} <-> "
                           f"#{ev.sessions[b].id}", snap))
        hard, soft = res
        sync_summary()
        STATE.edit_log.append(
            f"Swap: #{ev.sessions[a].id} <-> #{ev.sessions[b].id}")
        payload = state_payload()
        payload["warning"] = (
            f"⚠️ This swap raised hard violations "
            f"({before_hard} → {hard}) — Undo takes it back."
            if hard > before_hard else None)
        payload["message"] = f"Swapped — now {score_line(hard, soft)}."
        return jsonify(payload)


@app.post("/api/undo")
def api_undo():
    with LOCK:
        if STATE.ev is None:
            return jsonify({"error": "no solution yet — run the solver first"}), 400
        label = do_undo()
        payload = state_payload()
        payload["message"] = (f"Undid: {label}." if label
                              else "Nothing to undo.")
        return jsonify(payload)


@app.post("/api/reschedule")
def api_reschedule():
    """Two modes, mirroring the app:
    * With a disruption body {kind: "teacher"|"room", name, substitute}
      → app.py Tab 4's repair(): only the affected sessions move.
    * With no disruption → re-run the currently selected algorithm
      (fresh Evaluator, last seed/seconds), like pressing Run again.
    """
    body = request.get_json(force=True, silent=True) or {}
    with LOCK:
        ev = STATE.ev
        kind = body.get("kind")
        if kind in ("teacher", "room"):
            if ev is None:
                return jsonify({"error": "no solution yet — run the solver first"}), 400
            name = body.get("name")
            substitute = body.get("substitute")
            k = "Teacher" if kind == "teacher" else "Room"
            valid = STATE.ds.teachers if k == "Teacher" else STATE.ds.rooms
            if name not in valid:
                return jsonify({"error": f"unknown {kind}: {name}"}), 404
            push_undo(f"repair: {kind} {name}")
            try:
                report, ev_out = repair(ev, k, name, substitute=substitute)
            except ValueError as exc:
                STATE.undo.pop()
                return jsonify({"error": str(exc), **state_payload()}), 400
            STATE.ev = ev_out
            STATE.summary = {**(STATE.summary or {}),
                             "final": {"hard": report["after"][0],
                                       "soft": report["after"][1]}}
            STATE.edit_log.append(
                f"Re-schedule ({kind} {name}): {report['placed']}/"
                f"{report['affected']} sessions re-placed")
            payload = state_payload()
            payload["report"] = {
                **report,
                "before": list(report["before"]),
                "after": list(report["after"]),
                "substitute_load": (list(report["substitute_load"])
                                    if "substitute_load" in report else None),
            }
            return jsonify(payload)
        # No disruption: re-run the current algorithm.
        summary = run_solver(STATE.algorithm, STATE.seed, STATE.seconds)
        payload = state_payload()
        payload["run_summary"] = summary
        payload["message"] = (f"Re-ran {summary['algorithm']} — "
                              f"{score_line(summary['final']['hard'], summary['final']['soft'])}.")
        return jsonify(payload)


@app.post("/api/chat")
def api_chat():
    body = request.get_json(force=True, silent=True) or {}
    text = str(body.get("text", ""))
    with LOCK:
        reply = execute_chat_command(text)
        payload = state_payload()
    payload["reply"] = reply
    return jsonify(payload)


@app.get("/api/export.csv")
def api_export_csv():
    with LOCK:
        ev = STATE.ev
        if ev is None:
            return jsonify({"error": "no solution yet — run the solver first"}), 400
        room_names = list(STATE.ds.rooms)
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["Session", "Course", "Title", "Section", "Teacher",
                    "Day", "Start", "End", "Room", "Type"])
        for i, s in enumerate(ev.sessions):
            w.writerow([s.id, s.code, s.title, s.section, s.teacher,
                        DAY_NAMES[ev.day[i]], START_LABEL[ev.start[i]],
                        END_LABEL[ev.start[i] + s.duration - 1],
                        room_names[ev.room[i]],
                        "Lab" if s.is_lab else "Theory"])
        return app.response_class(
            buf.getvalue(), mimetype="text/csv",
            headers={"Content-Disposition":
                     "attachment; filename=solution.csv"})


# ----------------------------------------------------------------------
# Chat assistant — app.py's execute_chat_command on server state
# ----------------------------------------------------------------------
def execute_chat_command(text):
    ev = STATE.ev
    if ev is None:
        return ("Run the solver first (SA or GA) — I edit a timetable "
                "that already exists.")
    cmd = parse_command(text)
    c = cmd["cmd"]
    if c == "help":
        return HELP
    if c == "score":
        hard, soft = ev.full_evaluate()
        return (f"Current score — {score_line(hard, soft)}."
                + (" The timetable is fully legal." if hard == 0 else
                   " ⚠️ Hard violations present — an edit created a clash "
                   "or an illegal placement. `undo` takes it back."))
    if c == "undo":
        label = do_undo()
        return (f"Undid: {label}. Score now "
                f"{score_line(*ev.full_evaluate())}." if label
                else "Nothing to undo.")
    if c == "show":
        i = id_to_index(ev, cmd["i"])
        return describe(ev, i) if i is not None else \
            f"No session with ID {cmd['i']}."
    if c == "find":
        idxs = find_by_code(ev, cmd["code"])
        if not idxs:
            return f"No sessions found for course code {cmd['code']}."
        return "\n".join(describe(ev, i) for i in idxs)
    if c == "move":
        i = id_to_index(ev, cmd["i"])
        if i is None:
            return f"No session with ID {cmd['i']}."
        if cmd["day"] is None or cmd["start"] is None:
            return ("I need a day and a start time, e.g. "
                    "`move 12 to Tue 9:30` or `move 12 to Tue slot 3`.")
        if (cmd["day"], cmd["start"]) not in ev.legal_set[i]:
            return (f"That slot isn't legal for session {cmd['i']} "
                    "(duration, lab hours or the Friday break rule it out).")
        room = ev.room[i]
        if cmd["room_name"]:
            match = [r for r, n in enumerate(ev.ds.rooms)
                     if n.upper() == cmd["room_name"]]
            if not match:
                return f"I don't know a room called {cmd['room_name']}."
            room = match[0]
            if room not in ev.rooms_for[i]:
                return (f"{cmd['room_name']} is the wrong type for this "
                        "session (lab vs lecture room).")
        push_undo(f"move #{cmd['i']} (chat)")
        hard, soft = apply_move(ev, i, cmd["day"], cmd["start"], room)
        sync_summary()
        STATE.edit_log.append(f"Chat move: {describe(ev, i)}")
        return (f"Moved. Now: {describe(ev, i)}\n"
                f"Score — {score_line(hard, soft)}."
                + (" ⚠️ This created hard violations." if hard else ""))
    if c == "swap":
        a, b = id_to_index(ev, cmd["a"]), id_to_index(ev, cmd["b"])
        if a is None or b is None:
            return "One of those session IDs doesn't exist."
        push_undo(f"swap #{cmd['a']} <-> #{cmd['b']} (chat)")
        res = apply_swap(ev, a, b, swap_rooms=cmd["rooms"])
        if res is None:
            STATE.undo.pop()
            return ("Can't swap those two — a session wouldn't fit the "
                    "other's slot (different duration, lab rules or the "
                    "Friday break). Nothing was changed.")
        hard, soft = res
        sync_summary()
        STATE.edit_log.append(f"Chat swap: #{cmd['a']} <-> #{cmd['b']}")
        return (f"Swapped.\n{describe(ev, a)}\n{describe(ev, b)}\n"
                f"Score — {score_line(hard, soft)}."
                + (" ⚠️ This created hard violations." if hard else ""))
    return ("I didn't understand that.\n" + HELP)


if __name__ == "__main__":
    print(f"Dataset: {STATE.ds.offerings} offerings · "
          f"{len(STATE.ds.sessions)} sessions · "
          f"{len(STATE.ds.teachers)} teachers · "
          f"{len(STATE.ds.rooms)} rooms")
    print("Timetable Scheduler web UI → http://127.0.0.1:5000")
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), threaded=True)
