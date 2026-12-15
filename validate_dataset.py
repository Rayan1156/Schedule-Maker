"""
validate_dataset.py — Prove the dataset is internally consistent and
feasible BEFORE any solver runs on it.

Checks (each maps to a rule in the assignment brief):
  1. Brief minimums: >=101 course offerings, >=16 sections, >=35 teachers,
     >=8 lecture rooms + >=5 labs.
  2. Referential integrity: every session's section and teacher exist.
  3. Room capacity: every section fits in at least one room of the right
     kind (lecture room for theory, lab room for labs).
  4. Teacher load caps: assigned contact hours <= max weekly load.
  5. Availability sufficiency: a teacher's available slots cover their
     assigned hours, and every teacher has at least one run of consecutive
     available slots long enough for their longest session (3 for labs,
     2 for 2-hour classes) on a single day.
  6. Aggregate capacity: total demand fits in total room-slots; lab demand
     fits in lab room-slots; every section's demand fits its 38 usable
     weekly slots.
  7. Blocked slots: Friday slots 5-6 are never counted as usable.

Usage:  python validate_dataset.py [path-to-xlsx]
Exit code 0 = all checks passed.
"""

import sys
from collections import defaultdict
from dataset import load_dataset, DAYS, SLOTS_PER_DAY, BLOCKED

DEFAULT = "../files/Timetable_Dataset_Template.xlsx"
USABLE = [(d, s) for d in range(5) for s in range(1, SLOTS_PER_DAY + 1)
          if (d, s) not in BLOCKED]


def longest_run(slots):
    """Longest run of consecutive slot numbers in a set of (day, slot)."""
    best = 0
    for d in range(5):
        run = 0
        for s in range(1, SLOTS_PER_DAY + 1):
            run = run + 1 if (d, s) in slots else 0
            best = max(best, run)
    return best


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT
    ds = load_dataset(path)
    failures = []

    def check(label, ok, detail):
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}: {detail}")
        if not ok:
            failures.append(label)

    print(f"Dataset: {path}")
    print(f"  {ds.offerings} offerings ({ds.distinct_codes} distinct codes), "
          f"{len(ds.sessions)} sessions, {len(ds.sections)} sections, "
          f"{len(ds.teachers)} teachers, {len(ds.rooms)} rooms")

    print("\n1. Brief minimums")
    lec = sum(1 for r in ds.rooms.values() if r.type == "Lecture")
    lab = sum(1 for r in ds.rooms.values() if r.type == "Lab")
    check("courses >= 101", ds.offerings >= 101, f"{ds.offerings} offerings")
    check("sections >= 16", len(ds.sections) >= 16, f"{len(ds.sections)}")
    check("teachers >= 35", len(ds.teachers) >= 35, f"{len(ds.teachers)}")
    check("rooms 8 + 5", lec >= 8 and lab >= 5, f"{lec} lecture + {lab} labs")

    print("\n2. Referential integrity")
    bad = [s.id for s in ds.sessions
           if s.section not in ds.sections or s.teacher not in ds.teachers]
    check("all sessions reference real sections/teachers", not bad,
          f"{len(bad)} broken references")

    print("\n3. Room capacity vs section strength")
    max_lec = max(r.capacity for r in ds.rooms.values() if r.type == "Lecture")
    max_lab = max(r.capacity for r in ds.rooms.values() if r.type == "Lab")
    too_big = [n for n, s in ds.sections.items() if s.strength > max_lec]
    check("every section fits a lecture room", not too_big,
          f"largest section {max(s.strength for s in ds.sections.values())} "
          f"vs largest room {max_lec}")
    lab_sections = {s.section for s in ds.sessions if s.is_lab}
    too_big_lab = [n for n in lab_sections if ds.sections[n].strength > max_lab]
    check("every lab section fits a lab room", not too_big_lab,
          f"largest lab room {max_lab}")

    print("\n4. Teacher load caps")
    hours = defaultdict(int)
    for s in ds.sessions:
        hours[s.teacher] += s.duration
    over = [n for n, h in hours.items() if h > ds.teachers[n].max_load]
    check("assigned hours <= cap for all teachers", not over,
          f"total demand {sum(hours.values())} hrs vs capacity "
          f"{sum(t.max_load for t in ds.teachers.values())} hrs")

    print("\n5. Availability sufficiency")
    insuff, no_run = [], []
    longest = defaultdict(int)
    for s in ds.sessions:
        longest[s.teacher] = max(longest[s.teacher], s.duration)
    for n, t in ds.teachers.items():
        avail = [x for x in USABLE if x not in t.unavailable]
        if hours.get(n, 0) > len(avail):
            insuff.append(n)
        if longest_run(set(avail)) < longest.get(n, 0):
            no_run.append(n)
    check("available slots cover assigned hours", not insuff,
          f"{len(insuff)} teachers short")
    check("consecutive run exists for longest session", not no_run,
          f"{len(no_run)} teachers cannot fit their longest block")

    print("\n6. Aggregate capacity")
    total_slots = len(ds.rooms) * len(USABLE)
    lab_slots = lab * len(USABLE)
    demand = sum(s.duration for s in ds.sessions)
    lab_demand = sum(s.duration for s in ds.sessions if s.is_lab)
    check("total demand fits room-slots", demand <= total_slots,
          f"{demand} of {total_slots} room-slots ({demand / total_slots:.0%})")
    check("lab demand fits lab room-slots", lab_demand <= lab_slots,
          f"{lab_demand} of {lab_slots} ({lab_demand / lab_slots:.0%})")
    per_section = defaultdict(int)
    for s in ds.sessions:
        per_section[s.section] += s.duration
    busiest = max(per_section.items(), key=lambda x: x[1])
    check("busiest section fits its week", busiest[1] <= len(USABLE),
          f"{busiest[0]} needs {busiest[1]} of {len(USABLE)} slots")

    print("\n" + ("ALL CHECKS PASSED" if not failures
                  else f"FAILED: {', '.join(failures)}"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
