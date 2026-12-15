"""
dataset.py — Loader for the AI Assignment 3 timetable dataset.

Reads Timetable_Dataset_Template.xlsx and builds the internal representation
the solvers work with:

  * plain entities: sections, teachers, rooms, slots
  * courses expanded into SESSIONS using the fixed session rules:
        3-credit theory -> two sessions per week: one 2-hour + one 1-hour
        2-credit theory -> one session per week: 2 hours
        1-credit theory -> one session per week: 1 hour
        lab (1 credit)  -> one session per week: 3 consecutive hours

A "slot" is one hour. The week has 5 days x 8 slots = 40 slots; Friday
slots 5 and 6 are globally blocked (Jumma break 12:30-2:30).
"""

from dataclasses import dataclass, field
import openpyxl

DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri"]
SLOTS_PER_DAY = 8
BLOCKED = {(4, 5), (4, 6)}          # (day_index, slot_no) — Friday 5 & 6


@dataclass
class Section:
    name: str
    semester: int
    strength: int


@dataclass
class Teacher:
    name: str
    expertise: str
    max_load: int                    # max contact hours per week
    type: str                        # Full-time / Part-time / Visiting
    no_early_morning: bool
    rank: str
    unavailable: set = field(default_factory=set)   # {(day_idx, slot_no)}


@dataclass
class Room:
    name: str
    capacity: int
    type: str                        # Lecture / Lab
    floor: str


@dataclass
class Session:
    """One schedulable meeting of a course offering."""
    id: int
    code: str
    title: str
    section: str
    teacher: str
    duration: int                    # in slots (hours)
    is_lab: bool


@dataclass
class Dataset:
    sections: dict                   # name -> Section
    teachers: dict                   # name -> Teacher
    rooms: dict                      # name -> Room
    sessions: list                   # [Session]
    offerings: int                   # raw course rows in the workbook
    distinct_codes: int


def _rows(ws, first=4):
    """Yield workbook rows (as lists) from the first data row down.

    Rows are padded to 10 entries: a workbook saved from a copy whose
    sheets are narrower than the master (e.g. a Teachers sheet with no
    Rank column) must not crash the fixed column indices below."""
    for r in range(first, ws.max_row + 1):
        vals = [ws.cell(row=r, column=c).value for c in range(1, ws.max_column + 1)]
        if len(vals) < 10:
            vals += [None] * (10 - len(vals))
        if any(v is not None for v in vals):
            yield vals


def load_dataset(path):
    wb = openpyxl.load_workbook(path, data_only=True)

    sections = {}
    for v in _rows(wb["Sections"]):
        sections[v[1]] = Section(name=v[1], semester=v[2], strength=v[3])

    teachers = {}
    for v in _rows(wb["Teachers"]):
        if v[1] is None:
            continue
        teachers[v[1]] = Teacher(
            name=v[1], expertise=v[2] or "", max_load=v[3], type=v[4],
            no_early_morning=(v[5] == "Y"), rank=v[7] or "")

    # Availability sheet: row per teacher, one column per (day, slot).
    # Column layout: A = name, then Mon slots 1-8, Tue 1-8, ... Fri 1-8.
    av = wb["Availability"]
    for r in range(5, av.max_row + 1):
        name = av.cell(row=r, column=1).value
        if name not in teachers:
            continue
        for d in range(5):
            for s in range(1, SLOTS_PER_DAY + 1):
                col = 2 + d * SLOTS_PER_DAY + (s - 1)
                if av.cell(row=r, column=col).value == "X":
                    teachers[name].unavailable.add((d, s))

    rooms = {}
    for v in _rows(wb["Rooms"]):
        if v[1] is not None:
            rooms[v[1]] = Room(name=v[1], capacity=v[2], type=v[3], floor=v[4])

    sessions, codes, offerings = [], set(), 0
    sid = 0
    for v in _rows(wb["Courses"]):
        code, title, section, cr, typ, teacher = v[1], v[2], v[3], v[4], v[5], v[6]
        if code is None:
            continue
        offerings += 1
        codes.add(code)
        if typ == "Lab":
            blocks = [3]
        elif cr == 3:
            blocks = [2, 1]
        elif cr == 2:
            blocks = [2]
        else:
            blocks = [1]
        for dur in blocks:
            sid += 1
            sessions.append(Session(
                id=sid, code=code, title=title, section=section,
                teacher=teacher, duration=dur, is_lab=(typ == "Lab")))

    return Dataset(sections=sections, teachers=teachers, rooms=rooms,
                   sessions=sessions, offerings=offerings,
                   distinct_codes=len(codes))
