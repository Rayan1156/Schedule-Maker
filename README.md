# AI Assignment 3 — Intelligent University Timetable Scheduling

Simulated Annealing (champion) vs memetic decoder-GA (challenger) for
Bahria University Lahore CS department timetabling.

## Layout
- `../files/Timetable_Dataset_Template.xlsx` — the dataset workbook
  (16 sections, 35 teachers, 13 rooms, 102 course offerings, 40 slots/week)
- `dataset.py` — loads the workbook, expands courses into 142 sessions
  (3-Cr theory = 2h + 1h sessions, 2-Cr = one 2h session, lab = one 3h block)
- `validate_dataset.py` — proves the dataset meets the brief's minimums
  and is feasible before any solver runs
- `evaluator.py` — the shared cost model (hard + weighted soft constraints)
  with incremental (delta) evaluation; both solvers use it
- `sa.py` — Simulated Annealing solver (greedy construction + cold polish)
- `ga.py` — memetic decoder-GA solver (priority-permutation chromosome,
  greedy decoder, SA-style polish of each individual)
- `experiments.py` — the 10-seed SA-vs-GA harness (main comparison,
  convergence, scalability, reheating ablation); results in
  `output/experiments_summary.md`
- `timetable_editing.py` — post-solve editing engine: session move/swap
  with preview + undo snapshots, and the rule-based chat-command parser
- `output/` — solution CSVs and run summaries

## Run
```
pip install openpyxl
python validate_dataset.py
python sa.py --seconds 30 --seed 1
```

## Web app (primary UI, added 2026-12-08)
- `webapp/server.py` — a small Flask server that imports the modules
  above (nothing is ported) and exposes them over JSON
  (`/api/state`, `/api/run`, `/api/move`, `/api/swap`, `/api/undo`,
  `/api/reschedule`, `/api/chat`, `/api/export.csv`)
- `webapp/static/index.html` — one self-contained page (vanilla JS,
  no build step) in the dark "Study Planner" dashboard style:
  icon rail, featured solver card, glowing schedule grid, syllabus-
  style breakdown bars, click-to-move / swap editing, the same
  rule-based chat assistant, and the same re-schedule repair
  (teacher-out / room-closed) as the Streamlit app
```
pip install flask openpyxl
python webapp/server.py        # http://127.0.0.1:5000
```
The Streamlit `app.py` stays as the fallback UI and is still the
only place with data entry (add/edit courses, teachers, rooms,
sections and teacher preferences).

## Status
Dataset complete and validated. SA working: soft cost 421.6 (greedy
construction) -> ~277 after 30 s, zero hard violations. Decoder-GA
built 2026-12-06 and the 10-seed experiments run the same day (SA
stays champion, ~4.5% ahead of the GA; full tables in
`output/experiments_summary.md`).
App: `app.py` (Streamlit), v1 built 2026-12-02, v2 same evening —
5 tabs: Run & view; Edit timetable (move/swap sessions with score
preview + undo, plus a rule-based chat assistant: "move 12 to Tue
9:30", "swap 12 and 30", "score", "undo"); Data entry & preferences
(add course/teacher/room/section forms, teacher preferences —
no-early-morning, days off, notes — plus full table editors, saved to
a workbook copy, never the original); Re-schedule repair (substitute
teacher / closed room); Constraint breakdown. Exports: solution CSV +
official-format .xlsx. AppTest-verified (Streamlit 1.68): loads clean,
SA run hard 0, manual move + undo round-trip exact, add-course form
appends correctly. Run with `python -m streamlit run app.py`
(needs `pip install streamlit pandas openpyxl`).
Update 2026-12-08: the GA is wired into the app (sidebar algorithm
selector — a GA solution drives the same KPIs, grid, editing and
repair as an SA one), and the UI was reskinned to a dark
dashboard theme (near-black navy, violet/cyan accents, Poppins).
Guard added 2026-12-02 evening: uploading a workbook whose Courses
sheet is empty (or laid out differently) warns at upload, and Run SA
on a 0-session dataset shows a plain-language error instead of the
`randrange()` crash — after Rayan hit exactly that with his own
workbook copy on his PC.
