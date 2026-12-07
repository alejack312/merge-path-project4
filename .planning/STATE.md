---
gsd_state_version: 1.0
milestone: v1.0
milestone_name: milestone
status: executing
stopped_at: Phase 5 mostly done (L4 run in); Phase 6 deck built with L4 numbers; rehearsal and submission next
last_updated: "2026-12-08T00:00:00.000Z"
last_activity: 2026-12-08 - L4 results recorded, deck updated to L4 numbers and figures
progress:
  total_phases: 6
  completed_phases: 4
  total_plans: 9
  completed_plans: 1
  percent: 85
---

# Project State

## Project Reference

See: .planning/PROJECT.md (updated 2026-11-28)

**Core value:** Every kernel produces output identical to a CPU reference merge/sort, and its execution time vs d is measured and explained in the slides.
**Current focus:** Phase 6 - rehearsal and submission (email by 9 Dec, talk 10 Dec)

## Current Position

Phase: 6 of 6 (Slides, Rehearsal & Submission)
Status: Phases 1-4 complete. Phase 5 mostly done: Koshik ran scripts/run_l4.sh on an NVIDIA L4 at commit 9604073 (verify 1013/1013, sanitizers clean, Q1/Q2a/Q2b/Q3 sweeps with Thrust, Part 3 tuning, scaling and memory placement). Results are in results/l4/, figures in results/figures/l4/, summary in results/RESULTS_L4.md. The deck (scripts/build_deck.py, slides/merge_path_deck.pptx and the Google Slides copy) uses the L4 numbers, and fig4-fig6 are redrawn from the L4 log by scripts/plot_part3_l4.py. main and unified-koshik are in sync.
Last activity: 2026-12-08 - L4 results recorded and deck updated

Progress: [████████▌░] 85%

## Performance Metrics

**Velocity:**

- Total plans completed: 0
- Average duration: -
- Total execution time: 0 hours

**By Phase:**

| Phase | Plans | Total | Avg/Plan |
|-------|-------|-------|----------|
| - | - | - | - |

## Accumulated Context

### Decisions

- Tie rule: A wins equal keys everywhere; std::merge is the oracle
- tpb = (1024/d)*d, so 1024 when d = 1024
- Phases 3 (Q2a->Q2b) and 4 (Q3) depend only on Phase 2 and run in parallel (P1 Koshik, P2 Alejandro). Agree on the aSplit[] interface early
- Code freeze about 6 Dec; submission 9 Dec; talk 10 Dec
- Deck follows the course rule: title plus 6 result slides, code walkthrough live in the editor with no slide
- L4 is the reference GPU for all final numbers

### Pending Todos

- Assign Partner A and Partner B labels in the deck to people
- Two timed rehearsals (9:00 talk plan from docs/Everything to Know.pdf)
- Email slides PDF and source archive to L. Abbas Turki by 9 Dec
- Optional: CUB segmented-sort baseline for Q2b; memcpy reference bandwidth

### Blockers/Concerns

- Thrust at 2M-5M: part3 shows Thrust faster (L2-resident regime), the Q3 sweep in check_and_time does not. Cause not yet isolated; the deck names the harness
- Slides 2-4 figures (fig1-fig3) still come from the guide's runs, not the L4 run (Part 2 was not rerun through part2 on the L4)

## Session Continuity

Last session: 2026-12-08
Stopped at: Deck updated to L4; next is rehearsal and submission
Resume file: None
