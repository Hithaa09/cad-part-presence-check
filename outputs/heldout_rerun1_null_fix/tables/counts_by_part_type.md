EXPOSED TO HELD-OUT: configuration changed after the first held-out run (now c832cf583dd31ffb); first-run numbers are in outputs/heldout_first_run/

Primary alignment model: translation. Expected labels come from eval/ground_truth.json (evaluation only; R1: the author has seen the edits).

### Counts per path and part type

**held_out - no-reference (M2+M3)** (counts, no percentage)

| part type | parts | correct | false-PRESENT | false-ABSENT | UNCERTAIN | decided | correct/decided | ambiguous (not scored) | NOT VISIBLE |
|---|---|---|---|---|---|---|---|---|---|
| bolts_m10 | 5 | 0 | 0 | 0 | 2 | 0 | 0/0 | 0 | 3 |
| bolts_m8 | 6 | 0 | 0 | 0 | 4 | 0 | 0/0 | 0 | 2 |
| box | 4 | 0 | 0 | 0 | 4 | 0 | 0/0 | 0 | 0 |
| hex nut style 1 gradeab_iso-7_brep_1. | 33 | 7 | 0 | 0 | 14 | 7 | 7/7 | 0 | 12 |
| large_washer | 20 | 9 | 0 | 0 | 5 | 9 | 9/9 | 1 | 5 |
| m10_nuts | 15 | 0 | 0 | 0 | 0 | 0 | 0/0 | 0 | 15 |
| m8_nuts | 18 | 0 | 0 | 0 | 3 | 0 | 0/0 | 0 | 15 |
| nuts_m10 | 5 | 0 | 0 | 0 | 0 | 0 | 0/0 | 0 | 5 |
| nuts_m8 | 6 | 0 | 0 | 0 | 0 | 0 | 0/0 | 0 | 6 |
| side cover | 2 | 0 | 0 | 0 | 1 | 0 | 0/0 | 0 | 1 |
| side_cover | 3 | 0 | 0 | 0 | 0 | 0 | 0/0 | 0 | 3 |
| slanted_plate | 3 | 0 | 0 | 0 | 0 | 0 | 0/0 | 0 | 3 |
| small_washer | 8 | 0 | 0 | 0 | 0 | 0 | 0/0 | 0 | 8 |
| ALL | 128 | 16 | 0 | 0 | 33 | 16 | 16/16 | 1 | 78 |

**held_out - reference (M1+M2+M3)** (counts, no percentage)

| part type | parts | correct | false-PRESENT | false-ABSENT | UNCERTAIN | decided | correct/decided | ambiguous (not scored) | NOT VISIBLE |
|---|---|---|---|---|---|---|---|---|---|
| box | 3 | 0 | 0 | 0 | 3 | 0 | 0/0 | 0 | 0 |
| hex nut style 1 gradeab_iso-7_brep_1. | 21 | 20 | 0 | 0 | 1 | 20 | 20/20 | 0 | 0 |
| large_washer | 15 | 14 | 0 | 0 | 0 | 14 | 14/14 | 1 | 0 |
| m8_nuts | 3 | 3 | 0 | 0 | 0 | 3 | 3/3 | 0 | 0 |
| ALL | 42 | 37 | 0 | 0 | 4 | 37 | 37/37 | 1 | 0 |

**tuning_source - no-reference (M2+M3)** (counts, no percentage)

| part type | parts | correct | false-PRESENT | false-ABSENT | UNCERTAIN | decided | correct/decided | ambiguous (not scored) | NOT VISIBLE |
|---|---|---|---|---|---|---|---|---|---|
| box | 1 | 0 | 0 | 0 | 1 | 0 | 0/0 | 0 | 0 |
| hex nut style 1 gradeab_iso-7_brep_1. | 11 | 2 | 0 | 0 | 5 | 2 | 2/2 | 0 | 4 |
| large_washer | 5 | 2 | 0 | 0 | 3 | 2 | 2/2 | 0 | 0 |
| m10_nuts | 5 | 0 | 0 | 0 | 0 | 0 | 0/0 | 0 | 5 |
| m8_nuts | 6 | 0 | 0 | 0 | 1 | 0 | 0/0 | 0 | 5 |
| side_cover | 1 | 0 | 0 | 0 | 0 | 0 | 0/0 | 0 | 1 |
| slanted_plate | 1 | 0 | 0 | 0 | 0 | 0 | 0/0 | 0 | 1 |
| small_washer | 2 | 0 | 0 | 0 | 0 | 0 | 0/0 | 0 | 2 |
| ALL | 32 | 4 | 0 | 0 | 10 | 4 | 4/4 | 0 | 18 |
