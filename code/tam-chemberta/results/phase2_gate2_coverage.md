# Phase 2, Gate 2: does TAM-family expansion extend the domain?

AXL master 3320 structures, plus 2081 genuinely new MERTK/TYRO3 structures, union 5401.

## Control

| quantity | recorded | computed | verdict |
|---|---|---|---|
| f-series maxT vs AXL, min / median / max | 0.2619 / 0.2986 / 0.3818 | 0.2619 / 0.2986 / 0.3818 | PASS |

## Result

| series | n | maxT vs AXL | maxT vs TAM-new | maxT vs union | shift | above 0.40 |
|---|---|---|---|---|---|---|
| f | 22 | 0.2986 | 0.3312 | 0.3312 | +0.0313 | 0/22 |
| B | 8 | 0.2549 | 0.2415 | 0.2573 | +0.0000 | 0/8 |

## Gate 2: FAIL

B-series median max Tanimoto **0.2549 -> 0.2573**, a shift of **+0.0024**. The threshold for PASS is reaching 0.40, the boundary at which the project notes records the model becoming calibrated (R2 +0.420 above it, -0.001 below).

TAM chemistry contains nothing closer to this series than the AXL master already did. Adding MERTK and TYRO3 data cannot make these compounds predictable. Phase 3 arm C should be reconsidered, and the effort redirected to phase 4, honest interval reporting.

## Per-compound

| compound | series | maxT AXL | maxT union | shift | nearest is TAM |
|---|---|---|---|---|---|
| 13f | f | 0.2647 | 0.3636 | +0.0989 | yes |
| 14f | f | 0.2921 | 0.3699 | +0.0777 | yes |
| 15f | f | 0.3134 | 0.3871 | +0.0737 | yes |
| 20f | f | 0.2796 | 0.3438 | +0.0642 | yes |
| 3f | f | 0.2833 | 0.3333 | +0.0500 | yes |
| 9f | f | 0.2740 | 0.3210 | +0.0470 | yes |
| 5f | f | 0.3333 | 0.3784 | +0.0450 | yes |
| 8f | f | 0.3014 | 0.3382 | +0.0369 | yes |
| 17f | f | 0.3067 | 0.3421 | +0.0354 | yes |
| 16f | f | 0.2619 | 0.2955 | +0.0335 | yes |
| 7f | f | 0.2973 | 0.3291 | +0.0318 | yes |
| 12f | f | 0.2927 | 0.3235 | +0.0308 | yes |
| 6f | f | 0.3088 | 0.3387 | +0.0299 | yes |
| 22f | f | 0.3014 | 0.3289 | +0.0276 | yes |
| 21f | f | 0.2754 | 0.2973 | +0.0219 | yes |
| 18f | f | 0.2680 | 0.2857 | +0.0177 | yes |
| B8 | B | 0.2500 | 0.2632 | +0.0132 | yes |
| 11f | f | 0.3485 | 0.3594 | +0.0109 | yes |
| B3 | B | 0.2553 | 0.2647 | +0.0094 | yes |
| 19f | f | 0.2903 | 0.2985 | +0.0082 | yes |
| 1f | f | 0.3103 | 0.3103 | +0.0000 | no |
| 2f | f | 0.3818 | 0.3818 | +0.0000 | no |
| 10f | f | 0.3099 | 0.3099 | +0.0000 | no |
| 4f | f | 0.3000 | 0.3000 | +0.0000 | no |
| B2 | B | 0.2396 | 0.2396 | +0.0000 | no |
| B1 | B | 0.2596 | 0.2596 | +0.0000 | no |
| B4 | B | 0.2970 | 0.2970 | +0.0000 | no |
| B5 | B | 0.2381 | 0.2381 | +0.0000 | no |
| B6 | B | 0.2549 | 0.2549 | +0.0000 | no |
| B7 | B | 0.2549 | 0.2549 | +0.0000 | no |

