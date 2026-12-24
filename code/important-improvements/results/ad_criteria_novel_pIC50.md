# Applicability domain under two published criteria

Primary: Tanimoto >= 0.5, the criterion published by `Haque2026ALK`. Secondary: leverage against h* = 3p/n over the six RDKit descriptors, the Williams-plot rule used by `Ahmadi2019AXLQSAR`. Both are applied as published; neither was tuned here.

**0 of 44 novel compounds are inside the Tanimoto domain. 6 of 44 exceed h* in all 6 regime-seed pools.**

Max Tanimoto is against the whole 3,320-compound master. Leverage is against each regime-seed train+val pool, standardized on that pool; the columns are the mean and population std over the six pools.

| compound | series | maxT vs master | in domain (T) | leverage mean | h pools above h* | in domain (both) |
|---|---|---|---|---|---|---|
| 2f | f | 0.382 | no | 0.0058 | 0/6 | no |
| 11f | f | 0.348 | no | 0.0073 | 6/6 | no |
| 5f | f | 0.333 | no | 0.0049 | 0/6 | no |
| 15f | f | 0.313 | no | 0.0082 | 6/6 | no |
| 1f | f | 0.310 | no | 0.0057 | 0/6 | no |
| 10f | f | 0.310 | no | 0.0046 | 0/6 | no |
| 6f | f | 0.309 | no | 0.0062 | 0/6 | no |
| 17f | f | 0.307 | no | 0.0062 | 0/6 | no |
| 14f | f | 0.303 | no | 0.0060 | 0/6 | no |
| 22f | f | 0.301 | no | 0.0064 | 0/6 | no |
| 8f | f | 0.301 | no | 0.0045 | 0/6 | no |
| 4f | f | 0.300 | no | 0.0056 | 0/6 | no |
| 7f | f | 0.297 | no | 0.0050 | 0/6 | no |
| B4 | B | 0.297 | no | 0.0040 | 0/6 | no |
| 12f | f | 0.293 | no | 0.0055 | 0/6 | no |
| 19f | f | 0.290 | no | 0.0061 | 0/6 | no |
| 3f | f | 0.283 | no | 0.0043 | 0/6 | no |
| 20f | f | 0.280 | no | 0.0074 | 6/6 | no |
| 21f | f | 0.275 | no | 0.0044 | 0/6 | no |
| 16f | f | 0.275 | no | 0.0058 | 0/6 | no |
| 9f | f | 0.274 | no | 0.0064 | 0/6 | no |
| 18f | f | 0.268 | no | 0.0077 | 6/6 | no |
| 13f | f | 0.265 | no | 0.0044 | 0/6 | no |
| B1 | B | 0.260 | no | 0.0047 | 0/6 | no |
| Br-7 | R | 0.260 | no | 0.0024 | 0/6 | no |
| B3 | B | 0.255 | no | 0.0054 | 0/6 | no |
| B6 | B | 0.255 | no | 0.0055 | 0/6 | no |
| B7 | B | 0.255 | no | 0.0059 | 0/6 | no |
| Start 0 (B-series) | S | 0.253 | no | 0.0025 | 0/6 | no |
| B8 | B | 0.250 | no | 0.0065 | 0/6 | no |
| Br-9 | R | 0.245 | no | 0.0028 | 0/6 | no |
| B2 | B | 0.240 | no | 0.0051 | 0/6 | no |
| B5 | B | 0.238 | no | 0.0066 | 0/6 | no |
| Br-8 | R | 0.238 | no | 0.0025 | 0/6 | no |
| Br-6 | R | 0.235 | no | 0.0025 | 0/6 | no |
| Br-12 | R | 0.222 | no | 0.0021 | 0/6 | no |
| Br-3 | R | 0.220 | no | 0.0023 | 0/6 | no |
| Br-10 | R | 0.219 | no | 0.0076 | 6/6 | no |
| Br-5 | R | 0.216 | no | 0.0022 | 0/6 | no |
| Br-11 | R | 0.214 | no | 0.0026 | 0/6 | no |
| Start 1 (B-series) | S | 0.213 | no | 0.0060 | 0/6 | no |
| Br-4 | R | 0.206 | no | 0.0036 | 0/6 | no |
| Br-2 | R | 0.204 | no | 0.0047 | 0/6 | no |
| Br-1 | R | 0.175 | no | 0.0077 | 6/6 | no |

## Reference: the models' own test splits

An in-distribution comparison, so the numbers above are read against something. A held-out test compound is a compound the model was not trained on but which comes from the same chemistry.

| regime | seed | h* | test % above h* | test % below T=0.5 | test median maxT |
|---|---|---|---|---|---|
| random | 42 | 0.00703 | 0.6 | 1.8 | 0.858 |
| random | 79 | 0.00703 | 1.8 | 2.4 | 0.840 |
| random | 137 | 0.00703 | 0.3 | 0.6 | 0.848 |
| scaffold | 42 | 0.00703 | 1.8 | 1.5 | 0.752 |
| scaffold | 79 | 0.00703 | 0.9 | 1.8 | 0.792 |
| scaffold | 137 | 0.00703 | 1.8 | 3.3 | 0.783 |
