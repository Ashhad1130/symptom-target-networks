"""Load and prepare openESM datasets.

Planned steps:
- download datasets with `openesm` into data/
- select 5-6 symptom items, reverse-code positive items
- standardize within person
- build lag-1 pairs only within the same day
- exclude persons with too few consecutive pairs
- split each person's series in time into a first and second half
"""
