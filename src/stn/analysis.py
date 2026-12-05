"""Per-person comparison of measures, in both directions (half 1 -> 2, half 2 -> 1).

- agreement: Kendall tau (EI vs AC, EI vs CIR) within each half, top-item match vs 1/n
- reliability: Kendall tau of each measure between halves
- cross-validation: rank under AC in the other half of the item picked by EI, and vice versa
"""
