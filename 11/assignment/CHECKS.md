# Bookmobile review checks

Run `python3 check_assignment.py` after saving the three output files. The checker reads the original course release to reproduce the expected values.

| Check | What to inspect |
| --- | --- |
| Weekly audit counts | Keep one row per roster route and week. Check eligible, observed, uncollected, and missing counts. |
| Weekly audit rates | Divide uncollected by observed before scaling to 100. Keep the rate empty when nothing was observed. |
| Workload leader | Compare pooled counts of uncollected holds. |
| Frequency leader | Compare pooled uncollected totals divided by pooled observed totals. Break exact ties alphabetically. |
| Weekly chart | The saved visualization renders offline. Compare panel scales, point positions, the missing week, and tooltip denominators. |
