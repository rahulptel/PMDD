# Instance reading and DD compilation (JSON schema 2)

All PMDD problem types record the same three timing stages in
`timing.cpu` and `timing.wall`, in seconds:

- `cpu_read_s` / `wall_read_s`: instance construction, file reading and parsing.
  Set packing uses its file-reading constructor for this stage.
- `cpu_compile_s` / `wall_compile_s`: DD construction and preparation, excluding
  reading. This includes set-packing conversion to independent set, knapsack
  reductions and weight updates, and DD structure-statistic collection.
- `cpu_enumeration_s` / `wall_enumeration_s`: frontier enumeration as before.

`cpu_total_s` and `wall_total_s` are the sums of these three stages. Final
lexicographic sorting and output remain excluded. This convention applies
to both BDD and MDD, on either backend. Enumeration helpers reset their
metrics, so main assigns read/compilation/total measurements after enumeration.

The JSON `schema_version` is now 2 because compilation has changed meaning:
schema 1 BDD compilation included reading, whereas MDD compilation excluded it.
Historical MDD read time cannot be recovered from those records. The summarizer
adds `wall_read_s` when present and falls back to the previous total for older
records; comparisons mixing historical and new MDD totals need this qualification.

Stdout retains three lines and the same tab-separated column positions.
Line 2 includes reading in CPU total time. Compilation columns on line 3 now
exclude reading for every problem type. Read time and the explicit wall total
are available in JSONL via `--save-stats` / `--stats-out`.
