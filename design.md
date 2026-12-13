# design: where does the int8 expert kernel spend its time?

## Stated problem
The IU8 WMMA path (STRATA_IU8_EXPERT=1) is 7.0 percent faster than the dot4 path in
build/q4_lite/native_i8_parity (3087.6 ms -> 2872.0 ms). Replacing the entire inner loop of a GEMM
bought only 7 percent, so the inner loop cannot be the dominant cost. The obvious candidate is the
staging half of the kernel: load_w / store_w / load_a / store_a decode the packed K-quant blob into
int8 codes plus scale records in shared memory, and that work is identical in both paths.

## Step 1 - attribute before optimising
Measure, do not assume. Two timing-only variants behind one env variable, each disabling one half:

  STRATA_I8_PROBE=1  skip the MMA/dot compute (keep all staging + barriers)  -> time of staging
  STRATA_I8_PROBE=2  skip the staging (compute over stale panels)            -> time of compute

Both produce wrong results on purpose; they exist to split the 2872 ms, and they must not be left in
the tree. Run all three configurations (probe 0/1/2) in the same session, same binary, so the numbers
are comparable.

Expected shapes and what each would mean:
  staging >> compute  -> the decode path is the target: fewer instructions per value, vectorise,
                         decode each weight row once, merge barriers.
  compute >> staging  -> the MMA loop is still the target: more tiles per warp, deeper unrolling.
  both similar        -> tile too small to amortise; then a two-level scheme is the only real fix.

## Step 2 - one targeted change, measured
Pick from the Step 1 verdict. Candidate first moves, in cost order:
  a) Q6_K: fold the -32 centring into one correction per half-block instead of per value
     (sum(A*(q-32)) = sum(A*q) - 32*sum(A)); the activation sums already exist for the min formats.
  b) Q5_K: the 5th-bit assembly is a shift of 8 lanes that only depends on ib - hoist it out of the
     per-value loop the way the scale words already are.
  c) decode each weight row once per launch rather than once per stage, if the profile shows the
     weight side dominates the entry side (weights are 64 rows, entries are BM).
  Every change must keep native_i8_parity green in both flag states.

## Verification
  - native_i8_parity all ok with STRATA_IU8_EXPERT=0 and =1 after every change.
  - speed claims only from a single harness run comparing two binaries or two env settings in the
    same session; anything within 1 percent is called neutral.
  - KERNEL-PLAN.md gets the numbers and the falsified hypotheses.
