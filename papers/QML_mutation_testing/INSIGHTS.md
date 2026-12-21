# INSIGHTS.md — Efficient Mutation Testing of QML Models (photonic adaptation)

Durable observations that outlive this paper. Each is backed by an artifact in
this directory (run `outdir/run_20261207-151647/`, curated in `results/`);
none is speculation.

## 1. Recover a paper's counting unit from its tables before comparing numbers

The paper's Eq. (1) defines the mutation score per mutant, but in every row of
its Tables I and II the operator totals share one common factor, and dividing
it out of the Iris rows leaves exactly the 132 mutants its text quotes. The
tables therefore count (mutant, suite sample) pairs. Scored per mutant, this
reproduction's two operator families are indistinguishable (0.912 vs 0.934
killed); scored per pair, as the paper's tables are, the directed family leads
in every seed (+0.130). `utils/check_paper_tables.py` and
`lib/paper_reference.py` derive this from the transcribed tables.

Transferable rule: when a paper's printed totals are much larger than its
stated object count, look for a common factor across the row. It often
reveals the real counting unit, and comparing against the wrong unit can
flip a verdict.

## 2. A stochastic kill criterion needs a null control

The paper's kill rule is "the mutant changed at least one suite prediction",
evaluated from a 1,000-shot majority vote. Sampling noise alone satisfies that
rule whenever a suite prediction is low-margin. Twelve identity mutants per
seed, evaluated through the identical path, are killed at 0.056 +/- 0.048 (one
of twelve in two seeds). In an earlier, weaker model the rate reached 0.75 for
one seed, so the noise floor is set by the quality of the model under test, not
by the operators.

Transferable rule: for any shot-based threshold metric (mutation score, attack
success, agreement rate), evaluate a no-op control through the same path and
report its rate next to the metric.

## 3. Never mix two evaluation protocols in one verdict

The first implementation selected the test suite analytically and judged
mutants from sampled predictions, which produced an *analytic* false-kill rate
of 0.333 on identity mutants: impossible, and the signal that exposed the
defect. Each protocol (shot-based, analytic) must own its suite and its verdict
end to end; then the analytic false-kill rate is exactly zero and serves as a
free correctness check on the harness.

## 4. Global phases make "mutate a whole layer" generate equivalent mutants in linear optics

At layer granularity the same 12 of 30 APC mutants survive in every seed: the
additive shifts (`+pi/2`, `+pi`) of a whole phase column. A uniform phase
across all modes is unobservable in photon counting, so these are equivalent
mutants. Excluding them, APC's per-pair score is 0.584 against the paper's
0.579; including them, 0.351.

Transferable rule: when porting a gate-model perturbation scheme to photonics,
enumerate the readout's symmetries (global phase, mode permutations, trailing
phase columns) before generating perturbations, and exclude or flag the
equivalent ones.

## 5. Check that replicates are independent, not just differently labelled

The submitted runner passed each seed's trained model into the next seed, so
three "seeds" were one model trained three times as long. The symptom was
identical final losses and accuracies across seeds. A cheap guard is a test
that one seed gives the same result alone and inside a multi-seed run
(`tests/test_smoke.py`).

## 6. Mutation-score comparisons are inventory-dependent and travel badly across modalities

The absolute values of Table I are a property of the gate set crossed with the
circuit structure. Linear optics has one natural one-mode parameterised element
against the gate model's three rotations, which changes every per-operator
count. Here the reduction is 3.3x against the paper's 9.1x for that reason. A
cross-modality reproduction of such a paper can only test the comparative and
structural content of the claim.

## 7. Behavioural redundancy is a useful efficiency metric next to mutant count

Within each operator, 58.3% +/- 0.4 of prior-operator mutants reproduce
another mutant's predictions on the suite, against 13.3% +/- 2.4 of directed
mutants. Counting mutants measures the generator; counting distinct behaviours
measures what the tester gains.
