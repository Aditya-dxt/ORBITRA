# ORBITRA ARES Results & Demonstration Guide

**Status:** Software research prototype · Interface: `v1.0.0`  
**Benchmark rerun:** 2026-11-23 on `main` at `69e3115` · **Benchmark provenance:** `SIMULATED` · **Model/energy assumptions:** `ASSUMED`

## What ORBITRA Demonstrates

SatQuery identifies candidate changes in paired satellite images. ARES receives those candidates, assigns mission importance separately from detector confidence, chooses whether to accept, compute more, request review, or simulate a drone recapture, and checks the energy needed to preserve a return reserve. The shared `v1.0.0` record contract is verified between the modules.

The current prototype demonstrates this software workflow. Its energy costs, action outcomes, and flight behavior are models; a successful simulation is not evidence of a real drone flight.

## Matched-Budget Policy Experiment

The default ARES benchmark was rerun from the repository root with:

```powershell
python ARES/run_policy_benchmark.py
```

It completed **600 matched simulations**: 20 deterministic synthetic scenarios, 8 candidates per scenario, 5 initial battery budgets, and 6 policy variants (B0–B4 plus B3 without human review). Each policy saw the same candidate scenario at a given budget. The table reports mean weighted uncertainty reduction ± population standard deviation over the 20 scenarios. Higher reduction is the metric’s numerical direction, but the values are not calibrated physical units or real-world performance scores.

| Policy | 8 Wh | 12 Wh | 20 Wh | 30 Wh | 50 Wh |
| --- | ---: | ---: | ---: | ---: | ---: |
| B0 · Fixed Pass | 0.000 ± 0.000 | 0.090 ± 0.394 | 0.447 ± 0.999 | 1.001 ± 1.285 | 4.063 ± 2.006 |
| B1 · Uncertainty First | 0.000 ± 0.000 | 0.203 ± 0.606 | 0.375 ± 0.817 | 0.949 ± 1.500 | 5.080 ± 1.579 |
| B2 · Adaptive Computation | 6.007 ± 1.458 | 6.262 ± 1.793 | 6.582 ± 2.104 | 6.861 ± 1.745 | 8.434 ± 2.626 |
| B3 · Joint Policy | 14.701 ± 3.419 | 14.701 ± 3.419 | 14.701 ± 3.419 | 14.701 ± 3.419 | 14.701 ± 3.419 |
| B3 · No Human Review | 6.038 ± 1.396 | 6.038 ± 1.396 | 6.038 ± 1.396 | 6.038 ± 1.396 | 6.038 ± 1.396 |
| B4 · Benefit per Energy | 0.234 ± 0.703 | 0.577 ± 1.202 | 1.684 ± 1.805 | 2.919 ± 1.840 | 6.435 ± 2.424 |

All 600 simulated runs reported a **100% modeled safe-return rate**. This means the reserve guardrail and modeled return calculation did not produce an unsafe return in these scenarios. It does not certify flight safety.

### How to interpret the comparison

- B3’s high, budget-insensitive score comes from an assumed **50 J human-review communication cost** and **95% simulated uncertainty reduction**. The benchmark does not model review labor, queue capacity, or delay. Its score therefore exposes a sensitivity in the assumptions; it does not show that human review is nearly free or that B3 is the best operational policy.
- B3 without human review scores much lower under the same budgets, illustrating how strongly the result depends on that action assumption.
- B0, B1, and B4 require simulated flight recapture for their verification action, so reserve and distance can leave candidates deferred at tighter budgets. B2 can use modeled computation as an alternative.
- Inputs are generated synthetic candidates; action outcomes and energy parameters are deterministic assumptions. The metric is the sum of `importance_weight × (prior_uncertainty − simulated_post_action_uncertainty)` for acted candidates. The benchmark does not assess whether a change classification is correct.
- The generated per-run file is `ARES/outputs/policy_comparison.json` and is ignored by Git. Rerun the command to regenerate it.

## Short End-to-End Demo

Run these commands from the repository root in PowerShell. UTF-8 output keeps the console symbols readable on Windows.

```powershell
$env:PYTHONIOENCODING = "utf-8"

# 1. Run the matched-budget ARES experiment.
python ARES/run_policy_benchmark.py

# 2. Show sample SatQuery records entering ARES and receiving B2 decisions.
python SatQuery/examples/end_to_end_integration.py --policy B2

# 3. Run the cached Kanpur Sentinel-2 corridor through SatQuery and ARES.
python SatQuery/examples/run_india_pipeline.py --zone kanpur_bhauti --policy B2 --model deep_siamese
```

### Presenter narration

1. **Start with the benchmark:** “We compare five ARES policies and a B3 ablation on identical synthetic scenarios at five battery budgets. Every modeled run respected the simulated return reserve. The numbers are an experiment on stated assumptions, not flight data.”
2. **Show the sample integration:** Point out the shared `v1.0.0` schema validation, candidate importance and uncertainty, the selected action, its energy charge, and the return-reserve status.
3. **Show Kanpur:** The runner uses cached paired Sentinel-2 corridor imagery to produce candidate records, then passes them to ARES. In the verified run, 5 candidates were produced; B2 selected 2 simulated recaptures and 3 stronger-model actions, and reported a safe modeled return using 9.432 Wh of return energy.
4. **Explain the model mode:** If the local `.pth` checkpoint is absent, the console reports `calibrated_feature_attention`. This run performs fallback image processing and crop re-inference; it does not load the trained PyTorch checkpoint.
5. **Close with the boundary:** “The interface, candidate exchange, policy logic, and software reserve checks are verified. Flight energy, action outcomes, and drone behavior remain simulated; the trained checkpoint is not included in the clean checkout.”

## Verification Snapshot

At schema-promotion commit `6fffd26`, SatQuery’s suite ran **29 tests (28 passed, 1 skipped)** because the trained checkpoint is absent; ARES passed **74/74 tests**. The benchmark integration and Kanpur candidate generation plus integration completed successfully using schema `v1.0.0`. The ARES README contains the detailed verification log.

### Newer shared-main smoke check — `f206f9d`

SatQuery added dashboard/gallery and higher-resolution imagery features after the promotion verification above. I checked the newer commit as part of preparing this demo:

- `python SatQuery/examples/run_india_pipeline.py --zone kanpur_bhauti --policy B2 --model deep_siamese`: **exit 0**. It generated 5 candidates from cached Kanpur imagery and completed the ARES run with 2 simulated recaptures, 3 stronger-model decisions, and a safe modeled return. The detector was in `calibrated_feature_attention` fallback mode; no trained checkpoint was present.
- `python -m unittest discover -s ARES/tests -t ARES -v`: **74/74 passed**.
- `python -m unittest discover -s SatQuery/tests -v`: **not clean in this checkout** (44 tests run, 1 failure, 3 errors, 1 skip). Two dashboard tests found no bundled corridor candidate data; dashboard HTML generation failed because its visualization output directory was absent; mission-gallery setup could not reach the STAC service because network resolution was unavailable. This is the observed checkout/environment result and should be rerun after Aditya confirms the expected clean-checkout data and offline behavior for those new tests.

The B2 sample integration itself ran as part of SatQuery’s test suite; the direct Kanpur command above provides the stronger current-main demo. Do not report the latest SatQuery test suite as passing until the new failures are resolved or their environment requirements are documented and the tests pass in the intended setup.

## Suggested Final Project Artifacts

- Use the policy table and interpretation above in the written report or presentation.
- Include a short terminal recording or screenshots of the B2 sample and Kanpur runs, with the fallback model mode visible.
- Keep the source commit hash and the distinction between measured image-processing outputs and simulated ARES outcomes with any reported results.
- Do not present the benchmark as evidence of real-world policy superiority or the simulated reserve check as a safety certification.
