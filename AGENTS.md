# QTI_ML Local Agent Instructions

## Project Context
- This is an old, hand-written codebase for a simple multilayer perceptron.
- The network predicts QTI scalar invariants directly from sequences of QTI dMRI signal measurements.
- The prediction target is voxel-wise and one-dimensional.
- The code is clumsy by modern standards, with hard-coded paths, hard-coded options, and interfaces that are not especially convenient.
- The code is part of a publication, so reproducibility and fidelity to the original implementation matter more than cleanup.

## Core Rule
- Do not change the model core or original computational behavior unless the user explicitly approves it.
- Stay as close to the original code as possible.
- Treat the original network logic, tensor/math operations, loss behavior, and publication-relevant assumptions as protected.
- Prefer small wrapper functions, adapters, argument parsing, path handling, and documentation over modifying core implementation.

## Expected Work
- Most changes should happen in upper-layer scripts such as training, prediction, evaluation, and interface code.
- It is acceptable to add small helper functions that make newly acquired data usable with the existing network.
- Any new helper should be minimal, readable, and clearly separated from the original core logic.
- Avoid broad refactors, dependency churn, formatting-only rewrites, or style cleanups unless they are necessary for the requested task.

## Change Logging
- Every code or documentation change must be recorded in `project_log.md`.
- Each log entry must include:
  - Date and time.
  - Goal of the change.
  - Files changed.
  - Line numbers or line ranges changed.
  - What was checked.
  - Remaining risks or next steps.
- Keep the log local, concise, and append-only.
- If a change affects reproducibility, include the relevant command, config, seed, path convention, or environment detail.

## Data Safety
- Keep raw MRI or dMRI data immutable.
- Prefer derived outputs in expected output folders rather than changing source inputs.
- Do not delete, move, rename, overwrite, or mass-copy important data without explicit confirmation.
- Avoid exposing patient identifiers or private paths in logs, examples, commits, or chat output.

## Working Style
- Before non-trivial edits, inspect the existing script and make a short plan.
- Define what "done" means before changing behavior.
- Verify changes with a small sanity check when possible.
- If a requested interface change would require touching protected model-core behavior, stop and explain the tradeoff first.

## Recommendations for future work
- If you were to redesign and refactor the code base, you may make suggestions that we implement in a seperate new repo
- make these suggestions very briefly without the intent of implementation, only after explicit instruction
