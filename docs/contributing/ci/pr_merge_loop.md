# Pull request checks

Use this guide to prepare a pull request and read its checks in GitHub.

## Pull request CI

Run the relevant [local tests](local_runner.md) or
[documentation checks](../pre_commit_setup.md#documentation-checks) before
marking the PR ready for review. Include the commands, outcomes and any
checks you could not run in the PR description.

GitHub shows the checks that apply to the target branch and changed files.
The [pre-commit workflow](../../../.github/workflows/pre-commit.yaml)
runs static checks on non-draft PRs without requiring a `ready` label.
It also checks documentation: Markdown, YAML, spelling, allowed characters,
filenames, line endings and whitespace. It checks all tracked files, including
documentation in mixed code changes. These checks do not require an accelerator. The
[wheel contents](../../../.github/workflows/wheel-contents.yml) and
[wheel build](../../../.github/workflows/build_wheel.yml) workflows have
their own triggers. Maintainers apply any required labels and arrange
hardware runs that need shared infrastructure.

[Buildkite](../../../.buildkite/pipeline.yml) checks the diff for PRs targeting
`main` before building CUDA or NPU CI images or uploading the `ready`,
`merge-test`, and `nightly-test` pipelines. A PR skips those steps if every
changed path is under `docs/`, ends in `.md`, or is the root `mkdocs.yml`.
Changes to `docs/design/runtime_patch_inventory.md` or
`docs/design/patch_inventory.yaml` use the usual Buildkite flow because the
CUDA `ready` pipeline checks both files for consistency.
Both paths of a rename must qualify. GitHub still runs the applicable
documentation and static checks. Buildkite runs its usual steps for mixed
changes, an unresolved diff, and pushes to `main`.

### Buildkite nightly tests

The [CUDA nightly](../../../.buildkite/test-cuda-nightly.yml) and
[NPU nightly](../../../.buildkite/test-npu-nightly.yml) pipelines run L4
device tests by directory, with separate jobs for full-model E2E tests.
CUDA tests that inspect the in-process engine run in a separate kernel job.
The E2E jobs upload JSON results from their pytest temporary directories.

Both pipelines run on `main` builds with `NIGHTLY=1`, or non-draft PRs
targeting `main` with the `nightly-test` label. Nightly uploads depend on
their corresponding CUDA or NPU CI image build. A Buildkite schedule must
set `NIGHTLY=1` to select these pipelines.

### CUDA L4 job credentials

The CUDA L4 preset keeps the `l4-k8s` agent queue and schedules pods onto
`vllm.ai/ci-pool: l4-isolated` with service account `l4-job`, no Kubernetes
API token, and restricted container privileges. The command container receives
`hf-readonly-token/token` as `VLLM_CI_HF_TOKEN`. The uploader exports that
value as `HF_TOKEN` when the job starts, after Buildkite merges build-level
environment variables, so a stale scheduled token cannot replace the secret.
Cluster admission must permit this alias before those jobs can start. The
token only authorizes repositories granted to that account. It does not
automatically unlock gated models. vLLM-GR has no H100 preset and its L4 jobs
do not mount a shared host Hugging Face cache. NPU presets are unchanged.

### Rerun validation

After pushing a fix, check the results for the new head commit. A rerun
tests the original run's commit. If a check needs a retry and GitHub does
not give you that option, ask a maintainer in the PR.

## Before merging

1. Review the latest diff and resolve outstanding review comments. If the PR
   head has moved since review, check the new changes.
2. Open the checks for the latest PR revision. For changes to OneRec
   thresholds, review the
   [baseline and measurements](benchmark_acceptance.md).
3. Verify that the PR meets the target branch's required checks and review requirements.

After merge, [Buildkite Merge](../../../.buildkite/ci-steps.yml) covers L3
on pushes to `main`. The CUDA and NPU nightly pipelines cover L4 using
the triggers described above. Use those runs to follow up on regressions.
See [test levels](test_levels.md#running-by-level) for device coverage and
how to reproduce a run.
