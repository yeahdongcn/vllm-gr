# vllm check-env

`vllm check-env --gr` runs the selected GR platform's environment check and
reports the runtime versions and platform. The built-in Ascend integration also
checks the vendor runtime packages.

## Usage

```bash
vllm check-env --gr          # Validate the selected platform
vllm check-env --gr --npu    # Require the Ascend NPU platform
```

## What it checks

The command runs the check supplied by the selected GR platform. `--npu`
additionally requires the native Ascend platform, including when an installed
GR plugin handles it. See
[runtime compatibility](../getting_started/installation.md#runtime-compatibility)
for the supported built-in runtime versions.

The built-in Ascend platform checks `vllm-ascend` and `triton-ascend`. It imports
the active `triton` module
to verify that it exposes `triton._C.libtriton.ascend`. A standard `triton`
wheel can replace the top-level module installed by `triton-ascend`, so the
check probes the module that Python actually loads.

## Output and exit status

On success the command prints a header followed by one line per validated
item. A CUDA report has this shape, where `<installed-version>` is the
resolved vLLM version.

```text
vLLM-GR environment check passed
  vllm: <installed-version>
  platform: cuda
```

A version mismatch or a missing or broken Ascend runtime raises an error with
the found and required versions, and the command exits non-zero. `--npu` on a
host whose native platform is not Ascend fails the platform check.

## Scope

The check covers the runtime pair for the selected platform only. Unselected
vendor runtimes are not validated, and the command does not import the serving
command's optional dependencies, such as the gRPC extra.

For the package contract behind these versions, see
[installation](../getting_started/installation.md) and
[dependency policy](../contributing/dependency_policy.md).
