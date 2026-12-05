# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

import runpy
from typing import Any, cast

import pytest
import yaml

from tests.helpers.paths import REPO_ROOT

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]

L4_IMAGE = (
    "${VLLM_GR_CI_IMAGE_REPOSITORY:-public.ecr.aws/q9t5s3a7/vllm-ci-test-repo}"
    ":vllm-gr-${BUILDKITE_COMMIT?}"
)
SCOPED_HF_SECRET = {
    "name": "VLLM_CI_HF_TOKEN",
    "valueFrom": {"secretKeyRef": {"name": "hf-readonly-token", "key": "token"}},
}


@pytest.fixture(scope="module")  # type: ignore[misc]
def uploader() -> dict[str, Any]:
    script = REPO_ROOT / ".buildkite/common/scripts/upload_pipeline.py"
    return runpy.run_path(str(script))


def _presets(uploader: dict[str, Any]) -> dict[str, Any]:
    path = uploader["HARDWARE_PATH"]
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    presets = loaded["mirror_hardwares"]
    assert isinstance(presets, dict)
    return presets


def _pod(preset: dict[str, Any]) -> dict[str, Any]:
    return cast(dict[str, Any], preset["plugins"][0]["kubernetes"]["podSpec"])


def test_hardware_presets_cover_l4_and_ascend_only(uploader: dict[str, Any]) -> None:
    assert set(_presets(uploader)) == {"l4_1", "a2b3_npu_1"}


def test_l4_preset_uses_isolated_pool_and_scoped_token(uploader: dict[str, Any]) -> None:
    preset = _presets(uploader)["l4_1"]
    pod = _pod(preset)
    container = pod["containers"][0]

    assert preset["agents"] == {"queue": "l4-k8s"}
    assert pod["serviceAccountName"] == "l4-job"
    assert pod["automountServiceAccountToken"] is False
    assert pod["hostNetwork"] is False
    assert pod["securityContext"] == {"seccompProfile": {"type": "RuntimeDefault"}}
    assert pod["nodeSelector"] == {"vllm.ai/ci-pool": "l4-isolated"}
    assert "runtimeClassName" not in pod
    assert "imagePullSecrets" not in pod
    assert container["image"] == L4_IMAGE
    assert container["resources"]["limits"]["nvidia.com/gpu"] == 1
    assert container["resources"]["requests"]["cpu"] == "10"
    assert container["resources"]["requests"]["memory"] == "40Gi"
    assert container["securityContext"]["allowPrivilegeEscalation"] is False
    assert container["securityContext"]["capabilities"]["drop"] == ["ALL"]
    assert container["securityContext"]["capabilities"]["add"] == ["IPC_LOCK", "SYS_RESOURCE"]
    assert all("emptyDir" in volume and "hostPath" not in volume for volume in pod["volumes"])
    assert [volume["name"] for volume in pod["volumes"]] == ["devshm"]
    assert [item for item in container["env"] if "secretKeyRef" in item.get("valueFrom", {})] == [
        SCOPED_HF_SECRET
    ]
    assert all(item.get("name") != "HF_TOKEN" for item in container["env"])
    assert "HF_HOME" not in {item.get("name") for item in container["env"]}


def test_npu_preset_keeps_ascend_queue_without_cuda_isolation(
    uploader: dict[str, Any],
) -> None:
    preset = _presets(uploader)["a2b3_npu_1"]
    pod = _pod(preset)
    rendered = yaml.safe_dump(preset)

    assert preset["agents"] == {"queue": "ascend-a2b3", "resource_class": "npu-1"}
    assert pod["containers"][0]["image"].startswith(
        "${VLLM_GR_CI_IMAGE_REPOSITORY:-public.ecr.aws/q9t5s3a7/vllm-ci-test-repo}:vllm-gr-npu-"
    )
    assert "serviceAccountName" not in pod
    assert "nodeSelector" not in pod
    assert "hf-readonly-token" not in rendered
    assert "hf-token-secret" not in rendered
    assert "VLLM_CI_HF_TOKEN" not in rendered
    assert uploader["_preset_uses_scoped_hf_token"](preset) is False


@pytest.mark.parametrize("field", ["command", "commands"])  # type: ignore[misc]
def test_l4_upload_restores_hf_token_after_buildkite_env_merge(
    uploader: dict[str, Any], field: str
) -> None:
    steps = [
        {
            "group": "CUDA",
            "steps": [
                {
                    "label": "L4",
                    "mirror_hardwares": "l4_1",
                    field: "pytest -sv tests/example",
                    "env": {"PYTHONPATH": "."},
                },
                {
                    "label": "NPU",
                    "mirror_hardwares": "a2b3_npu_1",
                    field: "pytest -sv tests/npu",
                },
            ],
        }
    ]
    uploader["expand_steps"](steps, _presets(uploader))
    expanded = cast(list[dict[str, Any]], steps[0]["steps"])
    l4_step, npu_step = expanded

    assert "mirror_hardwares" not in l4_step
    assert l4_step["env"] == {"PYTHONPATH": "."}
    assert l4_step[field] == f"{uploader['HF_TOKEN_EXPORT']}\npytest -sv tests/example"
    rendered = yaml.safe_dump(l4_step, sort_keys=False)
    assert "$${VLLM_CI_HF_TOKEN:-}" in rendered
    assert "$${VLLM_CI_HF_TOKEN}" in rendered
    assert npu_step[field] == "pytest -sv tests/npu"
    assert uploader["HF_TOKEN_EXPORT"] not in npu_step[field]


def test_unknown_hardware_preset_is_rejected(uploader: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="Unknown mirror_hardwares preset"):
        uploader["expand_steps"]([{"mirror_hardwares": "h100_1"}], _presets(uploader))


def test_checked_in_test_pipelines_expand(uploader: dict[str, Any]) -> None:
    presets = _presets(uploader)
    paths = sorted((REPO_ROOT / ".buildkite").glob("test-*.yml"))
    assert [path.name for path in paths]
    for path in paths:
        pipeline = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert isinstance(pipeline, dict)
        steps = pipeline.get("steps")
        assert isinstance(steps, list)
        uploader["expand_steps"](steps, presets)
