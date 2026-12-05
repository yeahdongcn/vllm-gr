# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Canonical constraint backends used by persistent Beam execution."""

from vllm_gr.constraints.backend import (
    INVALID_LOGIT,
    BackendState,
    Capabilities,
    ConstraintBackend,
    ConstraintBackendInfo,
    ConstraintMetadata,
    ConstraintOutput,
    DeviceRoots,
    HostRoots,
    Routing,
    SelectionRequest,
    SelectionResult,
    SingleRoot,
    metadata_from_request,
    request_from_metadata,
    result_from_output,
)
from vllm_gr.constraints.loader import load_constraint_backend
from vllm_gr.constraints.versioned_table import VersionedConstraintTable

__all__ = [
    "VersionedConstraintTable",
    "BackendState",
    "Capabilities",
    "ConstraintBackend",
    "ConstraintBackendInfo",
    "ConstraintMetadata",
    "ConstraintOutput",
    "DeviceRoots",
    "HostRoots",
    "INVALID_LOGIT",
    "Routing",
    "SelectionRequest",
    "SelectionResult",
    "SingleRoot",
    "load_constraint_backend",
    "metadata_from_request",
    "request_from_metadata",
    "result_from_output",
]
