# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Compatibility import for the shared GPU V1 Prefill capture planner."""

from vllm_gr.v1.worker.prefill_capture_plan import plan_prefill_capture

__all__ = ["plan_prefill_capture"]
