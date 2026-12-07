# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Exercise the workflow guards against PR lifecycle events without a runner."""

import copy
import unittest
from types import SimpleNamespace
from typing import Any

import pytest
import regex as re
import yaml

from tests.helpers.paths import REPO_ROOT

ROOT = REPO_ROOT


def namespace(value: Any) -> Any:
    if isinstance(value, dict):
        return SimpleNamespace(**{key: namespace(item) for key, item in value.items()})
    return value


def context(
    action: str = "synchronize",
    *,
    ready: bool = True,
    draft: bool = False,
    label: str = "",
    event: str = "pull_request",
    number: int = 481,
    head_ref: str = "feature",
    head_repo: str = "owner/vllm-gr",
    base_ref: str = "main",
) -> Any:
    return namespace(
        {
            "workflow": "test",
            "repository": "vllm-project/vllm-gr",
            "event_name": event,
            "run_id": 123,
            "ref": "refs/pull/481/merge",
            "ref_name": "481/merge",
            "sha": "merge-sha",
            "event": {
                "action": action,
                "label": {"name": label},
                "pull_request": {
                    "number": number,
                    "draft": draft,
                    "labels": [{"name": "ready"}] if ready else [],
                    "base": {"ref": base_ref, "sha": "base-sha"},
                    "head": {
                        "ref": head_ref,
                        "repo": {"full_name": head_repo},
                    },
                },
            },
        }
    )


def evaluate(
    expression: str,
    github: Any,
    results: dict[str, str] | None = None,
    *,
    cancelled: bool = False,
) -> Any:
    # Evaluate only the small expression subset used by these tracked workflow
    # guards. Keep the expressions in YAML as the source of truth.
    expression = expression.strip().removeprefix("${{").removesuffix("}}").strip()
    expression = expression.replace("github.event.pull_request.labels.*.name", "labels")
    expression = re.sub(r"needs\.([\w-]+)\.result", r"results['\1']", expression)
    expression = expression.replace("&&", " and ").replace("||", " or ")
    expression = re.sub(r"!(?!=)", " not ", expression)
    expression = re.sub(r"\btrue\b", "True", expression)
    expression = re.sub(r"\bfalse\b", "False", expression)
    return eval(  # noqa: S307 - only repository-owned workflow expressions
        " ".join(expression.split()),
        {"__builtins__": {}},
        {
            "github": github,
            "labels": [item["name"] for item in github.event.pull_request.labels],
            "results": results or {},
            "always": lambda: True,
            "cancelled": lambda: cancelled,
            "contains": lambda items, value: value in items,
            "format": lambda template, *args: template.format(*args),
        },
    )


def render(template: str, github: Any) -> str:
    rendered = re.sub(
        r"\$\{\{(.*?)\}\}",
        lambda match: str(evaluate(match.group(1), github)),
        template,
        flags=re.DOTALL,
    )
    assert isinstance(rendered, str)
    return rendered


class TestReadyLabelCI(unittest.TestCase):
    def setUp(self) -> None:
        self.workflows = {
            path.name: yaml.safe_load(path.read_text())
            for path in (ROOT / ".github/workflows").glob("*.yml")
            if path.name == "build_wheel.yml"
        }

    def scheduled(
        self,
        workflow: dict[str, Any],
        github: Any,
        failed: str | None = None,
        *,
        cancelled: bool = False,
    ) -> list[str]:
        results: dict[str, str] = {}
        running = []
        pending = dict(workflow["jobs"])
        while pending:
            progressed = False
            for name, job in list(pending.items()):
                needs = job.get("needs", [])
                if isinstance(needs, str):
                    needs = [needs]
                if any(need not in results for need in needs):
                    continue
                condition = job.get("if", "true")
                dependencies_ok = all(results[need] == "success" for need in needs)
                explicit_status = any(status in condition for status in ("always()", "cancelled()"))
                enabled = (explicit_status or (dependencies_ok and not cancelled)) and evaluate(
                    condition,
                    github,
                    results,
                    cancelled=cancelled,
                )
                results[name] = (
                    ("failure" if name == failed else "success") if enabled else "skipped"
                )
                if enabled:
                    running.append(name)
                del pending[name]
                progressed = True
            if not progressed:
                raise AssertionError(f"unresolved job dependencies: {set(pending)}")
        return running

    def test_pr_lifecycle(self) -> None:
        events = [
            ("opened", False, False, "", False),
            ("synchronize", False, False, "", False),
            ("reopened", False, False, "", False),
            ("ready_for_review", False, False, "", False),
            ("labeled", True, False, "ready", True),
            ("synchronize", True, False, "", True),
            ("reopened", True, False, "", True),
            ("ready_for_review", True, False, "", True),
            ("labeled", True, True, "ready", False),
            ("synchronize", True, True, "", False),
            ("converted_to_draft", True, True, "", False),
            ("unlabeled", False, False, "ready", False),
            ("labeled", True, False, "bug", False),
            ("unlabeled", True, False, "bug", False),
            ("labeled", False, False, "bug", False),
        ]
        for filename, workflow in self.workflows.items():
            triggers = workflow.get("on", workflow.get(True))["pull_request"]["types"]
            for action, ready, draft, label, expected in events:
                with self.subTest(
                    workflow=filename, action=action, ready=ready, draft=draft, label=label
                ):
                    self.assertIn(action, triggers)
                    github = context(action, ready=ready, draft=draft, label=label)
                    running = self.scheduled(workflow, github)
                    self.assertEqual(bool(running), expected)
                    if expected:
                        self.assertEqual(set(running), set(workflow["jobs"]))

    @pytest.mark.l1  # type: ignore[misc]
    def test_reviews_do_not_trigger_validation(self) -> None:
        for filename, workflow in self.workflows.items():
            with self.subTest(workflow=filename):
                triggers = workflow.get("on", workflow.get(True))
                self.assertNotIn("pull_request_review", triggers)

    def test_manual_dispatch_remains_enabled_without_push(self) -> None:
        for name, workflow in self.workflows.items():
            triggers = workflow.get("on", workflow.get(True))
            branches = ["main", "release/v*"] if name == "build_wheel.yml" else ["main"]
            self.assertEqual(triggers["pull_request"]["branches"], branches)
            self.assertIn("workflow_dispatch", triggers)
            self.assertNotIn("push", triggers)
            github = context(event="workflow_dispatch", ready=False, draft=True)
            self.assertEqual(
                set(self.scheduled(workflow, github)),
                set(workflow["jobs"]),
            )

    def test_label_edits_do_not_cancel_unrelated_runs(self) -> None:
        for workflow in self.workflows.values():
            group = workflow["concurrency"]["group"]
            normal = render(group, context())
            for action, ready, draft, label in (
                ("labeled", True, False, "ready"),
                ("unlabeled", False, False, "ready"),
                ("converted_to_draft", True, True, ""),
            ):
                github = context(action, ready=ready, draft=draft, label=label)
                self.assertEqual(render(group, github), normal)
                self.assertTrue(evaluate(workflow["concurrency"]["cancel-in-progress"], github))
            for action in ("labeled", "unlabeled"):
                github = context(action, label="bug")
                self.assertNotEqual(render(group, github), normal)
                second = copy.deepcopy(github)
                second.run_id += 1
                self.assertNotEqual(render(group, second), render(group, github))

    @pytest.mark.l1  # type: ignore[misc]
    def test_local_test_runners_preserve_levels_and_resource_safety(self) -> None:
        local_runner = (ROOT / "tools/pre_commit/run_tests.sh").read_text()
        self.assertIn("VLLM_GR_TEST_LEVEL", local_runner)
        self.assertIn(
            "python3 -m pytest -x --run-slow --strict-test-levels --durations=10 -s tests",
            local_runner,
        )
        level_runner = (ROOT / "tools/ci/run_test_level.sh").read_text()
        self.assertIn("--strict-test-levels", level_runner)
        self.assertIn("--run-slow", level_runner)
        self.assertIn("$status -eq 5", level_runner)
        self.assertIn('"$level" == l5', level_runner)
        resource_runner = (ROOT / "tools/ci/run_resource_level.sh").read_text()
        self.assertIn('"${VLLM_GR_ISOLATED_RUNNER:-false}" != true', resource_runner)
        self.assertIn("bash tests/development/test_resource.sh", resource_runner)
        self.assertIn("grep -q 'SKIP'", resource_runner)
        self.assertIn("status=${PIPESTATUS[0]}", resource_runner)


if __name__ == "__main__":
    unittest.main()


pytestmark = pytest.mark.cpu_test
