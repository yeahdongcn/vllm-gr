# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Select and expand Buildkite steps before uploading pipelines."""

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

HARDWARE_PATH = Path(__file__).resolve().parents[1] / "ci_mirror_hardwares.yml"
CI_STEPS_PATH = HARDWARE_PATH.parents[1] / "ci-steps.yml"
# Scheduled build-level HF_TOKEN values can override a pod env entry with the
# same name. Presets inject the Kubernetes secret under this alias. `$$` survives
# Buildkite upload interpolation so the job shell exports HF_TOKEN afterwards.
HF_TOKEN_ENV = "VLLM_CI_HF_TOKEN"
HF_TOKEN_EXPORT = (
    f'if [ -n "$${{{HF_TOKEN_ENV}:-}}" ]; then export HF_TOKEN="$${{{HF_TOKEN_ENV}}}"; fi'
)
PATCH_INVENTORY_PATHS = {
    b"docs/design/patch_inventory.yaml",
    b"docs/design/runtime_patch_inventory.md",
}


def is_documentation(path: bytes) -> bool:
    return (
        path not in PATCH_INVENTORY_PATHS
        and (path.startswith(b"docs/") or path.endswith(b".md") or path == b"mkdocs.yml")
        and b"\\" not in path
        and not any(byte < 32 or byte == 127 for byte in path)
    )


def is_docs_only_pr() -> bool:
    if not os.environ.get("BUILDKITE_PULL_REQUEST", "").isdigit():
        return False
    if os.environ.get("BUILDKITE_PULL_REQUEST_BASE_BRANCH") != "main":
        return False

    try:
        # Buildkite can check out GitHub's synthetic merge instead of the PR head.
        head = os.environ.get("BUILDKITE_PULL_REQUEST_HEAD_COMMIT") or "HEAD"
        if head != "HEAD" and (
            len(head) != 40 or any(c not in "0123456789abcdef" for c in head.lower())
        ):
            raise ValueError("invalid PR head SHA")
        git_options = {"check": True, "capture_output": True, "timeout": 60}
        if (
            subprocess.run(
                ["git", "rev-parse", "--is-shallow-repository"], **git_options
            ).stdout.strip()
            != b"false"
        ):
            raise ValueError("shallow checkout")
        subprocess.run(["git", "fetch", "--no-tags", "origin", "refs/heads/main"], **git_options)
        bases = subprocess.run(
            ["git", "merge-base", "--all", "FETCH_HEAD", head], **git_options
        ).stdout.split()
        if len(bases) != 1:
            raise ValueError("no unique PR merge base")
        diff = subprocess.run(
            [
                "git",
                "diff",
                "--no-renames",
                "--ignore-submodules=none",
                "--name-status",
                "-z",
                bases[0].decode("ascii"),
                head,
                "--",
            ],
            **git_options,
        ).stdout
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        print(f"Cannot classify PR diff, running normal CI: {error}", file=sys.stderr)
        return False

    # With rename detection disabled, a move must qualify at both paths.
    if not diff.endswith(b"\0"):
        return False
    fields = diff[:-1].split(b"\0")
    return len(fields) % 2 == 0 and all(
        status in {b"A", b"D", b"M"} and is_documentation(path)
        for status, path in zip(fields[::2], fields[1::2])
    )


def _preset_uses_scoped_hf_token(preset: dict[str, Any]) -> bool:
    plugins = preset.get("plugins")
    if not isinstance(plugins, list):
        return False
    for plugin in plugins:
        if not isinstance(plugin, dict):
            continue
        kubernetes = plugin.get("kubernetes")
        if not isinstance(kubernetes, dict):
            continue
        pod = kubernetes.get("podSpec")
        if not isinstance(pod, dict):
            continue
        containers = pod.get("containers")
        if not isinstance(containers, list):
            continue
        for container in containers:
            if not isinstance(container, dict):
                continue
            env = container.get("env")
            if not isinstance(env, list):
                continue
            for item in env:
                if not isinstance(item, dict) or item.get("name") != HF_TOKEN_ENV:
                    continue
                value_from = item.get("valueFrom")
                if not isinstance(value_from, dict):
                    continue
                secret = value_from.get("secretKeyRef")
                if (
                    isinstance(secret, dict)
                    and secret.get("name") == "hf-readonly-token"
                    and secret.get("key") == "token"
                ):
                    return True
    return False


def _prepend_hf_token_export(step: dict[str, Any]) -> None:
    """Restore HF_TOKEN from the scoped secret after Buildkite merges env."""
    export = HF_TOKEN_EXPORT

    def _join(command: str) -> str:
        if not command:
            return export
        if command.startswith(export):
            return command
        return f"{export}\n{command}"

    if "commands" in step:
        commands = step["commands"]
        if isinstance(commands, str):
            step["commands"] = _join(commands)
            return
        if isinstance(commands, list):
            if not commands or commands[0] != export:
                step["commands"] = [export, *commands]
            return
        raise ValueError("step commands must be a string or list when restoring HF_TOKEN")

    command = step.get("command")
    if command is None:
        return
    if isinstance(command, str):
        step["command"] = _join(command)
        return
    if isinstance(command, list):
        if not command or command[0] != export:
            step["command"] = [export, *command]
        return
    raise ValueError("step command must be a string or list when restoring HF_TOKEN")


def expand_steps(steps: list[Any], presets: dict[str, dict[str, Any]]) -> None:
    for step in steps:
        if not isinstance(step, dict):
            continue
        if "group" in step:
            expand_steps(step["steps"], presets)
        if "mirror_hardwares" not in step:
            continue
        name = step.pop("mirror_hardwares")
        if not isinstance(name, str) or name not in presets:
            raise ValueError(f"Unknown mirror_hardwares preset: {name!r}")
        preset = presets[name]
        conflicts = step.keys() & preset.keys()
        if conflicts:
            raise ValueError(f"Preset {name!r} conflicts with step fields: {sorted(conflicts)}")
        step.update(preset)
        if _preset_uses_scoped_hf_token(preset):
            _prepend_hf_token_export(step)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pipeline", type=Path)
    parser.add_argument("--upload", action="store_true", help="Upload instead of printing YAML")
    args = parser.parse_args()

    if args.upload and args.pipeline.resolve() == CI_STEPS_PATH and is_docs_only_pr():
        print("Skipping Buildkite CI steps for a documentation-only pull request.", file=sys.stderr)
        return 0

    try:
        presets = yaml.safe_load(HARDWARE_PATH.read_text(encoding="utf-8"))["mirror_hardwares"]
        pipeline = yaml.safe_load(args.pipeline.read_text(encoding="utf-8"))
        expand_steps(pipeline["steps"], presets)
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as error:
        parser.error(str(error))

    rendered = yaml.safe_dump(pipeline, sort_keys=False)
    if args.upload:
        return subprocess.run(
            ["buildkite-agent", "pipeline", "upload"],
            input=rendered,
            text=True,
            check=False,
        ).returncode
    sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
