# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Discover and cache an independent GR platform, following vLLM-Omni.

Importing this package must not load vllm, torch, or any device backend:
the winning class is imported only during resolution, and the interface
contract (which subclasses vLLM's Platform) is deferred for the same
reason. Probes read vLLM's current_platform lazily inside their bodies.
"""

from __future__ import annotations

import logging
import os
from importlib import metadata
from inspect import signature
from threading import RLock
from typing import TYPE_CHECKING, Any

from .errors import AmbiguousBackendError, UnsupportedBackendError
from .identity import qualified_class_name

if TYPE_CHECKING:
    from vllm.platforms.interface import Platform

    from .interface import GRPlatform

logger = logging.getLogger(__name__)
PLATFORM_PLUGINS_GROUP = "vllm_gr.platform_plugins"
_lock = RLock()
_current_gr_platform: GRPlatform | None = None
_native_platform: Platform | None = None
_vendor_platform: Platform | None = None
_resolving = False


def _after_fork() -> None:
    global _lock, _current_gr_platform, _native_platform, _resolving
    _lock = RLock()
    _current_gr_platform = _native_platform = None
    _resolving = False


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


def cuda_platform_plugin() -> str | None:
    from vllm.platforms import current_platform

    if current_platform.is_cuda() and current_platform.device_type == "cuda":
        return "vllm_gr.platforms.cuda.platform.CudaGRPlatform"
    return None


def ascend_platform_plugin() -> str | None:
    from vllm.platforms import current_platform

    if current_platform.device_type == "npu":
        from .identity import qualified_class_name

        if any(
            qualified_class_name(cls) == "vllm_ascend.platform.NPUPlatform"
            for cls in type(current_platform).__mro__
        ):
            return "vllm_gr.platforms.ascend.platform.AscendGRPlatform"
    return None


def musa_platform_plugin() -> str | None:
    from vllm.platforms import current_platform

    if current_platform.device_type != "musa":
        return None

    if any(
        qualified_class_name(cls) == "vllm_musa.platform.MUSAPlatformBase"
        for cls in type(current_platform).__mro__
    ):
        return "vllm_gr.platforms.musa.platform.MUSAPlatform"
    return None


BUILTIN_PROBES = {
    "cuda": cuda_platform_plugin,
    "ascend": ascend_platform_plugin,
    "musa": musa_platform_plugin,
}


def _origin(entry: metadata.EntryPoint) -> str:
    dist = entry.dist
    return f"{dist.name if dist is not None else '<unknown distribution>'}:{entry.name}"


def _resolve(native: Platform) -> GRPlatform:
    from vllm.utils.import_utils import resolve_obj_by_qualname

    from .interface import GRPlatform, UnspecifiedGRPlatform

    matches: list[tuple[metadata.EntryPoint, str]] = []
    for entry in metadata.entry_points(group=PLATFORM_PLUGINS_GROUP):
        try:
            probe = entry.load()
        except Exception:
            logger.warning("Could not load GR probe %s", _origin(entry), exc_info=True)
            continue
        # An old probe(identity) must not silently fall back to a built-in.
        try:
            signature(probe).bind()
        except (TypeError, ValueError) as exc:
            raise TypeError(
                f"GR platform probe {_origin(entry)} must accept zero arguments"
            ) from exc
        try:
            path = probe()
        except Exception:
            logger.warning("GR platform probe %s failed", _origin(entry), exc_info=True)
            continue
        if path is not None:
            if not isinstance(path, str) or not path:
                raise TypeError(
                    f"GR platform probe {_origin(entry)} must return a class path or None"
                )
            matches.append((entry, path))

    if len(matches) > 1:
        origins = ", ".join(sorted(_origin(entry) for entry, _ in matches))
        raise AmbiguousBackendError(f"Multiple external GR platforms match: {origins}")

    selected_entry: metadata.EntryPoint | None = None
    if matches:
        selected_entry, path = matches[0]
        origin = _origin(selected_entry)
    else:
        builtins = [(name, path) for name, probe in BUILTIN_PROBES.items() if (path := probe())]
        if not builtins:
            return UnspecifiedGRPlatform()
        if len(builtins) > 1:
            raise AmbiguousBackendError(f"Multiple built-in GR integrations match: {builtins}")
        origin, path = builtins[0]

    platform_cls = resolve_obj_by_qualname(path)
    if not isinstance(platform_cls, type) or not issubclass(platform_cls, GRPlatform):
        raise TypeError(f"{origin} selected {path}, expected a GRPlatform subclass")
    native_type = getattr(platform_cls, "native_platform_type", None)
    if native_type is not None and not isinstance(native, native_type):
        raise RuntimeError(
            f"{origin} selected {path} for incompatible native platform {qualified_class_name(type(native))}"
        )
    try:
        platform = platform_cls()
    except Exception as exc:
        raise RuntimeError(f"Could not initialize selected GR platform {origin}") from exc
    if selected_entry is not None and selected_entry.dist is not None:
        platform.plugin_distribution = selected_entry.dist.name
    logger.debug("Selected GR platform %s from %s", path, origin)
    return platform


def get_current_gr_platform(*, required: bool = True) -> GRPlatform:
    from vllm.platforms import current_platform

    from .interface import GRPlatform, UnspecifiedGRPlatform

    global _current_gr_platform, _native_platform, _resolving
    with _lock:
        if isinstance(current_platform, GRPlatform) and not isinstance(
            current_platform, UnspecifiedGRPlatform
        ):
            # A worker-boundary installation already made this process's
            # platform the GR platform: adopt it instead of resolving
            # against it. The builtin probes re-match through the MRO, so
            # resolving against the installed platform would instantiate a
            # second platform object and mislabel it as the native one.
            _current_gr_platform = _native_platform = current_platform
        elif _current_gr_platform is None or _native_platform is not current_platform:
            if _resolving:
                raise RuntimeError("Recursive GR platform discovery")
            _resolving = True
            try:
                selected = _resolve(current_platform)
                _current_gr_platform, _native_platform = selected, current_platform
            finally:
                _resolving = False
        if required and isinstance(_current_gr_platform, UnspecifiedGRPlatform):
            raise UnsupportedBackendError(
                f"No GR integration for {qualified_class_name(type(current_platform))} "
                f"({current_platform._enum.name}, device_type={current_platform.device_type!r})"
            )
        return _current_gr_platform


def get_vendor_platform() -> Platform:
    """Return the vendor platform this process started with.

    State that vLLM caches per platform class, such as the global graph pool,
    belongs to the vendor class even after a GR platform has taken the slot.
    The vendor platform is the one recorded by
    ``install_gr_platform_on_worker``; with no GR platform installed it is
    the current platform.
    """
    if _vendor_platform is not None:
        return _vendor_platform
    import vllm.platforms as vllm_platforms

    return vllm_platforms.current_platform


def select_gr_attention_backend(vllm_config: Any) -> bool:
    """Carry the engine's Beam attention intent in the native backend field.

    ``attention_config.backend`` is part of vLLM's selector cache key, so a GR
    engine resolves attention under ``(CUSTOM, ...)`` and does not share an
    entry with engines that use automatic selection. An engine that uses the
    native ``CUSTOM`` slot has the same key; ``fence_attention_selection_cache``
    keeps the two apart. vLLM-Ascend resets the field on every ``VllmConfig``
    post-init, so the Worker writes it from the engine's own GR settings right
    before building its runner. Returns whether the engine selects Beam
    attention.

    Engine creation validates user input and raises ``ValueError``; this is
    the Worker's re-check of the configuration it receives, covering the
    global backend and ``backend_per_kind``, and raises ``RuntimeError``.
    """
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    from vllm_gr.config import GRAttentionBackend, GRConfig

    attention = getattr(vllm_config, "attention_config", None)
    if attention is None:
        return False
    if GRConfig.from_vllm_config(vllm_config).attention_backend is not GRAttentionBackend.CUSTOM:
        return False
    allowed = (None, AttentionBackendEnum.CUSTOM)
    selected = getattr(attention, "backend", None)
    conflicting = [] if selected in allowed else [repr(selected)]
    for kind, kind_backend in (getattr(attention, "backend_per_kind", None) or {}).items():
        if kind_backend not in allowed:
            conflicting.append(f"{kind}={getattr(kind_backend, 'name', kind_backend)}")
    if conflicting:
        raise RuntimeError(
            "GR settings select the CUSTOM attention backend, but the engine "
            f"configuration carries {', '.join(conflicting)}; engine creation must "
            "reject this"
        )
    attention.backend = AttentionBackendEnum.CUSTOM
    return True


def install_gr_platform_on_worker(vllm_config: Any) -> bool:
    """Serve as this worker process's platform and select its attention backend.

    ``worker_cls`` already proved this process runs a GR engine, so the
    process scope is clean. The selected GR platform must extend the vendor
    platform active in this process: every native consumer then keeps vendor
    behavior through the MRO, and the only addition reachable from vLLM is
    ``GRPlatform.get_attn_backend_cls``. Returns whether this call performed
    the replacement; a repeat call keeps the recorded vendor platform. Each
    call also fences the selector cache before this engine resolves attention.
    """
    integration = get_current_gr_platform()
    import vllm.platforms as vllm_platforms

    from .interface import GRPlatform

    global _vendor_platform
    current = vllm_platforms.current_platform
    if isinstance(current, GRPlatform):
        if _vendor_platform is None:
            # Only this function records the vendor platform before it takes
            # the slot, so a GR platform found here without that record was
            # put in place some other way and the vendor platform is unknown.
            raise RuntimeError(
                "The platform slot already holds a GR platform that was not installed "
                "by install_gr_platform_on_worker; the vendor platform it replaced is unknown"
            )
        fence_attention_selection_cache()
        select_gr_attention_backend(vllm_config)
        return False
    if not isinstance(integration, type(current)):
        raise RuntimeError(
            f"GR platform {qualified_class_name(type(integration))} does not extend "
            f"this process's platform {qualified_class_name(type(current))} "
            "and cannot take the platform slot"
        )
    _vendor_platform = current
    vllm_platforms.current_platform = integration
    fence_attention_selection_cache()
    select_gr_attention_backend(vllm_config)
    return True


def fence_attention_selection_cache() -> None:
    """Drop attention selections cached for other engines in this process.

    vLLM's selector cache is keyed by backend, selector configuration and
    head count, without the engine, and ``CUSTOM`` is shared between GR
    attention and separately registered native backends. An entry resolved for
    one engine must therefore not answer another: the GR Worker fences before
    its engine resolves attention, and the GR model load fences again when it
    ends. Best effort: vLLM owns the cache.
    """
    try:
        from vllm.v1.attention import selector

        selector._cached_get_attn_backend.cache_clear()
    except Exception:
        logger.debug("Could not clear the native attention cache", exc_info=True)


if TYPE_CHECKING:
    current_gr_platform: GRPlatform


def __getattr__(name: str):
    if name == "current_gr_platform":
        return get_current_gr_platform(required=False)
    raise AttributeError(name)
