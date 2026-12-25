"""The install command an error gives when an optional dependency is missing.

Who came here through ``tempest-fastapi-sdk`` declared an extra of the SDK, not
of this package, so the command names both.
"""

from __future__ import annotations

from typing import Final

SDK_EXTRAS: Final[dict[str, str]] = {
    "tempest-modelops[modelops]": "modelops",
    "tempest-modelops[onnx]": "modelops-onnx",
    "tempest-modelops[sklearn]": "modelops-sklearn",
    "tempest-modelops[compose]": "modelops-compose",
    "tempest-modelops[prometheus]": "prometheus",
    "tempest-agents[local]": "genai",
    "tempest-agents[local,quant]": "genai,genai-quant",
}
"""The ``tempest-fastapi-sdk`` extras that install the same as each requirement."""


def install_hint(requirement: str) -> str:
    """Return the sentence that says how to install a missing dependency.

    Args:
        requirement (str): A key of :data:`SDK_EXTRAS`.

    Returns:
        str: The ``pip`` command, and the SDK extra that brings the same.
    """
    return (
        f"Install with: pip install {requirement} "
        f"(tempest-fastapi-sdk[{SDK_EXTRAS[requirement]}] brings it too)"
    )


__all__: list[str] = ["SDK_EXTRAS", "install_hint"]
