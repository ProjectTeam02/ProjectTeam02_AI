# 파일 역할: 모델 비교 실행에서 OpenRouter 제공사를 하나로 고정하는 설정을 만든다.
"""Provider routing for the comparison runner (evaluation only).

AUTO sends no ``provider`` object, like production. PINNED restricts a request
to one endpoint of the OpenRouter catalog. The production path never uses this.

Slugs and display names come from the catalog; none are written in code. A slug
that does not name exactly one endpoint is refused instead of being guessed.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Mapping

if TYPE_CHECKING:
    from app.model_comparison.catalog import ModelSpec
    from app.model_comparison.openrouter_catalog import (
        OpenRouterModelMetadata,
        ProviderMetadata,
    )

ROUTING_AUTO = "AUTO"
ROUTING_PINNED = "PINNED"

# Parameters LLMFactory sends when the model supports them.
_SENT_PARAMETERS = ("temperature", "max_tokens")


@dataclass(frozen=True, slots=True)
class ProviderPin:
    slug: str
    # Display name that responses use. None only in mock runs, where the catalog
    # is not read.
    provider_name: str | None = None
    quantization: str | None = None
    input_price_per_million: float | None = None
    output_price_per_million: float | None = None
    # Sent parameters that the catalog does not list for this endpoint. With
    # require_parameters such a request is expected to end in 404.
    unlisted_parameters: tuple[str, ...] = ()

    def request_body(self) -> dict[str, Any]:
        return {
            "only": [self.slug],
            "allow_fallbacks": False,
            "require_parameters": True,
        }


def parse_pins(values: list[str]) -> list[tuple[str, str]]:
    """``MODEL=SLUG`` arguments, in the given order."""
    pins: list[tuple[str, str]] = []
    for value in values:
        model_id, separator, slug = value.partition("=")
        pair = (model_id.strip(), slug.strip())
        if not separator or not all(pair):
            raise ValueError(f"expected MODEL=PROVIDER_SLUG, got {value!r}")
        if pair in pins:
            raise ValueError(f"the same pin is given twice: {value!r}")
        pins.append(pair)
    return pins


def _has_standard_tier(endpoint: "ProviderMetadata") -> bool:
    return endpoint.service_tier in (None, "default", "standard")


def resolve_pin(metadata: "OpenRouterModelMetadata", slug: str) -> ProviderPin:
    """Match the slug to exactly one catalog endpoint."""
    listed = ", ".join(sorted(p.tag for p in metadata.providers if p.tag)) or "none"
    matches = [p for p in metadata.providers if p.tag == slug]
    if len(matches) != 1:
        raise ValueError(
            f"{metadata.model_id}: {len(matches)} endpoints have the slug {slug!r}; "
            f"listed slugs: {listed}"
        )
    # A base slug also matches its regions and variants, but not service tiers.
    wider = sorted(
        p.tag
        for p in metadata.providers
        if p.tag and p.tag.startswith(f"{slug}/") and _has_standard_tier(p)
    )
    if wider:
        raise ValueError(
            f"{metadata.model_id}: {slug!r} also matches {', '.join(wider)}; "
            "pin one of the more specific slugs"
        )
    endpoint = matches[0]
    return ProviderPin(
        slug=slug,
        provider_name=endpoint.provider_name,
        quantization=endpoint.quantization,
        input_price_per_million=endpoint.input_price_per_million,
        output_price_per_million=endpoint.output_price_per_million,
        unlisted_parameters=tuple(
            name
            for name in _SENT_PARAMETERS
            if name in metadata.supported_parameters
            and name not in endpoint.supported_parameters
        ),
    )


def pinned_specs(
    specs: tuple["ModelSpec", ...],
    pins: list[tuple[str, str]],
    metadata: Mapping[str, "OpenRouterModelMetadata"] | None,
) -> tuple["ModelSpec", ...]:
    """One spec per model and provider. ``metadata=None`` is for mock runs."""
    by_id = {spec.model_id: spec for spec in specs}
    unknown = sorted({model_id for model_id, _ in pins} - by_id.keys())
    if unknown:
        raise ValueError(f"unknown comparison model(s) in --pin: {', '.join(unknown)}")
    return tuple(
        replace(
            by_id[model_id],
            provider=(
                ProviderPin(slug)
                if metadata is None
                else resolve_pin(metadata[model_id], slug)
            ),
        )
        for model_id, slug in pins
    )
