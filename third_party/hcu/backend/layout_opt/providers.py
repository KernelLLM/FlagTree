"""Resolve registered providers only when a policy or a cache key needs them."""

from importlib import import_module

from .registry import PriceModel, Specialist


def load_provider(spec: Specialist):
    return import_module(".models." + spec.module, __package__)


def policy_id(spec: Specialist):
    provider = load_provider(spec)
    if isinstance(spec, PriceModel):
        if spec.name == "dual_paged_price":
            return f"{provider.POLICY}-{provider.PRICE_SHA256}"
        if spec.name == "linked_matrix_price":
            return f"{provider.POLICY}-{provider.data()['training_sha256']}"
        return provider.POLICY
    if spec.name == "loop_operand_span":
        return provider.POLICY if provider.enabled() else None
    return provider.selected_policy()
