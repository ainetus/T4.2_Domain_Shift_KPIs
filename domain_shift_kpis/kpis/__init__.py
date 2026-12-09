"""The domain shift KPIs, one sub-package per KPI."""
from typing import Dict, Type

from ..core.kpi_base import DomainShiftKPI
from .adaptation_time import DsAdaptationTime
from .forgetting_rate import DsForgettingRate

KPIS: Dict[str, Type[DomainShiftKPI]] = {
    DsAdaptationTime.name: DsAdaptationTime,
    DsForgettingRate.name: DsForgettingRate,
}


def get_kpi(name: str) -> Type[DomainShiftKPI]:
    """KPI class from its name, e.g. ``"forgetting_rate"``."""
    if name not in KPIS:
        raise KeyError(f"Unknown KPI '{name}'; available KPIs: {sorted(KPIS)}")
    return KPIS[name]


__all__ = ["KPIS", "get_kpi", "DsAdaptationTime", "DsForgettingRate"]
