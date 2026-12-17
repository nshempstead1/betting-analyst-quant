"""Read-only data provider adapters for the shared quantitative sports research lake."""

from research.shared.adapters.base import (
    AdapterResult,
    BaseProviderAdapter,
    ProviderSpec,
    ProviderUnavailableError,
)
from research.shared.adapters.providers import (
    ADAPTER_BY_ID,
    ALL_ADAPTER_CLASSES,
    BartTorvikAdapter,
    CollegeBasketballDataAdapter,
    HistoricalWeatherForecastAdapter,
    KalshiPublicAdapter,
    KenPomOfficialApiAdapter,
    MoneyPuckAdapter,
    NflverseAdapter,
    OfficialNbaInjuryAdapter,
    PolymarketUsPublicAdapter,
    TheOddsApiHistoricalAdapter,
    get_provider_coverage_matrix,
)

__all__ = [
    "ADAPTER_BY_ID",
    "ALL_ADAPTER_CLASSES",
    "AdapterResult",
    "BaseProviderAdapter",
    "BartTorvikAdapter",
    "CollegeBasketballDataAdapter",
    "HistoricalWeatherForecastAdapter",
    "KalshiPublicAdapter",
    "KenPomOfficialApiAdapter",
    "MoneyPuckAdapter",
    "NflverseAdapter",
    "OfficialNbaInjuryAdapter",
    "PolymarketUsPublicAdapter",
    "ProviderSpec",
    "ProviderUnavailableError",
    "TheOddsApiHistoricalAdapter",
    "get_provider_coverage_matrix",
]
