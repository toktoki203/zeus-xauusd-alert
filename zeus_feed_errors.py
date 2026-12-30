"""Allowlisted feed diagnostics. Never preserve provider messages, URL or body."""
_TD_CODES = {
    "400": "PARAMETER_INVALID", "401": "AUTHENTICATION_FAILED",
    "403": "ENTITLEMENT_DENIED", "404": "DATA_NOT_FOUND",
    "429": "RATE_LIMITED", "500": "PROVIDER_UNAVAILABLE",
    "502": "PROVIDER_UNAVAILABLE", "503": "PROVIDER_UNAVAILABLE",
    "504": "PROVIDER_UNAVAILABLE",
}
_OKX_CODES = {
    "50001": "PROVIDER_UNAVAILABLE", "50004": "PROVIDER_TIMEOUT",
    "50005": "ENDPOINT_UNAVAILABLE", "50011": "RATE_LIMITED",
    "50013": "RATE_LIMITED", "50109": "DOMAIN_UNAVAILABLE",
    "50110": "IP_ACCESS_RESTRICTED", "50120": "ENTITLEMENT_DENIED",
    "50121": "IP_ACCESS_RESTRICTED", "51000": "PARAMETER_INVALID",
    "51001": "INSTRUMENT_NOT_FOUND", "51002": "INSTRUMENT_MISMATCH",
}
_HTTP = {
    400: "PARAMETER_INVALID", 401: "AUTHENTICATION_FAILED",
    403: "ACCESS_FORBIDDEN_UNSPECIFIED", 404: "DATA_OR_ENDPOINT_NOT_FOUND",
    410: "ENDPOINT_UNAVAILABLE", 429: "RATE_LIMITED", 451: "ACCESS_RESTRICTED_UNSPECIFIED",
    500: "PROVIDER_UNAVAILABLE", 502: "PROVIDER_UNAVAILABLE",
    503: "PROVIDER_UNAVAILABLE", 504: "PROVIDER_UNAVAILABLE",
}
_REASONS = set(_TD_CODES.values()) | set(_OKX_CODES.values()) | set(_HTTP.values()) | {
    "PROVIDER_ERROR_UNSPECIFIED", "HTTP_ERROR_UNSPECIFIED", "NETWORK_TIMEOUT",
    "NETWORK_UNREACHABLE", "RESPONSE_INVALID", "METADATA_MISMATCH",
    "INSUFFICIENT_HISTORY", "INVALID_CANDLES", "INVALID_CONTRACT_VOLUME",
    "CANDLE_GAPS", "MISSING_KEY", "SYMBOL_NOT_ALLOWED",
}
_STAGES = {"LATEST", "HISTORY", "SERIES", "VALIDATION"}


class FeedFailure(ValueError):
    def __init__(self, reason, *, stage=None, http_status=None, provider_code=None):
        self.reason = reason if reason in _REASONS else "PROVIDER_ERROR_UNSPECIFIED"
        self.stage = stage if stage in _STAGES else None
        self.http_status = http_status if type(http_status) is int and 100 <= http_status <= 599 else None
        self.provider_code = provider_code if isinstance(provider_code,str) and (
            provider_code in _TD_CODES or provider_code in _OKX_CODES) else None
        super().__init__(self.reason)

    def diagnostic(self):
        result = {"failure_reason": self.reason}
        for field in ("stage","http_status","provider_code"):
            value = getattr(self, field)
            if value is not None:
                result[field] = value
        return result


def provider_failure(provider, *, stage, code=None, http_status=None):
    codes = _TD_CODES if provider=="TWELVE" else _OKX_CODES if provider=="OKX" else {}
    # Do not stringify arbitrary body objects or emit unknown numeric strings.
    code = str(code) if type(code) in (int,str) else None
    if code in codes:
        return FeedFailure(codes[code], stage=stage, http_status=http_status, provider_code=code)
    if type(http_status) is int and http_status>=400:
        reason = _HTTP.get(http_status, "HTTP_ERROR_UNSPECIFIED")
    else:
        reason = "PROVIDER_ERROR_UNSPECIFIED"
    return FeedFailure(reason, stage=stage, http_status=http_status)
