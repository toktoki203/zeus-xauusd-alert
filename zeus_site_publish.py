"""Publish one local scan to the owner-private ZEUS Site. No public write or retries."""
import base64, hashlib, hmac, json, os, re, struct, sys
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

ENDPOINT = "https://zeus-quant-terminal.tedros-mind-6467.chatgpt.site/api/ingest"
REPO = "toktoki203/zeus-xauusd-alert"
MAX_BODY = 4 * 1024 * 1024
MAX_PNG = 1_179_630
from zeus_market_policy import SYMBOLS
# The private ZEUS Hub uses schema v2 with the exact seven canonical asset keys.
# Preserve all asset metadata; optional PNGs are budgeted separately.
PNG_FIELDS = {"snapshot_image": "amd_latest", "distribution_image": "distribution", "profile_image": "profile"}

class InvalidBundle(ValueError): pass

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None

def capped(path, cap):
    with path.open("rb") as stream:
        data = stream.read(cap + 1)
    if len(data) > cap:
        raise InvalidBundle("file size limit")
    return data

def png_data(path):
    data = capped(path, MAX_PNG)
    if len(data) < 45 or not data.startswith(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR") or not data.endswith(b"\x00\x00\x00\x00IEND\xaeB\x60\x82"):
        raise InvalidBundle("invalid PNG")
    w, h = struct.unpack_from(">II", data, 16)
    if not (1 <= w <= 2400 and 1 <= h <= 1800):
        raise InvalidBundle("invalid PNG dimensions")
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")

def build_body(docs, run_id, commit):
    if not re.fullmatch(r"[1-9][0-9]{0,15}", run_id) or int(run_id) > 2**53 - 1:
        raise InvalidBundle("invalid run id")
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise InvalidBundle("invalid commit")
    snapshot = json.loads(capped(docs / "zeus_radar_state.json", MAX_BODY))
    history = [json.loads(line) for line in capped(docs / "signal_history.jsonl", MAX_BODY).splitlines() if line.strip()]
    if len(history) > 200:
        raise InvalidBundle("history item limit")
    assets = snapshot.get("assets")
    if snapshot.get("schema_version") != 2 or not isinstance(assets, dict) or not assets or set(assets) - set(SYMBOLS):
        raise InvalidBundle("unsupported snapshot")
    # Keep the canonical expanded state and run-scoped history. Copy locally so
    # optional image omission cannot alter the authoritative scanner artifact.
    snapshot = {k: snapshot[k] for k in ("schema_version", "engine_version", "updated_at", "amd_phase") if k in snapshot}
    snapshot["assets"] = {symbol: dict(asset) for symbol, asset in assets.items() if isinstance(asset, dict)}
    if len(snapshot["assets"]) != len(assets):
        raise InvalidBundle("invalid asset")
    history = [row for row in history if isinstance(row, dict) and row.get("symbol") in SYMBOLS]
    images, cards = {}, {}
    payload = {"snapshot": snapshot, "history": history, "images": images, "cards": cards,
            "source": {"run_id": int(run_id), "commit": commit,
                "url": f"https://github.com/{REPO}/actions/runs/{run_id}",
                "artifact_created_at": snapshot["updated_at"], "history_scope": "PER_RUN_ONLY"}}
    def encoded():
        return json.dumps(payload, allow_nan=False, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

    # Full snapshots and numeric evidence are mandatory; only visual PNGs can be
    # omitted when the private ingest body budget would be exceeded.
    chart_refs = {}
    for symbol, asset in snapshot["assets"].items():
        for field, kind in PNG_FIELDS.items():
            ref = asset.get(field)
            if ref is None:
                continue
            fname = f"{symbol}_{kind}.png"
            if ref != f"snapshots/{fname}":
                raise InvalidBundle("unexpected chart reference")
            chart_refs[(symbol, field)] = (ref, png_data(docs / "snapshots" / fname))
            asset[field] = None
    body = encoded()
    if len(body) > MAX_BODY:
        raise InvalidBundle("mandatory bundle size limit")
    # Prioritize each asset's AMD snapshot before diagnostic distribution/profile.
    for field, kind in PNG_FIELDS.items():
        for symbol in SYMBOLS:
            if (symbol, field) not in chart_refs:
                continue
            ref, image = chart_refs[(symbol, field)]
            asset = snapshot["assets"][symbol]
            asset[field] = ref
            if kind == "amd_latest":
                images[symbol] = image
            else:
                cards.setdefault(symbol, {})[kind] = image
            proposed = encoded()
            if len(proposed) <= MAX_BODY:
                body = proposed
            else:
                asset[field] = None
                if kind == "amd_latest":
                    del images[symbol]
                else:
                    del cards[symbol][kind]
                    if not cards[symbol]:
                        del cards[symbol]
    return body

def publish(body, token, opener=None):
    if not token or not token.isascii() or any(not 33 <= ord(ch) <= 126 for ch in token):
        raise InvalidBundle("invalid service configuration")
    key = hashlib.sha256(("zeus-ingest-v1\0" + token).encode("utf-8")).hexdigest().encode("ascii")
    signature = hmac.new(key, body, hashlib.sha256).hexdigest()
    request = Request(ENDPOINT, data=body, method="POST", headers={
        "OAI-Sites-Authorization": "Bearer " + token,
        "X-Zeus-Ingest-Key": "sha256=" + signature,
        "Content-Type": "application/json; charset=utf-8"})
    opener = opener or build_opener(ProxyHandler({}), NoRedirect())
    with opener.open(request, timeout=20) as response:
        if response.status != 201:
            raise InvalidBundle("unexpected response status")
        receipt=json.loads(response.read(4096))
        target=json.loads(body)
        if receipt.get("ok") is not True or receipt.get("run_id")!=target["source"]["run_id"] or receipt.get("updated_at")!=target["snapshot"]["updated_at"]:
            raise InvalidBundle("unconfirmed receipt")

def main():
    if os.environ.get("GITHUB_REPOSITORY") != REPO or os.environ.get("GITHUB_REF") != "refs/heads/main":
        print("Skipped private Site publisher: not the main run of the ZEUS repository.")
        return 0
    token = os.environ.get("ZEUS_SITE_SERVICE_TOKEN")
    if not token:
        print("Skipped private Site publisher: not configured.")
        return 0
    try:
        body = build_body(Path("docs"), os.environ.get("GITHUB_RUN_ID", ""), os.environ.get("GITHUB_SHA", ""))
        publish(body, token)
    except HTTPError as exc:
        print(f"Private Site rejected bundle (HTTP {exc.code}); bot and artifact are unchanged.", file=sys.stderr)
        return 1
    except (OSError, URLError, ValueError, KeyError, TypeError, AttributeError):
        print("Private Site publication failed validation or transport; bot and artifact are unchanged.", file=sys.stderr)
        return 1
    print(f"Private Site confirmed snapshot ({len(body)} bytes).")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
