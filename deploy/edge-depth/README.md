# Read-only pregame depth recorder

Install collect.py at /usr/local/lib/edge-depth/collect.py and the service and timer in /etc/systemd/system. Enable edge-depth.timer. The isolated oneshot has no access to /opt or home directories. It uses anonymous public GETs only.

Every five minutes the timer samples up to 14 main lines. Full-game college basketball spreads take priority. Selection favors the two-sided midpoint nearest 50 cents, then the narrowest spread. A busy college slate can occupy the full cycle. Quotes rotate across events. Coverage is sparse, not a continuous trade feed. HTTP 429 stops collection and sets a retry deadline.

Inspect /var/lib/edge-depth/status.json and the timestamped gzip files. Each record contains venue slug, ID, scheduled start, line, request, receipt and exchange times, displayed fee coefficient, minimum, and all returned YES bids and offers in price/quantity pairs. NO entry uses 1 minus YES bid and the associated bid quantity. Exclude late, stale or ambiguous observations during replay. A snapshot does not guarantee a fill. Storage stops below 5 GiB free. No existing files are pruned.
