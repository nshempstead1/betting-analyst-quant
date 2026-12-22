"""Owner-only paper statement from verified first issues."""

from feed import *
import csv


def statement(f, stream):
    fields = "sport scheduled_start_utc away_team home_team market selection line side price price_type fee probability edge issue_utc recorded_utc quote_utc model_version state grade event_id market_slug issuance_id model_sha256".split()
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    for p in sorted(f["plays"], key=lambda p: p["original"]["scheduled_start_utc"]):
        writer.writerow(
            dict(
                p["original"],
                state=p["state"],
                grade=(p["grade"] or {}).get("grade", "PENDING"),
            )
        )


if __name__ == "__main__":
    statement(feed(sys.argv[1]), sys.stdout)
