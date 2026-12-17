"""Machine-independent extraction from authorized daily exchange trade CSV archives."""

import gzip
import re
import sys
from pathlib import Path

pattern = re.compile(rb"^[^,]+,aec-cbb-[a-z0-9]+-[a-z0-9]+-202[56]-[0-9]{2}-[0-9]{2},")
with gzip.open("trades.gz", "xb", compresslevel=1) as out:
    for file in sorted(Path(sys.argv[1]).glob("*.csv.gz")):
        if file.name[:6] not in (
            "202511",
            "202512",
            "202601",
            "202602",
            "202603",
            "202604",
            "202611",
            "202612",
        ):
            continue
        with gzip.open(file, "rb") as f:
            for line in f:
                if pattern.match(line):
                    out.write(line)
