from history import *

for s in sys.argv[1:]:
    i = History(s, "2026-12-22")
    g = i.games()
    print(s, len(g), g.day.min(), g.day.max(), g.groupby("season").size().tolist())
    if s != "NHL":
        g = i.enhanced(g)
        print((g.eh.notna().groupby(g.season).mean().round(3)).tolist())
    else:
        for y in range(2015, 2027):
            i.design(y)
