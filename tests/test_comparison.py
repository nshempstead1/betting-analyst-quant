import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from betting_analyst import comparison as c


def spread(line, bid, ask, **kw):
    return dict(status="MARKET_STATUS_OPEN", sportsMarketType="football_team_full_game_spread",
                line=line, slug=str(line), bestBidQuote={"value":bid}, bestAskQuote={"value":ask}, **kw)


class ComparisonTest(unittest.TestCase):
    def test_main_and_alternates(self):
        a, b, d = spread(-1.5,.68,.70), spread(-5.5,.47,.51), spread(3.5,None,None)
        lines=c.markets(dict(markets=[a,b,d,spread(2,.49,.51,closed=True)]))
        self.assertEqual([m["main"] for m in lines],[None,"inferred",None])
        self.assertIsNone(lines[-1]["bid"])
        a["isMainLine"]=True
        self.assertEqual([m["main"] for m in c.markets(dict(markets=[a,b]))],["posted",None])

    def test_away_probability_uses_opposite_home_line(self):
        p=dict(simulation=dict(spreads={"+3.5":dict(away_cover_no_push=.47)}))
        self.assertEqual(c.prob(p,dict(market_type="SPREAD",line=-3.5)),.47)

    def test_grade_only_before_start_and_same_teams(self):
        with tempfile.TemporaryDirectory() as d, patch.object(c,"STATE",Path(d)), patch.object(c,"SPORTS",("NFL",)):
            (c.STATE/"cache").mkdir()
            (c.STATE/"cache"/"nfl_games.csv").write_text(
                "game_date,away_team,home_team,away_score,home_score\n2026-01-01,A,H,24,21\n")
            line=c.markets({"markets":[spread(-2.5,.49,.51)]})[0]
            line["probabilities"]=dict(codex=.7,original=.4,claude=.5)
            game=dict(slug="test",sport="NFL",date="2026-01-01",start="2026-01-01T20:00:00Z",
                      teams=["A","H"],markets=[line],versions={})
            self.assertFalse(c.record_results([game],"2026-01-01T18:00:00Z"))
            line["probabilities"]["codex"]=.8
            self.assertFalse(c.record_results([game],"2026-01-01T19:00:00Z"))
            line["probabilities"]["codex"]=.99
            graded=c.record_results([game],"2026-01-02T01:00:00Z")
            self.assertEqual(graded,[dict(sport="NFL",kind="SPREAD",n=1,brier=[.04,.36,.25])])

    def test_total_and_push(self):
        row = dict(market_type='TOTAL', line=44.5)
        self.assertEqual(c.grade_market(row, (21,24)), 1)
        self.assertEqual(c.grade_market(row, (20,24)), 0)
        self.assertIsNone(c.grade_market(dict(row,line=45), (21,24)))
        self.assertIsNone(c.grade_market(dict(row,market_type='SPREAD',line=3), (21,24)))

    def test_gross_ask_and_no_side(self):
        row = dict(bid=.47,ask=.51,probabilities={'codex':.43},
                   captured='2026-12-18T20:00:00Z',start='2026-12-18T21:00:00Z')
        sample = c.market_sample(row,0)
        self.assertAlmostEqual(sample['cost'],.55)
        self.assertEqual(sample['won'],1)
        self.assertAlmostEqual(sample['market'],.49**2)
        self.assertIsNone(c.market_sample(dict(row,bid=None),0))
        self.assertIsNone(c.market_sample(dict(row,checked='2026-12-18T19:20:00Z'),0))
        self.assertNotIn('cost',c.market_sample(dict(row,probabilities={'codex':.53}),1))
