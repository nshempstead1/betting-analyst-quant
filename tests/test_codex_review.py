import shutil
import subprocess
import unittest

from betting_analyst.dashboard import DASHBOARD_HTML


class CodexReviewTest(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node"), "requires Node")
    def test_review_uses_full_fee_and_actual_quote_time(self):
        start = DASHBOARD_HTML.index("function codexAskGap")
        end = DASHBOARD_HTML.index("function slateToSlip", start)
        subprocess.run(["node", "-e", DASHBOARD_HTML[start:end] + """
const assert = require('node:assert/strict');
const now = Date.now(), PRICE_MODE = 'bid';
const g = {start:new Date(now+3600000).toISOString(), checked:new Date(now).toISOString(),
 markets:[{main:true,market_type:'ML',bid:.45,ask:.5,probabilities:{codex:.53,original:.55,claude:.55}}]};
const fullSlate = {games:[g]};
const p = slateDeskPlays('codex')[0];
assert.equal(p.signal_rank,0);
assert.equal(p.effective_cost,.52);
assert.equal(p.fee_per_contract,.02);
assert.equal(codexReview(p,now),false);
const pass = {...p,raw_model_prob:.54};
assert.ok(codexReview(pass,now));
assert.ok(!codexReview(pass,now+1800000));
assert.ok(!codexReview(pass,now-1));
assert.ok(!codexReview({...pass,live_quote_utc:null},now));
assert.ok(!codexReview({...pass,start_time:g.checked},now));
assert.equal(slateDeskPlays('model')[0].signal_rank,3);
assert.equal(slateDeskPlays('combined')[0].signal_rank,3);
g.markets[0].probabilities.codex=.36;
const opposite = slateDeskPlays('codex')[0];
assert.equal(opposite.side,'NO');
assert.ok(codexReview(opposite,now));
"""], check=True)
