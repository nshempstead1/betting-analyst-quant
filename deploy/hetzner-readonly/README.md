# 24/7 US Hetzner Setup Guide (Read-Only Dashboard + Live Polymarket US Account)

Run this setup **directly via SSH on your own US-region Hetzner server** (Ashburn, VA or Hillsboro, OR) so your Polymarket US dashboard stays online 24/7 even when your laptop is off or broken.

## Safety & Architecture
- **Your API keys stay exclusively on your US Hetzner server** in `/etc/polymarket-quant-account.env` (`chmod 600`, outside git). Never commit keys to GitHub or paste them into chat/cloud agents.
- **Strictly read-only processes:**
  1. `polymarket-quant-daemon.service` runs `daemon_24x7.py` (public Polymarket US scans, Pinnacle consensus, CLV capture, morning grading; auto-pauses during Thursday 6–8 AM ET Polymarket US maintenance). Needs **no** Polymarket keys.
  2. `polymarket-quant-dashboard.service` runs `dashboard.py --host 127.0.0.1 --port 8787 --with-account`. It uses your server-local keys **only** for read endpoints (`account.balances`, `portfolio.positions`, `orders.list`) and contains **zero order-placing code**.
- **Never exposed raw to the public internet:** Binds strictly to `127.0.0.1:8787`. Access it privately from your phone via **Tailscale** (recommended) or HTTPS + Basic Auth.
- **No trading bot is installed or scheduled.** You review edges on the dashboard and decide whether to place any trade yourself.

---

## Step 1: Clone & Install on Your US Hetzner Server
```bash
sudo mkdir -p /opt/betting-analyst-quant
sudo chown "$USER:$USER" /opt/betting-analyst-quant
git clone https://github.com/nshempstead1/betting-analyst-quant.git /opt/betting-analyst-quant
cd /opt/betting-analyst-quant

python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -e .
```

## Step 2: Create Your Private Server-Only Account Key File (`chmod 600`)
Create `/etc/polymarket-quant-account.env` directly on the server (replace with your keys from https://polymarket.us/developer):
```bash
sudo tee /etc/polymarket-quant-account.env >/dev/null <<'EOF'
POLYMARKET_KEY_ID=your-key-id-here
POLYMARKET_SECRET_KEY=your-secret-key-here
EOF
sudo chown "$USER:$USER" /etc/polymarket-quant-account.env
sudo chmod 600 /etc/polymarket-quant-account.env
```

*(Optional — for Pinnacle sharp odds consensus via The Odds API):*
```bash
sudo tee /etc/polymarket-quant-odds.env >/dev/null <<'EOF'
THE_ODDS_API_KEY=your-odds-api-key-here
EOF
sudo chown "$USER:$USER" /etc/polymarket-quant-odds.env
sudo chmod 600 /etc/polymarket-quant-odds.env
```

## Step 3: Install & Enable the Two Read-Only Services
If your Linux username is not `ubuntu`, update `User=` in both `.service` files first:
```bash
sed "s/^User=ubuntu$/User=$USER/" deploy/hetzner-readonly/polymarket-quant-daemon.service | sudo tee /etc/systemd/system/polymarket-quant-daemon.service >/dev/null
sed "s/^User=ubuntu$/User=$USER/" deploy/hetzner-readonly/polymarket-quant-dashboard.service | sudo tee /etc/systemd/system/polymarket-quant-dashboard.service >/dev/null

sudo systemctl daemon-reload
sudo systemctl enable --now polymarket-quant-daemon polymarket-quant-dashboard
sudo systemctl status polymarket-quant-daemon polymarket-quant-dashboard --no-pager
```

Verify locally on the server that the dashboard is responding (without printing keys):
```bash
curl -s http://127.0.0.1:8787/api/overview | python3 -c "import sys,json; d=json.load(sys.stdin); print('connected:', (d.get('account') or {}).get('connected'), 'buying_power:', (d.get('account') or {}).get('buying_power'), 'plays:', len(d.get('best_value_bets', [])))"
```

## Step 4: Access Privately From Your Phone 24/7

### Option A (Recommended — Zero Open Ports): Tailscale
Install Tailscale on your Hetzner server and your phone, then expose `127.0.0.1:8787` **only inside your private Tailnet** with automatic HTTPS:
```bash
curl -fsSL https://tailscale.com/install.sh | sh
sudo tailscale up
sudo tailscale serve --bg http://127.0.0.1:8787
```
Tailscale prints a private `https://<your-server>.<your-tailnet>.ts.net` URL that only your signed-in devices can reach.

### Option B: Caddy Reverse Proxy (HTTPS + Basic Auth)
If you prefer a domain name instead of Tailscale, put Caddy in front of `127.0.0.1:8787` with `basic_auth` (never expose port `8787` directly in UFW/firewall):
```caddy
edge.yourdomain.com {
    basic_auth {
        nick <paste-output-of-caddy-hash-password>
    }
    reverse_proxy 127.0.0.1:8787
}
```

## Updating Later
```bash
cd /opt/betting-analyst-quant
git pull
.venv/bin/pip install -e .
sudo systemctl restart polymarket-quant-daemon polymarket-quant-dashboard
```
