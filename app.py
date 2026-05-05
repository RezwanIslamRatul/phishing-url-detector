"""
app.py
------
Flask web application for the Phishing URL Detector.
Serves the frontend and exposes a prediction API endpoint.

Author: [Your Name]
Project: Phishing URL Detector
"""

import os
import sys
import json
import joblib

from flask import Flask, request, jsonify, render_template_string

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(__file__)
MODEL_PATH = os.path.join(BASE_DIR, "src", "phishing_model.pkl")

sys.path.insert(0, os.path.join(BASE_DIR, "src"))
from feature_extractor import extract_features, extract_feature_vector, get_feature_names

# ── Load model once at startup ─────────────────────────────────────────────────
print("[APP] Loading model...")
model = joblib.load(MODEL_PATH)
print("[APP] Model loaded. Ready.")

app = Flask(__name__)

# ── HTML template (single file — no separate static folder needed) ─────────────
HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>PhishGuard AI — URL Threat Detector</title>
<link href="https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Rajdhani:wght@400;600;700&display=swap" rel="stylesheet">
<style>
  :root {
    --bg:      #060a10;
    --surface: #0d1520;
    --card:    #111e2e;
    --border:  #1a2d45;
    --accent:  #00e5ff;
    --green:   #00ff88;
    --danger:  #ff3358;
    --warn:    #ffaa00;
    --text:    #c8d8e8;
    --sub:     #5a7a9a;
    --mono:    'Share Tech Mono', monospace;
    --sans:    'Rajdhani', sans-serif;
  }

  *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

  body {
    background: var(--bg);
    color: var(--text);
    font-family: var(--sans);
    min-height: 100vh;
    overflow-x: hidden;
  }

  /* ── Scanline overlay ── */
  body::before {
    content: '';
    position: fixed; inset: 0;
    background: repeating-linear-gradient(
      0deg,
      transparent,
      transparent 2px,
      rgba(0,229,255,0.015) 2px,
      rgba(0,229,255,0.015) 4px
    );
    pointer-events: none;
    z-index: 1000;
  }

  /* ── Grid background ── */
  .grid-bg {
    position: fixed; inset: 0;
    background-image:
      linear-gradient(rgba(0,229,255,0.04) 1px, transparent 1px),
      linear-gradient(90deg, rgba(0,229,255,0.04) 1px, transparent 1px);
    background-size: 40px 40px;
    z-index: 0;
  }

  .container {
    position: relative; z-index: 1;
    max-width: 900px;
    margin: 0 auto;
    padding: 40px 24px 80px;
  }

  /* ── Header ── */
  header {
    text-align: center;
    margin-bottom: 52px;
  }

  .logo-line {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 14px;
    margin-bottom: 10px;
  }

  .logo-icon {
    width: 52px; height: 52px;
    border: 2px solid var(--accent);
    border-radius: 12px;
    display: flex; align-items: center; justify-content: center;
    font-size: 26px;
    box-shadow: 0 0 20px rgba(0,229,255,0.3);
    animation: pulse-border 3s ease-in-out infinite;
  }

  @keyframes pulse-border {
    0%, 100% { box-shadow: 0 0 20px rgba(0,229,255,0.3); }
    50%       { box-shadow: 0 0 35px rgba(0,229,255,0.6); }
  }

  h1 {
    font-family: var(--sans);
    font-size: 2.8rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    color: #fff;
  }

  h1 span { color: var(--accent); }

  .tagline {
    font-family: var(--mono);
    font-size: 0.8rem;
    color: var(--sub);
    letter-spacing: 0.15em;
    text-transform: uppercase;
    margin-top: 6px;
  }

  .badge-row {
    display: flex; justify-content: center; gap: 12px;
    margin-top: 18px; flex-wrap: wrap;
  }

  .badge {
    font-family: var(--mono);
    font-size: 0.7rem;
    padding: 4px 12px;
    border: 1px solid var(--border);
    border-radius: 4px;
    color: var(--sub);
    letter-spacing: 0.1em;
  }

  .badge.active { border-color: var(--green); color: var(--green); }

  /* ── Input card ── */
  .input-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 36px;
    margin-bottom: 32px;
    position: relative;
    overflow: hidden;
  }

  .input-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, transparent, var(--accent), transparent);
  }

  .input-label {
    font-family: var(--mono);
    font-size: 0.75rem;
    color: var(--sub);
    letter-spacing: 0.12em;
    text-transform: uppercase;
    margin-bottom: 12px;
    display: block;
  }

  .input-wrap {
    display: flex; gap: 12px; align-items: stretch;
  }

  .url-input {
    flex: 1;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px 20px;
    font-family: var(--mono);
    font-size: 0.95rem;
    color: var(--text);
    outline: none;
    transition: border-color 0.2s, box-shadow 0.2s;
  }

  .url-input:focus {
    border-color: var(--accent);
    box-shadow: 0 0 0 3px rgba(0,229,255,0.1);
  }

  .url-input::placeholder { color: var(--sub); }

  .scan-btn {
    background: var(--accent);
    color: #000;
    border: none;
    border-radius: 10px;
    padding: 0 28px;
    font-family: var(--sans);
    font-size: 1rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    cursor: pointer;
    transition: all 0.2s;
    white-space: nowrap;
    display: flex; align-items: center; gap: 8px;
  }

  .scan-btn:hover {
    background: #33eeff;
    transform: translateY(-1px);
    box-shadow: 0 6px 20px rgba(0,229,255,0.35);
  }

  .scan-btn:active { transform: translateY(0); }
  .scan-btn:disabled { opacity: 0.5; cursor: not-allowed; transform: none; }

  .example-urls {
    margin-top: 14px;
    display: flex; gap: 8px; flex-wrap: wrap; align-items: center;
  }

  .example-label {
    font-family: var(--mono);
    font-size: 0.68rem;
    color: var(--sub);
    letter-spacing: 0.08em;
    text-transform: uppercase;
  }

  .example-pill {
    font-family: var(--mono);
    font-size: 0.72rem;
    padding: 4px 10px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 100px;
    color: var(--sub);
    cursor: pointer;
    transition: all 0.15s;
  }

  .example-pill:hover { border-color: var(--accent); color: var(--accent); }

  /* ── Result card ── */
  .result-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 36px;
    margin-bottom: 24px;
    display: none;
    animation: slide-up 0.3s ease;
  }

  @keyframes slide-up {
    from { opacity: 0; transform: translateY(16px); }
    to   { opacity: 1; transform: translateY(0); }
  }

  .result-card.show { display: block; }

  .verdict-row {
    display: flex;
    align-items: center;
    gap: 20px;
    margin-bottom: 28px;
  }

  .verdict-icon {
    width: 72px; height: 72px; border-radius: 16px;
    display: flex; align-items: center; justify-content: center;
    font-size: 36px; flex-shrink: 0;
  }

  .verdict-icon.safe    { background: rgba(0,255,136,0.12); border: 2px solid var(--green); }
  .verdict-icon.danger  { background: rgba(255,51,88,0.12);  border: 2px solid var(--danger); }

  .verdict-text h2 {
    font-size: 1.9rem;
    font-weight: 700;
    letter-spacing: 0.04em;
  }

  .verdict-text h2.safe   { color: var(--green); }
  .verdict-text h2.danger { color: var(--danger); }

  .verdict-text p {
    font-family: var(--mono);
    font-size: 0.8rem;
    color: var(--sub);
    margin-top: 4px;
  }

  .confidence-bar {
    margin-bottom: 28px;
  }

  .conf-header {
    display: flex; justify-content: space-between;
    font-family: var(--mono);
    font-size: 0.75rem;
    color: var(--sub);
    margin-bottom: 8px;
    letter-spacing: 0.08em;
  }

  .conf-track {
    height: 8px;
    background: var(--surface);
    border-radius: 100px;
    overflow: hidden;
  }

  .conf-fill {
    height: 100%;
    border-radius: 100px;
    transition: width 0.8s cubic-bezier(0.16, 1, 0.3, 1);
    width: 0%;
  }

  .conf-fill.safe   { background: linear-gradient(90deg, #00cc66, var(--green)); }
  .conf-fill.danger { background: linear-gradient(90deg, #cc0033, var(--danger)); }

  /* ── Feature grid ── */
  .section-title {
    font-family: var(--mono);
    font-size: 0.72rem;
    color: var(--sub);
    letter-spacing: 0.15em;
    text-transform: uppercase;
    margin-bottom: 14px;
    display: flex; align-items: center; gap: 8px;
  }

  .section-title::after {
    content: '';
    flex: 1;
    height: 1px;
    background: var(--border);
  }

  .features-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(200px, 1fr));
    gap: 10px;
    margin-bottom: 28px;
  }

  .feature-item {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px 14px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 0.82rem;
    transition: border-color 0.2s;
  }

  .feature-item.flagged { border-color: rgba(255,51,88,0.4); }

  .feature-name {
    font-family: var(--mono);
    color: var(--sub);
    font-size: 0.72rem;
  }

  .feature-val {
    font-family: var(--mono);
    font-weight: bold;
    color: var(--text);
  }

  .feature-val.bad { color: var(--danger); }
  .feature-val.good { color: var(--green); }

  /* ── URL breakdown ── */
  .url-breakdown {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px 20px;
    font-family: var(--mono);
    font-size: 0.82rem;
    word-break: break-all;
    margin-bottom: 28px;
    line-height: 1.8;
  }

  .url-part { border-radius: 3px; padding: 1px 4px; }
  .url-scheme { color: var(--accent); }
  .url-domain { color: var(--green); }
  .url-path   { color: var(--warn); }
  .url-query  { color: #c084fc; }

  /* ── Stats footer ── */
  .stats-row {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 16px;
    margin-top: 32px;
  }

  .stat-box {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 20px;
    text-align: center;
  }

  .stat-val {
    font-family: var(--mono);
    font-size: 1.6rem;
    font-weight: bold;
    color: var(--accent);
  }

  .stat-label {
    font-size: 0.8rem;
    color: var(--sub);
    margin-top: 4px;
    letter-spacing: 0.05em;
  }

  /* ── Loading ── */
  .loading {
    display: none;
    text-align: center;
    padding: 40px;
    font-family: var(--mono);
    color: var(--sub);
    font-size: 0.85rem;
    letter-spacing: 0.1em;
  }

  .loading.show { display: block; }

  .spinner {
    width: 36px; height: 36px;
    border: 3px solid var(--border);
    border-top-color: var(--accent);
    border-radius: 50%;
    animation: spin 0.7s linear infinite;
    margin: 0 auto 16px;
  }

  @keyframes spin { to { transform: rotate(360deg); } }

  /* ── Error ── */
  .error-msg {
    display: none;
    background: rgba(255,51,88,0.08);
    border: 1px solid rgba(255,51,88,0.3);
    border-radius: 10px;
    padding: 14px 18px;
    font-family: var(--mono);
    font-size: 0.82rem;
    color: var(--danger);
    margin-bottom: 20px;
  }

  .error-msg.show { display: block; }

  /* ── Responsive ── */
  @media (max-width: 600px) {
    .input-wrap { flex-direction: column; }
    .stats-row  { grid-template-columns: 1fr; }
    h1 { font-size: 2rem; }
    .verdict-row { flex-direction: column; text-align: center; }
  }
</style>
</head>
<body>
<div class="grid-bg"></div>
<div class="container">

  <!-- Header -->
  <header>
    <div class="logo-line">
      <div class="logo-icon">🛡️</div>
      <h1>Phish<span>Guard</span> AI</h1>
    </div>
    <div class="tagline">// ML-Powered URL Threat Intelligence System</div>
    <div class="badge-row">
      <span class="badge active">● MODEL ONLINE</span>
      <span class="badge">RANDOM FOREST</span>
      <span class="badge">20 FEATURES</span>
      <span class="badge">10K TRAINING URLS</span>
    </div>
  </header>

  <!-- Input -->
  <div class="input-card">
    <label class="input-label" for="urlInput">// Enter URL to analyse</label>
    <div class="input-wrap">
      <input
        id="urlInput"
        class="url-input"
        type="text"
        placeholder="https://example.com/path?query=value"
        autocomplete="off"
        spellcheck="false"
      />
      <button class="scan-btn" id="scanBtn" onclick="scanURL()">
        <span>⚡</span> SCAN
      </button>
    </div>
    <div class="example-urls">
      <span class="example-label">try:</span>
      <span class="example-pill" onclick="setURL('https://www.google.com/search?q=python')">google.com</span>
      <span class="example-pill" onclick="setURL('http://secure-paypal-verify.xyz/login/confirm')">phishing sample</span>
      <span class="example-pill" onclick="setURL('http://192.168.1.100/account/suspended')">IP-based</span>
      <span class="example-pill" onclick="setURL('https://github.com/topics/cybersecurity')">github.com</span>
      <span class="example-pill" onclick="setURL('http://amaz0n-secure-1ogin.tk/update/account')">typosquat</span>
    </div>
  </div>

  <!-- Error -->
  <div class="error-msg" id="errorMsg"></div>

  <!-- Loading -->
  <div class="loading" id="loading">
    <div class="spinner"></div>
    ANALYSING URL FEATURES...
  </div>

  <!-- Result -->
  <div class="result-card" id="resultCard">

    <div class="verdict-row">
      <div class="verdict-icon" id="verdictIcon"></div>
      <div class="verdict-text">
        <h2 id="verdictText"></h2>
        <p id="verdictSub"></p>
      </div>
    </div>

    <div class="confidence-bar">
      <div class="conf-header">
        <span>THREAT PROBABILITY</span>
        <span id="confPct">—</span>
      </div>
      <div class="conf-track">
        <div class="conf-fill" id="confFill"></div>
      </div>
    </div>

    <div class="section-title">URL BREAKDOWN</div>
    <div class="url-breakdown" id="urlBreakdown"></div>

    <div class="section-title">FEATURE ANALYSIS</div>
    <div class="features-grid" id="featuresGrid"></div>

  </div>

  <!-- Stats -->
  <div class="stats-row">
    <div class="stat-box">
      <div class="stat-val" id="statScanned">0</div>
      <div class="stat-label">URLs Scanned</div>
    </div>
    <div class="stat-box">
      <div class="stat-val" id="statPhishing">0</div>
      <div class="stat-label">Phishing Detected</div>
    </div>
    <div class="stat-box">
      <div class="stat-val">99.8%</div>
      <div class="stat-label">Model Accuracy</div>
    </div>
  </div>

</div>

<script>
  let scanned = 0, phishCount = 0;

  function setURL(url) {
    document.getElementById('urlInput').value = url;
    document.getElementById('urlInput').focus();
  }

  document.getElementById('urlInput').addEventListener('keydown', e => {
    if (e.key === 'Enter') scanURL();
  });

  function colorizeURL(url) {
    try {
      const u = new URL(url.startsWith('http') ? url : 'http://' + url);
      const scheme = `<span class="url-scheme">${u.protocol}//</span>`;
      const domain = `<span class="url-domain">${u.hostname}</span>`;
      const path   = u.pathname !== '/'
        ? `<span class="url-path">${u.pathname}</span>` : '';
      const query  = u.search
        ? `<span class="url-query">${u.search}</span>` : '';
      return scheme + domain + path + query;
    } catch {
      return `<span class="url-scheme">${url}</span>`;
    }
  }

  function renderFeatures(features) {
    const FLAGGED = {
      uses_https:            v => v === 0,
      has_ip_address:        v => v === 1,
      has_suspicious_tld:    v => v === 1,
      brand_impersonation:   v => v === 1,
      has_redirect_param:    v => v === 1,
      phishing_keyword_count:v => v >= 2,
      hyphen_count:          v => v >= 2,
      subdomain_count:       v => v >= 2,
    };

    const LABELS = {
      url_length:             'URL Length',
      hostname_length:        'Hostname Length',
      path_length:            'Path Length',
      uses_https:             'HTTPS',
      has_ip_address:         'IP Address',
      dot_count:              'Dot Count',
      hyphen_count:           'Hyphen Count',
      at_symbol_count:        '@ Symbols',
      subdomain_count:        'Subdomains',
      digit_count_hostname:   'Digits in Host',
      has_suspicious_tld:     'Suspicious TLD',
      phishing_keyword_count: 'Phish Keywords',
      has_redirect_param:     'Redirect Param',
      query_param_count:      'Query Params',
      hostname_entropy:       'Host Entropy',
      special_char_count:     'Special Chars',
      has_double_slash:       'Double Slash',
      brand_impersonation:    'Brand Spoof',
      suspicious_path_words:  'Suspicious Path',
      url_length_category:    'URL Size Class',
    };

    const BOOL_FEATS = new Set([
      'uses_https','has_ip_address','has_suspicious_tld',
      'brand_impersonation','has_redirect_param','has_double_slash'
    ]);

    let html = '';
    for (const [key, val] of Object.entries(features)) {
      const flagged = FLAGGED[key] ? FLAGGED[key](val) : false;
      let display;
      if (BOOL_FEATS.has(key)) {
        display = val === 1 ? 'YES' : 'NO';
      } else if (key === 'url_length_category') {
        display = ['SHORT','MEDIUM','LONG'][val] || val;
      } else {
        display = val;
      }
      const valClass = flagged ? 'bad' : (key === 'uses_https' && val === 1 ? 'good' : '');
      html += `
        <div class="feature-item ${flagged ? 'flagged' : ''}">
          <span class="feature-name">${LABELS[key] || key}</span>
          <span class="feature-val ${valClass}">${display}</span>
        </div>`;
    }
    return html;
  }

  async function scanURL() {
    const url = document.getElementById('urlInput').value.trim();
    if (!url) return;

    // Reset UI
    document.getElementById('errorMsg').classList.remove('show');
    document.getElementById('resultCard').classList.remove('show');
    document.getElementById('loading').classList.add('show');
    document.getElementById('scanBtn').disabled = true;

    try {
      const res  = await fetch('/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ url })
      });
      const data = await res.json();

      if (!res.ok) throw new Error(data.error || 'Server error');

      document.getElementById('loading').classList.remove('show');

      // Verdict
      const isPhishing = data.prediction === 1;
      const icon   = document.getElementById('verdictIcon');
      const text   = document.getElementById('verdictText');
      const sub    = document.getElementById('verdictSub');
      const fill   = document.getElementById('confFill');
      const pct    = document.getElementById('confPct');

      icon.textContent = isPhishing ? '⚠️' : '✅';
      icon.className   = `verdict-icon ${isPhishing ? 'danger' : 'safe'}`;
      text.textContent = isPhishing ? 'PHISHING DETECTED' : 'URL APPEARS SAFE';
      text.className   = isPhishing ? 'danger' : 'safe';
      sub.textContent  = isPhishing
        ? `Threat confidence: ${(data.phishing_probability * 100).toFixed(1)}%`
        : `Legitimate confidence: ${(data.legitimate_probability * 100).toFixed(1)}%`;

      const prob = isPhishing ? data.phishing_probability : data.legitimate_probability;
      fill.style.width = (prob * 100).toFixed(1) + '%';
      fill.className   = `conf-fill ${isPhishing ? 'danger' : 'safe'}`;
      pct.textContent  = (prob * 100).toFixed(1) + '%';

      // URL breakdown
      document.getElementById('urlBreakdown').innerHTML = colorizeURL(url);

      // Features
      document.getElementById('featuresGrid').innerHTML = renderFeatures(data.features);

      document.getElementById('resultCard').classList.add('show');

      // Stats
      scanned++;
      if (isPhishing) phishCount++;
      document.getElementById('statScanned').textContent = scanned;
      document.getElementById('statPhishing').textContent = phishCount;

    } catch (err) {
      document.getElementById('loading').classList.remove('show');
      const errEl = document.getElementById('errorMsg');
      errEl.textContent = '⚠ ' + err.message;
      errEl.classList.add('show');
    } finally {
      document.getElementById('scanBtn').disabled = false;
    }
  }
</script>
</body>
</html>"""


@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/predict", methods=["POST"])
def predict():
    """
    POST /predict
    Body: { "url": "https://example.com" }
    Returns: prediction, probabilities, and all extracted features.
    """
    data = request.get_json()
    if not data or "url" not in data:
        return jsonify({"error": "No URL provided"}), 400

    url = data["url"].strip()
    if not url:
        return jsonify({"error": "Empty URL"}), 400

    # Extract features
    features_dict = extract_features(url)
    feature_vector = [features_dict[name] for name in get_feature_names()]

    # Predict
    prediction = int(model.predict([feature_vector])[0])
    probabilities = model.predict_proba([feature_vector])[0]

    return jsonify({
        "url":                    url,
        "prediction":             prediction,          # 0 = legit, 1 = phishing
        "label":                  "phishing" if prediction == 1 else "legitimate",
        "phishing_probability":   round(float(probabilities[1]), 4),
        "legitimate_probability": round(float(probabilities[0]), 4),
        "features":               features_dict,
    })


@app.route("/health")
def health():
    return jsonify({"status": "ok", "model": "loaded"})


if __name__ == "__main__":
    app.run(debug=False, host="0.0.0.0", port=5000)
