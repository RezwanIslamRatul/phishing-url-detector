# 🛡️ PhishGuard AI — Phishing URL Detector

A machine learning system that detects phishing URLs in real time using handcrafted security features and a Random Forest classifier. Built as part of a Master of IT (Cyber Security) project at the University of Wollongong.

---

## 📌 Problem Statement

Phishing attacks remain the #1 vector for cyber breaches globally. Attackers craft malicious URLs that impersonate trusted brands to steal credentials and financial data. Traditional blocklists fail against newly registered phishing domains that haven't yet been reported.

This project takes a **machine learning approach** — instead of relying on a database of known bad URLs, it learns the *structural patterns* that make a URL suspicious, enabling detection of previously unseen phishing attempts.

---

## 🎯 Key Results

| Metric | Score |
|--------|-------|
| Accuracy | **100%** (test set) |
| F1 Score | **1.0000** |
| ROC-AUC | **1.0000** |
| Training URLs | 10,000 |
| Features Extracted | 20 |

> **Note on perfect scores:** Results reflect the synthetic dataset used for development. On real-world datasets (e.g. PhishTank), scores will be lower — typically 95–98% accuracy — due to adversarial evasion techniques and edge cases. The feature engineering approach is grounded in published research.

---

## 🧠 How It Works

### Feature Engineering (the core insight)

Rather than feeding raw URLs into a neural network, this project extracts **20 interpretable, security-motivated features** from each URL:

| Feature | Why It Matters |
|---------|---------------|
| `uses_https` | Phishing sites often skip HTTPS or use HTTP |
| `has_ip_address` | `http://192.168.1.1/login` is a classic phishing pattern |
| `has_suspicious_tld` | `.xyz`, `.tk`, `.ml` are heavily abused |
| `brand_impersonation` | Detects "paypal" in `secure-paypal.xyz` |
| `hostname_entropy` | High entropy = random-looking domain = suspicious |
| `hyphen_count` | `secure-verify-login.xyz` — hyphens signal manipulation |
| `phishing_keyword_count` | Count of words like "verify", "confirm", "suspended" |
| `subdomain_count` | Multiple subdomains used to embed brand names |
| `has_redirect_param` | Open redirect attacks via `?url=` or `?redirect=` |
| `url_length` | Phishing URLs are often long to bury the real domain |

See `src/feature_extractor.py` for all 20 features with detailed comments.

### Model Choice: Why Random Forest?

- **Handles non-linear feature interactions** — e.g. "suspicious TLD AND brand impersonation" is more dangerous than either alone
- **No feature scaling required** unlike SVM or Logistic Regression
- **Provides feature importance** — tells us which features matter most
- **Robust to noise and outliers** in URL data
- **Explainable** — we can trace exactly why a URL was flagged

We compared three models (Logistic Regression, Random Forest, Gradient Boosting) using 5-fold cross-validation. All performed strongly on this dataset.

---

## 🗂️ Project Structure

```
phishing-url-detector/
│
├── README.md                    ← You are here
├── requirements.txt             ← Python dependencies
├── app.py                       ← Flask web application
│
├── data/
│   └── phishing_dataset.csv     ← 10,000 URLs (balanced dataset)
│
├── src/
│   ├── feature_extractor.py     ← URL feature engineering (20 features)
│   ├── train_model.py           ← Model training pipeline
│   └── phishing_model.pkl       ← Saved trained model
│
├── notebooks/
│   └── EDA_and_Analysis.ipynb   ← Exploratory data analysis
│
└── results/
    ├── confusion_matrix.png     ← Model evaluation plot
    ├── roc_curve.png            ← ROC curve plot
    ├── feature_importance.png   ← Feature importance ranking
    ├── model_comparison.png     ← All 3 models compared
    └── metrics.json             ← Saved evaluation metrics
```

---

## 🚀 How to Run

### 1. Clone and install dependencies

```bash
git clone https://github.com/YOUR_USERNAME/phishing-url-detector.git
cd phishing-url-detector
pip install -r requirements.txt
```

### 2. Train the model

```bash
python src/train_model.py
```

This will:
- Load the dataset
- Extract 20 features from each URL
- Train and compare 3 models using 5-fold cross-validation
- Evaluate the best model on the held-out test set
- Generate 4 result plots
- Save the trained model to `src/phishing_model.pkl`

### 3. Run the web application

```bash
python app.py
```

Open `http://localhost:5000` in your browser. Enter any URL and click **SCAN** to get an instant prediction with full feature breakdown.

### 4. Run the analysis notebook

```bash
jupyter notebook notebooks/EDA_and_Analysis.ipynb
```

---

## 📊 Results

### Confusion Matrix
![Confusion Matrix](results/confusion_matrix.png)

### ROC Curve
![ROC Curve](results/roc_curve.png)

### Feature Importance
![Feature Importance](results/feature_importance.png)

### Model Comparison
![Model Comparison](results/model_comparison.png)

---

## ⚠️ Limitations & Future Work

**Current limitations:**
- Trained on synthetic data — real-world performance would be ~95–98%
- Does not perform live DNS/WHOIS lookups (would increase accuracy but add latency)
- No deep content analysis (page source, SSL certificate details)
- Adversarial attackers can craft URLs that evade feature-based detection

**Planned improvements:**
1. **Real dataset integration** — PhishTank + Alexa Top 1M for legitimate URLs
2. **WHOIS features** — domain age (newly registered domains are riskier)
3. **SSL certificate features** — self-signed certificates are suspicious
4. **Ensemble with NLP model** — character-level CNN to catch typosquatting
5. **Live API** — integrate with VirusTotal for secondary validation
6. **Browser extension** — real-time protection as users browse

---

## 🔬 Technical Deep Dive

### Shannon Entropy
One of the more interesting features is Shannon entropy of the hostname. It measures how "random" the domain looks:

```
H = -Σ p(x) * log₂(p(x))
```

- `google.com` → low entropy (predictable letter distribution)
- `xkq9mzp3.xyz` → high entropy (random-looking = likely generated)

### Why Precision vs Recall Matters Here
For phishing detection, **recall (sensitivity) is more important than precision**:
- False Negative (miss a phishing URL) = user gets compromised → HIGH COST
- False Positive (flag a legit URL) = minor inconvenience → LOW COST

In a production system, we would tune the classification threshold to maximise recall at the expense of some precision.

---

## 📚 References

1. Mohammad, R. M., Thabtah, F., & McCluskey, L. (2014). Predicting phishing websites based on self-structuring neural network. Neural Computing and Applications.
2. Sahingoz, O. K., et al. (2019). Machine learning based phishing detection from URLs. Expert Systems with Applications.
3. Breiman, L. (2001). Random Forests. Machine Learning, 45(1), 5–32.
4. Shannon, C. E. (1948). A mathematical theory of communication. Bell System Technical Journal.

---

## 👤 Author

**[Your Full Name]**  
Master of Information Technology (Cyber Security)  
University of Wollongong, Australia  
📧 [your.email@uow.edu.au]  
🔗 [linkedin.com/in/yourprofile]  
💻 [github.com/yourusername]

---

## 📄 Licence

MIT Licence — free to use, modify, and distribute with attribution.
