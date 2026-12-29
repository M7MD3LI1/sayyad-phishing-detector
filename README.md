# Sayyad — Phishing URL Detector

أنا محمد علي، وده مشروع «صيّاد»: أداة لكشف روابط التصيّد (phishing) من نص
الرابط نفسه فقط، من غير ما تفتح الصفحة ولا تعمل أي اتصال بالشبكة. الفكرة إن
روابط التصيّد بتفضح نفسها غالبًا من شكلها: عنوان IP بدل اسم نطاق، علامة @
بتخفي الوجهة الحقيقية، اسم بنك أو شركة مشهورة محطوط في نطاق فرعي، كلمات زي
verify وsecure-login مكدّسة، أو نطاق شكله عشوائي. «صيّاد» بيحوّل الرابط
لـ36 خاصية رقمية (طول الرابط، عدد النطاقات الفرعية، الإنتروبيا، وجود كلمات
مشبوهة، وغيرها) وبيمررها على نموذج Random Forest اتدرّب على بيانات حقيقية
من مستودع UCI، ويرجع لك الحكم مع نسبة الاحتمال وأسباب مفهومة بلغة بسيطة —
مش مجرد رقم. تقدر تستخدمه من سطر الأوامر أو كواجهة HTTP، ولو النموذج لسه
ما اتدرّبش، فيه وضع احتياطي بقواعد واضحة ومُعلَّم صراحة إنه مش النموذج.

A phishing URL detector that works from the URL text alone — no page
fetching, no DNS, no network calls at prediction time. A random forest
trained on a real, public dataset extracts 36 lexical features, and every
verdict comes with human-readable reasons, not just a probability.

## Features

- **36 lexical features** extracted from the raw URL string: length of
  URL/host/path/query, dot/hyphen/digit counts, subdomain count, IP
  host, `@` trick, HTTPS, suspicious TLD, path segments, query
  parameters, special-character ratio, Shannon entropy of host and URL,
  longest token, port, punycode, login/urgency keyword counts, brand
  names in host/path, double slashes, percent-encoding, vowel ratio.
- **Random forest classifier** (200 trees) with a **logistic
  regression baseline** for comparison, evaluated on a stratified
  held-out test split. Real numbers in [metrics.json](metrics.json).
- **Explanations**: every prediction lists the concrete red flags found
  (or states that none were found).
- **HTTP API** on the standard library only (`http.server`): `POST
  /predict`, `GET /health`, plus a small browser form at `GET /`.
- **CLI**: `python -m sayyad check <url>`, `serve`, `train`.
- **Rules-only fallback**: before training, predictions use a
  transparent weighted heuristic and are labelled `"mode":
  "rules-only"` with a warning. `--require-model` turns that off and
  fails loudly instead.

## Dataset

[PhiUSIIL Phishing URL Dataset](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset),
UCI Machine Learning Repository (id 967), donated 2024 by Arvind Prasad
and Shalini Chandra, licensed **CC BY 4.0**. It contains 235,795 URLs
(134,850 legitimate, 100,945 phishing); label 1 = legitimate, 0 =
phishing in the source file.

The training script downloads the dataset at runtime into `data/`
(gitignored) — the dataset itself is not redistributed in this repo.
Only the `URL` and `label` columns are used. The dataset also ships
page-content features (title match, favicon, iframes, ...), but those
cannot be computed for a URL someone pastes in without fetching the
page — which is exactly what you should not do with a suspicious link —
so using them would create train/serve skew. Lexical features keep
training and serving identical.

Citation: Prasad, A. & Chandra, S. (2024). PhiUSIIL Phishing URL
(Website) [Dataset]. UCI Machine Learning Repository.
https://doi.org/10.1016/j.cose.2023.103545

## Results

Held-out test split: 20%, stratified, seed 42, after de-duplicating
URLs (235,370 rows: 188,296 train / 47,074 test).
Positive class = phishing. Full record, including confusion matrices
and feature importances, in [metrics.json](metrics.json); chart in
[docs/feature_importance.svg](docs/feature_importance.svg).

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Random forest (200 trees) | 0.8386 | 0.9257 | 0.6765 | 0.7817 | 0.8592 |
| Logistic regression (baseline) | 0.8087 | 0.8905 | 0.6296 | 0.7377 | 0.811 |

These numbers are deliberately not the ~99.6% an all-features model
gets on this dataset — see "Dataset artifacts" under Design decisions
for why that figure is meaningless. They measure performance on this
dataset's distribution, not on the live web.

## Architecture

```
URL ──> sayyad/features.py   36 lexical features (pure string work)
            │
            ├──> sayyad/model.py    random forest probability
            │         (or rules-only fallback if untrained)
            └──> sayyad/explain.py  human-readable reasons
                        │
              verdict + probability + reasons
                        │
        ┌───────────────┴───────────────┐
   sayyad/cli.py                  sayyad/api.py
   python -m sayyad check         POST /predict (stdlib http.server)

scripts/train.py downloads PhiUSIIL to data/, trains, writes
artifacts/model.pkl (gitignored) + metrics.json + importance chart.
```

## Design decisions

- **Lexical-only features** for train/serve consistency and safety:
  checking a link must never require visiting it.
- **Dataset artifacts excluded from the model.** Inspecting PhiUSIIL
  showed every legitimate URL is an `https://www.<domain>` homepage
  with no path, while phishing URLs were collected in full. Scheme,
  `www.`, path and query features therefore encode how the dataset was
  collected, not what phishing looks like: a model using all features
  scored 0.9964 accuracy on the held-out split yet flagged
  `https://github.com/login` and `https://example.com/about` as
  phishing with near-certainty. The shipped model instead uses 17
  host features computed on the canonical host (`www.` stripped, path
  ignored), which drops headline accuracy to the honest numbers below
  and behaves sensibly on real deep links. Artifact rates per class
  are recorded in `metrics.json` (`dataset_artifacts`). The full
  feature set is still used for explanations and the rules fallback,
  where path/keyword signals are transparent heuristics.
- **Random forest over a single linear model**: the signals interact
  (a long URL is fine, a long URL with an IP host and login keywords is
  not). The logistic baseline is kept in the metrics to show what the
  extra complexity buys.
- **Explanations are rule-based on the same features**, so they always
  describe the actual input, and they stay useful in rules-only mode.
- **Verdict bands**, not just a binary label: `legitimate` (< 0.40),
  `suspicious` (0.40–0.70), `phishing` (≥ 0.70). The middle band is
  where a human should look before clicking.
- **Model artifact is not committed.** It is a binary pickle; training
  is one command and the committed `metrics.json` records the run.
  The API says clearly when it is serving the rules-only fallback.
- **No web framework.** The API is ~100 lines of `http.server`, which
  keeps the dependency list to the ML stack only.

## Setup and usage

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Train (downloads ~15 MB dataset zip from UCI, trains, writes metrics)
python scripts/train.py        # or: python -m sayyad train

# Check a URL
python -m sayyad check "http://203.0.113.45/login/verify-account"
python -m sayyad check "https://www.wikipedia.org/wiki/Phishing" --json

# Serve the API
python -m sayyad serve --port 8000
curl -s -X POST localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"url": "https://paypal.secure-login-verify.example.xyz/signin"}'
```

Example URLs (legitimate-looking and phishing-looking) are in
[examples/urls.txt](examples/urls.txt).

### API

`POST /predict` with `{"url": "..."}` returns:

```json
{
  "url": "http://203.0.113.45/login/verify-account",
  "verdict": "phishing",
  "probability": 0.9993,
  "mode": "model",
  "reasons": ["The host is a raw IP address instead of a domain name, ..."],
  "features": {"url_length": 40, "has_ip_host": 1, "...": "..."}
}
```

`GET /health` returns `{"status": "ok", "mode": "model" | "rules-only"}`.
Missing/invalid input is a 400 with an `error` field.

## Testing

```bash
python -m unittest discover -s tests -v
```

18 tests: feature extraction cases (IP host, `@` trick, stacked
subdomains, brand-in-subdomain vs the brand's own domain, punycode,
ports, missing scheme), explanation generation, prediction plumbing
with a tiny stand-in model, and the HTTP API end to end (health,
predict, 400 handling). Tests need no dataset and no trained model.

## Limitations

- **Host-only model**: because of the collection artifacts described
  above, the model judges the host, not the full URL. A phishing page
  hosted on a compromised legitimate domain will look clean to the
  model (the explanations/rules may still flag path keywords).
  Conversely, legitimate hosts with digits, hyphens or unusual TLDs
  can score as suspicious.
- **Dataset bias remains**: legitimate hosts in PhiUSIIL are established
  sites and phishing hosts are mostly throwaway domains, so live-traffic
  accuracy will differ from the held-out numbers.
- Lexical features cannot see page content, certificates, domain age
  or reputation; a clean-looking URL can still be malicious. Treat the
  verdict as one signal, not a guarantee.
- Brand/keyword lists are hand-maintained and English-centric.
- The rules-only fallback weights are hand-chosen, not fitted; it is a
  demo aid, clearly labelled, not a substitute for the model.

## Author

Muhammad Ali. MIT licensed — see [LICENSE](LICENSE).
