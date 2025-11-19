# app.py
from flask import Flask, request, jsonify, render_template
import joblib, re
from pathlib import Path

ROOT = Path(__file__).parent
MODEL_PATH = ROOT / 'model_improved.joblib'
if not MODEL_PATH.exists():
    MODEL_PATH = ROOT / 'model.joblib'
if not MODEL_PATH.exists():
    raise FileNotFoundError("No model found. Train and save model_improved.joblib or model.joblib")

# Load model pipeline
model = joblib.load(MODEL_PATH)

app = Flask(__name__, template_folder='templates', static_folder='static')

def clean_text(s: str) -> str:
    s = str(s).lower()
    s = re.sub(r"http\S+", "url", s)
    s = re.sub(r"\d+", "number", s)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

# small rule-based override list for obvious demo spam (helps catch short marketing lines)
SPAM_HINTS = {
    "win", "won", "prize", "free", "claim", "offer", "congratulations", "congrats",
    "call", "click", "voucher", "reward", "iphone", "iphone17", "iphone17pro", "iphone17pro",
    "lottery", "lucky", "cash", "instant", "exclusive", "gift"
}

def keyword_override(text: str):
    t = text.lower()
    # check whole words and also joined words like iphone17pro
    for k in SPAM_HINTS:
        if k in t:
            return True
    return False

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json or request.form
    text = data.get('text', '')
    if not text:
        return jsonify({"error": "no text provided"}), 400

    # quick rule-based override (for demo robustness)
    if keyword_override(text):
        return jsonify({"prediction": "spam", "note": "keyword_override"})

    cleaned = clean_text(text)
    pred = model.predict([cleaned])[0]
    label = 'spam' if pred == 1 else 'ham'
    return jsonify({"prediction": label})

@app.route('/predict_batch', methods=['POST'])
def predict_batch():
    data = request.json
    if not data or 'texts' not in data:
        return jsonify({"error":"send JSON with field 'texts'"}), 400
    texts = data['texts']
    # apply keyword override per item
    labels = []
    for t in texts:
        if keyword_override(t):
            labels.append('spam')
            continue
        cleaned = clean_text(t)
        pred = model.predict([cleaned])[0]
        labels.append('spam' if pred==1 else 'ham')
    return jsonify({"predictions": labels})

if __name__ == '__main__':
    # debug on for development; in production replace with gunicorn/uvicorn
    app.run(host='0.0.0.0', port=5000, debug=True)
