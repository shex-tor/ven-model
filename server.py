"""
Venaura Model Server — Railway deployment
"""

import os
import torch
from flask import Flask, request, jsonify
from flask_cors import CORS

from model import VenauraModel, Config
from tokenizer import BPETokenizer
from chat import load_model, respond

app = Flask(__name__)
CORS(app)

# ── Load model once at startup ─────────────────────────────────────────────────
print("Starting Venaura model server...")

tokenizer = BPETokenizer()
tokenizer.load("tokenizer.json")

model, config, device = load_model("checkpoint_best.pt")

print(f"Model ready on {device}")


# ── Health check ───────────────────────────────────────────────────────────────
@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status":  "ok",
        "engine":  "Venaura Custom Transformer v1.0",
        "device":  str(device),
        "params":  f"{model.count_params()/1e6:.1f}M"
    })


# ── Chat endpoint ──────────────────────────────────────────────────────────────
@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.get_json()
    if not data:
        return jsonify({"error": "No JSON body"}), 400

    messages = data.get("messages", [])
    if not messages:
        return jsonify({"error": "'messages' array required"}), 400

    last = messages[-1]
    if not last or last.get("role") != "user" or not last.get("text"):
        return jsonify({"error": "Last message must be from user with text"}), 400

    user_text = last["text"].strip()
    print(f"[Chat] User: {user_text}")

    try:
        reply = respond(model, tokenizer, user_text, config, device)
        print(f"[Chat] Venaura: {reply}")
        return jsonify({"reply": reply})
    except Exception as e:
        print(f"[Error] {e}")
        return jsonify({"error": str(e)}), 500


# ── Run ────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    PORT = int(os.environ.get("PORT", 5000))  # Railway sets PORT automatically
    print(f"Server running on port {PORT}")
    app.run(host="0.0.0.0", port=PORT, debug=False)