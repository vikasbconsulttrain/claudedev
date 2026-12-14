import os
from anthropic import Anthropic, APIError
from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request

load_dotenv()

app = Flask(__name__)
client = Anthropic()  # Automatically reads ANTHROPIC_API_KEY from environment
MODEL = "claude-haiku-5-5"


@app.route("/")
def home():
  return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
  data = request.get_json() #prompt,model
  messages = data.get("messages", [])
    # model

  if not messages:
    return jsonify({"error": "No messages provided"}), 400

  try:
    response = client.messages.create(
        model=MODEL,
        max_tokens=512,
        system="You are a helpful, concise assistant.",
        messages=messages,
    )
    reply = "".join(
        block.text for block in response.content if block.type == "text"
    )
    return jsonify({"reply": reply})

  except APIError as e:
    return jsonify({"error": e.message}), 500


if __name__ == "__main__":
  app.run(debug=True, port=5000)
