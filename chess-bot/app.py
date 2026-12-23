"""Flask entry point for Vercel and local development."""
import os

from flask import Flask, Response, request

from chess_wsgi import app as chess_application

app = Flask(__name__, static_folder=None)


@app.route("/", defaults={"path": ""}, methods=["GET", "POST"])
@app.route("/<path:path>", methods=["GET", "POST"])
def serve(path):
    return Response.from_app(chess_application, request.environ, buffered=True)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", "8000")), threaded=True)
