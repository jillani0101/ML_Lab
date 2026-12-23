"""WSGI chess app. Run locally with python app.py or deploy with Gunicorn."""
import gzip
import json
import mimetypes
import os
from pathlib import Path
from socketserver import ThreadingMixIn
from wsgiref.simple_server import WSGIServer, make_server

import chess

from chess_concepts import NAMES
from limited_search import SearchConfig, choose_move
from neural_chess import predict_board

ROOT = Path(__file__).resolve().parent
STATIC = ROOT / "static"
with gzip.open(ROOT / "model" / "model.json.gz", "rt", encoding="utf-8") as f:
    MODEL = json.load(f)
if MODEL["concept_names"] != NAMES:
    raise ValueError("Model features do not match the application.")

MODES = {
    "limited": SearchConfig(depth=3, own_moves=3, opponent_moves=2,
                            seconds=1.5, max_nodes=80),
    "deep": SearchConfig(depth=4, own_moves=4, opponent_moves=3,
                         seconds=3.0, max_nodes=300),
}
ASSETS = {"/": "index.html", "/static/style.css": "style.css",
          "/static/app.js": "app.js"}


def response(start_response, status, data, content_type):
    start_response(status, [("Content-Type", content_type),
                            ("Content-Length", str(len(data))),
                            ("Cache-Control", "no-store" if content_type.startswith("application/json") else "no-cache")])
    return [data]


def json_response(start_response, status, data):
    return response(start_response, status, json.dumps(data).encode("utf-8"),
                    "application/json; charset=utf-8")


def reconstruct(moves):
    if not isinstance(moves, list) or len(moves) > 600:
        raise ValueError("Invalid move history.")
    board = chess.Board()
    history = []
    for uci in moves:
        if not isinstance(uci, str):
            raise ValueError("Invalid move.")
        move = chess.Move.from_uci(uci)
        if move not in board.legal_moves or board.is_game_over(claim_draw=True):
            raise ValueError("Move history contains an illegal move.")
        san = board.san(move)
        if board.turn == chess.WHITE:
            history.append({"number": board.fullmove_number, "white": san, "black": ""})
        else:
            history[-1]["black"] = san
        board.push(move)
    return board, history


def add_move(board, history, move):
    san = board.san(move)
    if board.turn == chess.WHITE:
        history.append({"number": board.fullmove_number, "white": san, "black": ""})
    else:
        history[-1]["black"] = san
    board.push(move)
    return san


def state(board, history, human, bot_info=None):
    outcome = board.outcome(claim_draw=True)
    result = None
    if outcome:
        winner = "Draw" if outcome.winner is None else ("White wins" if outcome.winner else "Black wins")
        result = winner + " · " + outcome.termination.name.replace("_", " ").title()
    return {
        "pieces": {chess.square_name(s): p.symbol() for s, p in board.piece_map().items()},
        "turn": "white" if board.turn else "black",
        "moves": [m.uci() for m in board.move_stack],
        "legal": [m.uci() for m in board.legal_moves] if not outcome and board.turn == human else [],
        "history": history, "result": result, "bot_info": bot_info,
    }


def bot_move(board, mode):
    if mode == "style":
        moves, scores = predict_board(board, MODEL)
        return moves[max(range(len(scores)), key=scores.__getitem__)], {"depth": 0}
    return choose_move(board, MODEL, MODES[mode])


def app(environ, start_response):
    path = environ.get("PATH_INFO", "/")
    method = environ.get("REQUEST_METHOD", "GET")
    if method == "GET" and path in ASSETS:
        file = STATIC / ASSETS[path]
        kind = mimetypes.guess_type(file.name)[0] or "application/octet-stream"
        return response(start_response, "200 OK", file.read_bytes(), kind + "; charset=utf-8")
    if method == "GET" and path == "/health":
        return json_response(start_response, "200 OK", {"ok": True})
    if method != "POST" or path not in ("/api/state", "/api/turn"):
        return json_response(start_response, "404 Not Found", {"error": "Page not found."})
    try:
        length = int(environ.get("CONTENT_LENGTH") or 0)
        if not 0 < length <= 32768:
            raise ValueError("Invalid request size.")
        payload = json.loads(environ["wsgi.input"].read(length))
        if not isinstance(payload, dict):
            raise ValueError("Invalid request.")
        side = payload.get("human", "white")
        mode = payload.get("mode", "limited")
        if side not in ("white", "black") or mode not in ("style", "limited", "deep"):
            raise ValueError("Invalid game settings.")
        human = side == "white"
        board, history = reconstruct(payload.get("moves", []))
        info = None
        if path == "/api/turn":
            if board.is_game_over(claim_draw=True):
                raise ValueError("This game is finished.")
            move_text = payload.get("move")
            if move_text is not None:
                if board.turn != human or not isinstance(move_text, str):
                    raise ValueError("It is not your turn.")
                move = chess.Move.from_uci(move_text)
                if move not in board.legal_moves:
                    raise ValueError("That move is not legal.")
                add_move(board, history, move)
            elif board.turn == human:
                raise ValueError("Choose a move first.")
            if not board.is_game_over(claim_draw=True) and board.turn != human:
                move, info = bot_move(board, mode)
                info = {"move": add_move(board, history, move),
                        "depth": info["depth"], "nodes": info.get("nodes", 0)}
        return json_response(start_response, "200 OK", state(board, history, human, info))
    except (ValueError, TypeError, KeyError, IndexError, json.JSONDecodeError) as exc:
        return json_response(start_response, "400 Bad Request", {"error": str(exc)})


class ThreadedServer(ThreadingMixIn, WSGIServer):
    daemon_threads = True


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    print(f"Chess Studio is running at http://127.0.0.1:{port}", flush=True)
    with make_server("0.0.0.0", port, app, server_class=ThreadedServer) as server:
        server.serve_forever()
