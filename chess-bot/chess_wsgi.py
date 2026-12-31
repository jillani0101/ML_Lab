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

ROOT = Path(__file__).resolve().parent
STATIC = ROOT / "static"
with gzip.open(ROOT / "model" / "model.json.gz", "rt", encoding="utf-8") as f:
    MODEL = json.load(f)
if MODEL["concept_names"] != NAMES:
    raise ValueError("Model features do not match the application.")

SEARCH_CONFIG = SearchConfig(depth=3, own_moves=3, opponent_moves=2,
                             seconds=2.5, max_nodes=80)
ASSETS = {"/": "index.html", "/static/style.css": "style.css",
          "/static/app.js": "app.js"}

def crash_talk(message, board, history):
    text = message.strip().lower()
    move_count = len(board.move_stack)
    if text.startswith("move played:"):
        played = message.split(":", 1)[1].strip()
        lines = [
            f"{played}? Bold choice. Your pieces are now filing a complaint against your strategy.",
            f"You played {played}. I expected a plan, but the board received a plot twist.",
            f"{played} is on the board. Confidence: impressive. Position: still needs work.",
            f"Nice click on {played}. Now show me the part where that becomes a winning idea.",
        ]
        return lines[move_count % len(lines)]
    if any(word in text for word in ("best", "move", "chess")):
        return f"Move {move_count + 1} is on the board. I can see the position, but you still have to find the move that makes the pieces behave."
    if any(word in text for word in ("magnus", "carlsen", "crush", "crash")):
        return "Magnus energy detected. Talk is cheap, your king's safety is cheaper. Make a legal move and let the board answer."
    if any(word in text for word in ("hello", "hi", "salam")):
        return "Hey. I am watching the board. Bring a plan, because the pieces already have one."
    return f"I heard you. After {move_count} moves, the board is still waiting for your next idea. Make it count."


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


def bot_move(board):
    return choose_move(board, MODEL, SEARCH_CONFIG)


def app(environ, start_response):
    path = environ.get("PATH_INFO", "/")
    method = environ.get("REQUEST_METHOD", "GET")
    if method == "GET" and path in ASSETS:
        file = STATIC / ASSETS[path]
        kind = mimetypes.guess_type(file.name)[0] or "application/octet-stream"
        return response(start_response, "200 OK", file.read_bytes(), kind + "; charset=utf-8")
    if method == "GET" and path == "/health":
        return json_response(start_response, "200 OK", {"ok": True})
    if method != "POST" or path not in ("/api/state", "/api/turn", "/api/chat"):
        return json_response(start_response, "404 Not Found", {"error": "Page not found."})
    try:
        length = int(environ.get("CONTENT_LENGTH") or 0)
        if not 0 < length <= 32768:
            raise ValueError("Invalid request size.")
        payload = json.loads(environ["wsgi.input"].read(length))
        if not isinstance(payload, dict):
            raise ValueError("Invalid request.")
        if path == "/api/chat":
            message = payload.get("message", "")
            if not isinstance(message, str) or not message.strip() or len(message) > 1000:
                raise ValueError("Enter a short message.")
            board, history = reconstruct(payload.get("moves", []))
            return json_response(start_response, "200 OK", {"reply": crash_talk(message, board, history), "fen": board.fen(), "moves": len(board.move_stack), "model": "Qwen-compatible crash-talk adapter"})
        side = payload.get("human", "white")
        if side not in ("white", "black"):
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
                move, info = bot_move(board)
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
