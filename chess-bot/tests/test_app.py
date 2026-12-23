import io
import json
import unittest
from unittest.mock import patch
from wsgiref.util import setup_testing_defaults

import chess
from chess_wsgi import SEARCH_CONFIG
from app import app


def call(path, payload=None):
    env = {}
    setup_testing_defaults(env)
    env["PATH_INFO"] = path
    if payload is not None:
        body = json.dumps(payload).encode()
        env.update(REQUEST_METHOD="POST", CONTENT_LENGTH=str(len(body)))
        env["wsgi.input"] = io.BytesIO(body)
    result = {}
    def start(status, headers):
        result["status"] = status
        result["headers"] = dict(headers)
    result["body"] = b"".join(app(env, start))
    return result


class AppTests(unittest.TestCase):
    def test_search_depth_is_fixed_on_server(self):
        with patch("chess_wsgi.choose_move", return_value=(
            chess.Move.from_uci("e7e5"), {"depth": 3, "nodes": 1}
        )) as search:
            res = call("/api/turn", {"moves": [], "human": "white",
                                      "mode": "deep", "move": "e2e4"})
        self.assertEqual(res["status"], "200 OK")
        self.assertEqual(SEARCH_CONFIG.depth, 3)
        self.assertEqual(search.call_args.args[2], SEARCH_CONFIG)

    def test_home_and_health(self):
        self.assertEqual(call("/")["status"], "200 OK")
        self.assertIn(b"Chess Studio", call("/")["body"])
        self.assertTrue(json.loads(call("/health")["body"])["ok"])

    def test_initial_position(self):
        data = json.loads(call("/api/state", {"moves": [], "human": "white"})["body"])
        self.assertEqual(len(data["legal"]), 20)
        self.assertEqual(data["pieces"]["e1"], "K")

    def test_human_and_bot_turn(self):
        res = call("/api/turn", {"moves": [], "human": "white", "mode": "style", "move": "e2e4"})
        self.assertEqual(res["status"], "200 OK")
        data = json.loads(res["body"])
        self.assertEqual(len(data["moves"]), 2)
        self.assertEqual(data["moves"][0], "e2e4")
        self.assertEqual(data["turn"], "white")

    def test_play_black(self):
        data = json.loads(call("/api/turn", {"moves": [], "human": "black", "mode": "style"})["body"])
        self.assertEqual(len(data["moves"]), 1)
        self.assertEqual(data["turn"], "black")

    def test_illegal_move(self):
        self.assertEqual(call("/api/turn", {"moves": [], "move": "e2e5"})["status"], "400 Bad Request")

    def test_checkmate(self):
        data = json.loads(call("/api/state", {
            "moves": ["f2f3", "e7e5", "g2g4", "d8h4"], "human": "white"
        })["body"])
        self.assertIn("Black wins", data["result"])
        self.assertEqual(data["legal"], [])


if __name__ == "__main__":
    unittest.main()
