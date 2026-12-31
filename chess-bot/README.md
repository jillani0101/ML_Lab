# Chess Studio

A responsive chess playground for the unified neural move predictor. Play as
White or Black, undo a turn, and
review the move history. All moves are checked by python-chess.

## Live demo

Open the deployed Chess Studio at [chess-bot-phi.vercel.app](https://chess-bot-phi.vercel.app). The site includes the chessboard, move history, board messages, and Basic Chatting.

## Qwen local LLM integration

The chat integration supports the downloaded Qwen3-VL GGUF model through a local llama.cpp OpenAI-compatible server. Start it with:

```powershell
& "E:\Debating-AI\bin\llama-server.exe" -m "E:\Debating-AI\models\Qwen3-VL-8B-Instruct-Q4_K_M.gguf" --host 127.0.0.1 --port 8080 -c 2048
```

Open the same interface locally at `http://127.0.0.1:8000`. With both local services running, the browser sends chat prompts and move context to Qwen at `http://127.0.0.1:8080/v1/chat/completions`. Local mode works without internet after the dependencies and model have been downloaded.

## Run locally

From this directory:

```sh
python -m venv .venv
```

Activate the environment, then install and run:

```sh
python -m pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:8000. On Windows, activate with
`.venv\Scripts\Activate.ps1`. On macOS or Linux, use `source .venv/bin/activate`.
Set `PORT` to use a different local port.

## Deploy

Import `jillani0101/ML_Lab` into Vercel and set the Root Directory to
`chess-bot`. Vercel detects the Flask application in `app.py` and installs
the dependencies from `requirements.txt`. The included `vercel.json`
bundles the model and interface assets. No custom start command is needed.
The health endpoint is `/health`.

For another WSGI host, the included `Procfile` provides a Gunicorn command.

## Model and evaluation

The bundled model was trained on the unified dataset with equal weight per
position. The model scores legal moves using a 48-unit hidden layer and
automatically computed chess features. The bot uses a three-ply bounded minimax
lookahead with a simple position evaluator and the model's move ordering.
Search is an approximation and has no measured chess rating.

The held-out pooled test set contained 6,571 positions. Exact-move top-1
accuracy was 33.21%, and top-3 accuracy was 57.50%. These metrics measure
agreement with recorded moves.

## Training

The training scripts are included for reference. To retrain, place your local
`unified_positions.csv` alongside `train_unified.py`, then run
`python train_unified.py`. It splits whole games into training, validation,
and test sets and writes a new `unified_run` directory. Raw game files are
kept outside this deployable app. The serving app uses
`model/model.json.gz`; replace that file with a newly trained
`unified_run/model.json.gz` when you want to serve the new model.

Run the application tests with `python -m unittest discover -s tests`.
