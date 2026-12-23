# Chess Studio

A responsive chess playground for the unified neural move predictor. Play as
White or Black, choose neural-only or limited-search play, undo a turn, and
review the move history. All moves are checked by python-chess.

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

This is a WSGI application. On a Python web-service host such as Render, set
the root directory to `chess-bot`, the build command to
`python -m pip install -r requirements.txt`, and the start command to
`gunicorn app:app --bind 0.0.0.0:$PORT --workers 2 --threads 2 --timeout 45`.
The included `Procfile` also defines the production command for hosts that
support it. The health endpoint is `/health`.

## Model and evaluation

The bundled model was trained on the unified dataset with equal weight per
position. The model scores legal moves using a 48-unit hidden layer and
automatically computed chess features. Search modes use a bounded minimax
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
