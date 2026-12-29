# Chess Engines

Five chess engines you can play in the browser, written in Rust and PyTorch: a random mover, two alpha-beta searches, a self-play neural network with Monte Carlo tree search, and a 40M-parameter transformer. The two neural models were trained from scratch on one RTX 3070.

Play them at [apps.matteob.dev/projects/chessengines](https://apps.matteob.dev/projects/chessengines/).

| Engine | Method | Elo | 95% CI | Games |
|---|---|---:|---|---:|
| AlphaMini | Residual CNN and PUCT tree search, trained by self-play for 72 GPU hours | 2289 | 2229–2353 | 160 |
| 9-second Minimax | Alpha-beta with iterative deepening | 2057 | 1961–2142 | 60 |
| Depth-3 Minimax | Alpha-beta with quiescence search | 1698 | 1627–1766 | 80 |
| MiniGPT | 40.3M-parameter decoder-only transformer, 11.2M Lichess games, no search | 1395 | 1322–1455 | 160 |
| Random | Uniform over legal moves | below 400 | | 220 |

Elo is a maximum-likelihood fit to full games against Stockfish 17.1 at fixed strength levels, with bootstrap intervals. [Method and limits](docs/ratings/full-game-elo.md).

**Stack:** Rust, Axum, Leptos, WebAssembly, Trunk, Python, PyTorch, CUDA, ONNX Runtime, Caddy, Docker.

## Layout

| Path | What it holds |
|---|---|
| `chess-core` | Board, legal moves, SAN and FEN. Every engine uses it |
| `random`, `minimax`, `alphamini`, `minigpt` | One engine and Axum API each |
| `alphamini-train`, `minigpt-train` | PyTorch training and ONNX export |
| `frontend` | Leptos app, compiled to WebAssembly |
| `arena` | Engine matches and the Stockfish rating ladder |
| `artifact-io` | Atomic, content-addressed file publishing |
| `calibrate` | Older rating method, by single-move quality. [Superseded](calibrate/README.md) |

One rule holds everywhere: Rust generates the legal moves, and a model only scores them. No engine can play an illegal move.

## Run it in Docker

```sh
docker compose up -d --build web random minimax
```

Then open <http://localhost:3010/>. Set `CHESSENGINES_PORT` to use another port.

`compose.yaml` runs the web app and each engine in its own container, with a memory limit on each. Only the web container has a port, and it forwards API calls to the engines.

AlphaMini and MiniGPT also need their model files, which aren't in Git. Put `model.onnx` and `manifest.json` in `artifacts/alphamini/current` and `artifacts/minigpt/current`, then start everything:

```sh
docker compose up -d --build
```

## Run it from source

Install Rust and [Trunk](https://trunkrs.dev/), then use two terminals:

```sh
# Terminal 1: API
cargo run -p random

# Terminal 2: web UI
cd frontend
trunk serve --open
```

Each API takes the whole game as PGN movetext and returns the bot's move in SAN with the resulting FEN. An empty `san` means the bot moves first.

```http
POST http://127.0.0.1:3000/move
Content-Type: application/json

{"san":"1. e4 e5 2. Nf3"}
```

The server replays the moves through `chess-core` and rejects the request if any of them is illegal, so the position cannot disagree with the game.

## Test it

```sh
cargo test --workspace
```

Play engines against each other, with colours alternating and every move checked:

```sh
cargo run -p arena --release --bin arena -- --games 200 --depth 3 --seed 1
```

This reports Elo relative to Random. The commands behind the table above are in the [ratings document](docs/ratings/full-game-elo.md#reproducing).

## Engine documents

- AlphaMini: [design](docs/alphamini/design.md), [training runbook](docs/alphamini/training-runbook.md), [final run](docs/alphamini/results/run-003.md), [status](docs/alphamini/status.md)
- MiniGPT: [design](docs/minigpt/design.md), [training runbook](docs/minigpt/training-runbook.md), [final run](docs/minigpt/results/run-001.md), [implementation log](docs/minigpt/implementation-log.md), [status](docs/minigpt/status.md)

## Deploy

From the production checkout, fetch, fast-forward and deploy `origin/main`:

```sh
./scripts/pull-and-deploy.sh
```

It refuses dirty checkouts, other branches, divergent history and local-only commits. To deploy the commit already checked out, without fetching:

```sh
./scripts/deploy.sh
```

The script tests the workspace, builds the images, checks both models against their manifests, restarts the containers and smoke-tests every route. It needs only Docker, Git and curl.

In production a reverse proxy sends `/projects/chessengines*` to `127.0.0.1:3010` without stripping the prefix. For Caddy:

```caddy
handle /projects/chessengines* {
	reverse_proxy 127.0.0.1:3010
}
```

Raw data, shards, runs and checkpoints also stay out of Git.
