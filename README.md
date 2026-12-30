# Chess Engines

Chess engines served and playable in your browser, notably a 40M-parameter GPT trained on 11.2M Lichess games and an [AlphaZero](https://arxiv.org/abs/1712.01815)-style CNN that achieved 2289 Elo from self-play alone.

There are five engines, written in Rust. I wrote the two neural networks from scratch in PyTorch and trained them on one RTX 3070.

[Play them](https://apps.matteob.dev/projects/chessengines/) · [How it works](https://matteob.dev/blog/chess-engines)

![A game against AlphaMini](docs/images/game.webp)

## Engines

| Engine | Method | Elo | 95% CI | Games |
|---|---|---:|---|---:|
| AlphaMini | Residual CNN with Monte Carlo tree search (PUCT), trained by self-play for 72 GPU hours | 2289 | 2229–2353 | 160 |
| 9-second Minimax | Alpha-beta search with iterative deepening | 2057 | 1961–2142 | 60 |
| Depth-3 Minimax | Alpha-beta search with quiescence search | 1698 | 1627–1766 | 80 |
| MiniGPT | 40.3M-parameter decoder-only transformer trained on 11.2M Lichess games, no search | 1395 | 1322–1455 | 160 |
| Random | Any legal move, with equal odds | below 400 | | 220 |

Elo is a maximum-likelihood fit to full games against Stockfish 17.1 at fixed strength levels, with bootstrap intervals. [Method and limits](docs/ratings/full-game-elo.md).

## Tech stack

| Area | Technology |
|---|---|
| Engines and API | Rust, Axum, ONNX Runtime |
| Frontend | Rust, Leptos, WebAssembly (WASM), Trunk |
| Machine learning | Python, PyTorch, CUDA, ONNX, reinforcement learning, transformers |
| Deployment | Docker, Docker Compose, Caddy |

## How it works

- **Rules:** Rust generates the legal moves, and a model only scores them, so no engine can play an illegal move. The same crate runs as WebAssembly in the browser and natively on the server.
- **API:** each engine is its own Axum service. A request holds the whole game, and the server replays it, so the position can't disagree with the moves.
- **AlphaMini:** 6 residual blocks with 64 channels. It learned only from playing itself, and runs up to 10,000 simulations per move in 9 seconds.
- **MiniGPT:** predicts the next move from the list of moves. It doesn't see the board or search ahead, so it loses full games to tactics.
- **Training:** runs save checkpoints and can resume after a crash. Models are exported to ONNX and served on the CPU.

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

## Run it in Docker

```sh
docker compose up -d --build web random minimax
```

Then open <http://localhost:3010/>. Set `CHESSENGINES_PORT` to use another port.

`compose.yaml` runs the web app and each engine in its own container, with a memory limit on each. Only the web container has a port, and it forwards API calls to the engines.

AlphaMini and MiniGPT also need their model files, which aren't in Git. Neither are the training data and checkpoints. Put `model.onnx` and `manifest.json` in `artifacts/alphamini/current` and `artifacts/minigpt/current`, then start everything:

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

The server replays the moves through `chess-core` and rejects the request if any of them is illegal.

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

- AlphaMini: [design](docs/alphamini/design.md), [training runbook](docs/alphamini/training-runbook.md), [final run](docs/alphamini/results/run-003.md)
- MiniGPT: [design](docs/minigpt/design.md), [training runbook](docs/minigpt/training-runbook.md), [final run](docs/minigpt/results/run-001.md), [implementation log](docs/minigpt/implementation-log.md)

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

## Licence

The code is [MIT](LICENSE) licensed. The [chess pieces](https://commons.wikimedia.org/wiki/Category:SVG_chess_pieces) in `public` are by Cburnett, licensed under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
