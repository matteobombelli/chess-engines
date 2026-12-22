//! The figures that explain each engine.
//!
//! Shapes and limits come from the repository: layer order from the two
//! `model.py` files, the selection rule from `alphamini::mcts`, and move counts
//! from `chess_core`. Where a figure uses made-up scores, it says so.
//!
//! Drawings are built from panels at most 444 units wide. They sit side by side
//! at full size on a desktop and stack on a phone, so the text stays readable.

use crate::about::figure;
use leptos::prelude::*;

type Point = (f64, f64);

fn label(class: &'static str, x: f64, y: f64, anchor: &'static str, body: &'static str) -> AnyView {
    view! { <text class={class} x={x} y={y} text-anchor={anchor}>{body}</text> }.into_any()
}

/// A box with centred lines of text, the first one set as the label.
fn node(
    class: &'static str,
    (x, y): Point,
    (width, height): Point,
    lines: &'static [&'static str],
) -> AnyView {
    let first = y + height / 2.0 + 4.5 - (lines.len() as f64 - 1.0) * 8.0;
    let text = lines
        .iter()
        .enumerate()
        .map(|(index, line)| {
            let class = if index == 0 { "label" } else { "small" };
            label(
                class,
                x + width / 2.0,
                first + index as f64 * 16.0,
                "middle",
                line,
            )
        })
        .collect_view();
    view! {
        <g>
            <rect class=format!("box {class}") x={x} y={y} width={width} height={height} rx="4"></rect>
            {text}
        </g>
    }
    .into_any()
}

/// A connector through `points`, with an arrowhead on the last one.
fn arrow(class: &'static str, points: &[Point]) -> AnyView {
    let [.., before, tip] = points else {
        return ().into_any();
    };
    let (dx, dy) = (tip.0 - before.0, tip.1 - before.1);
    let length = dx.hypot(dy);
    let (ux, uy) = (dx / length, dy / length);
    // The line stops short of the tip so its square end does not blunt it.
    let neck = (tip.0 - ux * 6.0, tip.1 - uy * 6.0);
    let head = format!(
        "{:.1},{:.1} {:.1},{:.1} {:.1},{:.1}",
        tip.0,
        tip.1,
        tip.0 - ux * 8.0 - uy * 4.0,
        tip.1 - uy * 8.0 + ux * 4.0,
        tip.0 - ux * 8.0 + uy * 4.0,
        tip.1 - uy * 8.0 - ux * 4.0,
    );
    let line = points[..points.len() - 1]
        .iter()
        .chain([&neck])
        .map(|(x, y)| format!("{x:.1},{y:.1}"))
        .collect::<Vec<_>>()
        .join(" ");
    view! {
        <g class={class}>
            <polyline class="edge" points={line}></polyline>
            <polygon class="head" points={head}></polygon>
        </g>
    }
    .into_any()
}

/// A round join: the plus of a residual sum, or the times of a channel gate.
fn join((x, y): Point, symbol: &'static str) -> AnyView {
    view! {
        <g>
            <circle class="box" cx={x} cy={y} r="11"></circle>
            {label("symbol", x, y + 5.5, "middle", symbol)}
        </g>
    }
    .into_any()
}

/// The repeated blocks of a network, drawn as a stack. The first is outlined
/// because the panel beside it opens it up.
fn block_stack(y: f64, count: usize, height: f64, gap: f64) -> AnyView {
    (0..count)
        .map(|index| {
            view! {
                <rect
                    class={if index == 0 { "layer open" } else { "layer" }}
                    x="20"
                    y={y + index as f64 * (height + gap)}
                    width="180"
                    height={height}
                    rx="2"
                ></rect>
            }
        })
        .collect_view()
        .into_any()
}

// ---------------------------------------------------------------- Random

/// The 20 legal moves of the opening position, in the order `chess_core`
/// reports them once sorted.
const START_MOVES: [&str; 20] = [
    "a3", "a4", "b3", "b4", "c3", "c4", "d3", "d4", "e3", "e4", "f3", "f4", "g3", "g4", "h3", "h4",
    "Na3", "Nc3", "Nf3", "Nh3",
];
const START_PICK: usize = 11;

/// The start position, small.
fn start_board(x0: f64, y0: f64, cell: f64) -> AnyView {
    let squares = (0..64)
        .filter(|index| (index % 8 + index / 8) % 2 == 1)
        .map(|index| {
            let (file, rank) = ((index % 8) as f64, (index / 8) as f64);
            view! {
                <rect class="cell" x={x0 + file * cell} y={y0 + rank * cell} width={cell} height={cell}></rect>
            }
        })
        .collect_view();
    // Ranks 8 and 7 hold the dark pieces, ranks 2 and 1 the light ones.
    let pieces = [(0, true), (1, true), (6, false), (7, false)]
        .into_iter()
        .flat_map(|(rank, dark)| (0..8).map(move |file| (rank as f64, dark, file as f64)))
        .map(|(rank, dark, file)| {
            view! {
                <circle
                    class={if dark { "piece dark" } else { "piece" }}
                    cx={x0 + (file + 0.5) * cell}
                    cy={y0 + (rank + 0.5) * cell}
                    r={cell * 0.28}
                ></circle>
            }
        })
        .collect_view();
    view! {
        <g>
            <rect class="box" x={x0} y={y0} width={cell * 8.0} height={cell * 8.0}></rect>
            {squares}
            {pieces}
        </g>
    }
    .into_any()
}

#[component]
pub fn RandomHowItWorks() -> impl IntoView {
    let chips = START_MOVES
        .into_iter()
        .enumerate()
        .map(|(index, san)| {
            let x = 158.0 + (index % 4) as f64 * 45.0;
            let y = 12.0 + (index / 4) as f64 * 24.0;
            let picked = index == START_PICK;
            view! {
                <g>
                    <rect class={if picked { "box solid" } else { "box" }} x={x} y={y} width="41" height="20" rx="3"></rect>
                    {label(if picked { "small on-solid" } else { "small" }, x + 20.5, y + 14.5, "middle", san)}
                </g>
            }
        })
        .collect_view();

    figure(
        "One draw",
        view! { <p>"The opening position has 20 legal moves, so each has a 1 in 20 chance."</p> },
        view! {
            <svg
                class="panel-340"
                viewBox="0 0 340 134"
                role="img"
                aria-label="The opening position leads to its 20 legal moves. One of them, f4, is drawn."
            >
                {start_board(2.0, 12.0, 14.0)}
                {arrow("", &[(122.0, 68.0), (150.0, 68.0)])}
                {chips}
            </svg>
        },
    )
}

// ---------------------------------------------------------------- Minimax

/// Score boxes of the example tree: centre, row top, text, and whether the
/// box is on the line that gets played.
const TREE_NODES: [(f64, f64, &str, bool); 14] = [
    (266.0, 14.0, "+0.9", true),
    (178.0, 82.0, "+0.1", false),
    (354.0, 82.0, "+0.9", true),
    (134.0, 150.0, "+0.1", false),
    (222.0, 150.0, "≥ +0.5", false),
    (310.0, 150.0, "+1.2", false),
    (398.0, 150.0, "+0.9", true),
    (112.0, 218.0, "+0.1", false),
    (156.0, 218.0, "−0.8", false),
    (200.0, 218.0, "+0.5", false),
    (288.0, 218.0, "+1.2", false),
    (332.0, 218.0, "+0.7", false),
    (376.0, 218.0, "+0.6", false),
    (420.0, 218.0, "+0.9", true),
];

/// Parent and child positions in `TREE_NODES`.
const TREE_EDGES: [(usize, usize); 13] = [
    (0, 1),
    (0, 2),
    (1, 3),
    (1, 4),
    (2, 5),
    (2, 6),
    (3, 7),
    (3, 8),
    (4, 9),
    (5, 10),
    (5, 11),
    (6, 12),
    (6, 13),
];

/// The branch alpha-beta skips: the second answer under the "≥ +0.5" box.
const PRUNED_X: f64 = 244.0;
const TREE_BOX_HEIGHT: f64 = 24.0;

/// The 2,124 in the caption is what `find_best_move` reports at depth 3 from
/// `1. e4 e5 2. Nf3`.
#[component]
pub fn MinimaxHowItWorks() -> impl IntoView {
    let edges = TREE_EDGES
        .into_iter()
        .map(|(from, to)| {
            let (x1, y1, _, _) = TREE_NODES[from];
            let (x2, y2, _, played) = TREE_NODES[to];
            view! {
                <line
                    class={if played { "edge played" } else { "edge" }}
                    x1={x1}
                    y1={y1 + TREE_BOX_HEIGHT}
                    x2={x2}
                    y2={y2}
                ></line>
            }
        })
        .collect_view();
    let nodes = TREE_NODES
        .into_iter()
        .map(|(x, y, score, played)| {
            let width = if y > 200.0 { 40.0 } else { 54.0 };
            view! {
                <g>
                    <rect
                        class={if played { "box played" } else { "box" }}
                        x={x - width / 2.0}
                        y={y}
                        width={width}
                        height={TREE_BOX_HEIGHT}
                        rx="4"
                    ></rect>
                    {label("label", x, y + 16.5, "middle", score)}
                </g>
            }
        })
        .collect_view();

    figure(
        "Three half-moves, then quiet",
        view! {
            <p>
                "Both sides are assumed to pick their best move. The example scores are in pawns from the engine's side. After 1. e4 e5 2. Nf3 the real search visits 2,124 positions."
            </p>
            <p>
                "Quiescence keeps a leaf from being scored halfway through a trade: it plays on through captures and promotions until none are left."
            </p>
        },
        view! {
            <svg
                class="panel-440"
                viewBox="0 0 444 322"
                role="img"
                aria-label="A search tree three half-moves deep. The engine takes the highest score at its turns and you take the lowest at yours, which makes the right-hand move worth +0.9. One position on the left is never scored because its branch is already too good for you to allow."
            >
                <rect class="band" x="0" y="4" width="444" height="44"></rect>
                <rect class="band" x="0" y="140" width="444" height="44"></rect>
                {label("small", 6.0, 23.0, "start", "engine moves,")}
                {label("small", 6.0, 38.0, "start", "takes the max")}
                {label("small", 6.0, 91.0, "start", "you reply,")}
                {label("small", 6.0, 106.0, "start", "take the min")}
                {label("small", 6.0, 159.0, "start", "engine moves,")}
                {label("small", 6.0, 174.0, "start", "takes the max")}
                {label("small", 6.0, 234.0, "start", "leaf score")}

                {edges}
                <line class="edge skipped" x1="222" y1="174" x2={PRUNED_X} y2="218"></line>
                {nodes}
                <rect class="box skipped" x={PRUNED_X - 20.0} y="218" width="40" height={TREE_BOX_HEIGHT} rx="4"></rect>
                <path class="cut" d="M 228 201 L 240 191"></path>

                <line class="leader" x1={PRUNED_X} y1="243" x2={PRUNED_X} y2="262"></line>
                {label("small strong", 92.0, 277.0, "start", "Pruned by alpha-beta.")}
                {label("small", 92.0, 293.0, "start", "This branch already gives the engine +0.5. You can")}
                {label("small", 92.0, 309.0, "start", "hold it to +0.1 next door, so you never allow this one.")}
            </svg>
            <svg
                class="panel-240"
                viewBox="0 0 236 254"
                role="img"
                aria-label="Quiescence at the +0.9 leaf. The third half-move takes a knight, which looks like +4.1, but you recapture and the quiet position is worth +0.9."
            >
                {label("label strong", 118.0, 20.0, "middle", "Inside the +0.9 leaf")}
                {node("", (28.0, 40.0), (180.0, 46.0), &["+4.1", "engine has taken a knight"])}
                <path class="cut thin" d="M 100 60 L 136 53"></path>
                <line class="horizon" x1="0" y1="106" x2="236" y2="106"></line>
                {label("small halo", 0.0, 101.0, "start", "depth 3")}
                {arrow("", &[(118.0, 86.0), (118.0, 142.0)])}
                {label("small", 128.0, 128.0, "start", "you recapture")}
                {node("played", (28.0, 144.0), (180.0, 46.0), &["+0.9", "no captures left"])}
                {arrow("played", &[(118.0, 190.0), (118.0, 226.0)])}
                {label("small", 118.0, 244.0, "middle", "score sent up the tree")}
            </svg>
        },
    )
}

/// Iterative deepening from the opening position, measured once on my own
/// machine with the deployed release build: start and end of each depth in
/// seconds, on a nine-second track.
const DEPTHS: [(&str, f64, f64, &str); 4] = [
    ("Depths 1–4", 0.0, 0.031, "0.03 s"),
    ("Depth 5", 0.031, 0.851, "0.8 s"),
    ("Depth 6", 0.851, 3.776, "2.9 s, played"),
    ("Depth 7", 3.776, 9.0, "cut off, discarded"),
];
const MOVE_BUDGET: f64 = 9.0;

#[component]
pub fn TimedMinimaxHowItWorks() -> impl IntoView {
    let percent = |seconds: f64| seconds / MOVE_BUDGET * 100.0;
    let rows = DEPTHS
        .into_iter()
        .map(|(name, start, end, result)| {
            let bar = format!(
                "left:{:.2}%;width:{:.2}%",
                percent(start),
                percent(end - start)
            );
            let (class, text) = if end == MOVE_BUDGET {
                ("cut-off", format!("left:{:.2}%", percent(start)))
            } else if name == "Depth 6" {
                ("played", format!("left:{:.2}%", percent(end)))
            } else {
                ("", format!("left:{:.2}%", percent(end)))
            };
            view! {
                <li class={class}>
                    <span class="depth-name">{name}</span>
                    <span class="depth-track">
                        <i style={bar}></i>
                        <span style={text}>{result}</span>
                    </span>
                </li>
            }
        })
        .collect_view();
    let ticks = [0.0, 3.0, 6.0, 9.0]
        .into_iter()
        .map(|second| {
            view! { <span style=format!("left:{:.2}%", percent(second))>{format!("{second} s")}</span> }
        })
        .collect_view();

    figure(
        "Nine seconds from the opening position",
        view! {
            <p>
                "Each depth first tries the best move from the one before. Alpha-beta prunes most when the best move comes first, so the repeated shallow searches cost little. Timed once on my machine; the server reaches different depths."
            </p>
        },
        view! {
            <ol class="depths">{rows}</ol>
            <div class="depth-axis" aria-hidden="true"><div>{ticks}</div></div>
        },
    )
}

// ---------------------------------------------------------------- AlphaMini

/// Edges out of the example root: move, visits, prior, mean value. The rest of
/// the second panel is computed from these.
const ROOT_EDGES: [(&str, u32, f64, f64); 3] = [
    ("e4", 22, 0.40, 0.06),
    ("d4", 13, 0.30, 0.05),
    ("Nf3", 5, 0.12, 0.02),
];
const CPUCT: f64 = 1.5;

/// The exploration half of PUCT, as `alphamini::mcts::select_edge` computes it.
fn exploration(prior: f64, visits: u32, parent_visits: u32) -> f64 {
    CPUCT * prior * f64::from(parent_visits).sqrt() / f64::from(1 + visits)
}

/// The edge a simulation follows from the example root.
fn followed_edge() -> usize {
    let parent: u32 = ROOT_EDGES.iter().map(|edge| edge.1).sum();
    let score = |index: usize| {
        let (_, visits, prior, value) = ROOT_EDGES[index];
        value + exploration(prior, visits, parent)
    };
    (0..ROOT_EDGES.len())
        .max_by(|left, right| score(*left).total_cmp(&score(*right)))
        .unwrap_or_default()
}

fn network_panel() -> AnyView {
    let grid = (1..8)
        .map(|step| {
            let offset = step as f64 * 7.0;
            view! {
                <path class="grid" d=format!("M {} 48 v 56 M 24 {} h 56", 24.0 + offset, 48.0 + offset)></path>
            }
        })
        .collect_view();
    view! {
        <svg
            class="panel-340"
            viewBox="19 0 340 482"
            role="img"
            aria-label="AlphaMini's network from top to bottom: 22 input planes of 8 by 8, a 3 by 3 convolution with 64 channels, six residual blocks, then a policy head that scores 4,672 moves and a result head that returns win, draw and loss."
        >
            {label("label strong", 20.0, 16.0, "start", "Whole network")}
            <rect class="box" x="36" y="36" width="56" height="56"></rect>
            <rect class="box" x="30" y="42" width="56" height="56"></rect>
            <rect class="box" x="24" y="48" width="56" height="56"></rect>
            {grid}
            {label("label", 112.0, 48.0, "start", "22 planes of 8 × 8")}
            {label("small", 112.0, 66.0, "start", "12 piece planes: 6 own, 6 opposing")}
            {label("small", 112.0, 82.0, "start", "4 castling, 1 en passant")}
            {label("small", 112.0, 98.0, "start", "2 repetition, 1 halfmove clock")}
            {label("small", 112.0, 114.0, "start", "1 colour to move, 1 all ones")}

            {arrow("", &[(52.0, 104.0), (52.0, 134.0)])}
            {node("", (20.0, 134.0), (300.0, 44.0), &["3 × 3 conv, 64 channels", "batch norm, ReLU"])}
            {arrow("", &[(110.0, 178.0), (110.0, 202.0)])}
            {block_stack(202.0, 6, 14.0, 5.0)}
            {label("label", 214.0, 255.0, "start", "6 residual blocks")}
            {label("small", 214.0, 271.0, "start", "64 × 8 × 8 each")}

            {arrow("", &[(92.0, 311.0), (92.0, 340.0)])}
            {arrow("", &[(160.0, 311.0), (160.0, 325.0), (248.0, 325.0), (248.0, 340.0)])}
            {node("", (20.0, 340.0), (144.0, 76.0), &["Policy head", "1 × 1 conv,", "73 channels"])}
            {node("", (176.0, 340.0), (144.0, 76.0), &["Result head", "1 × 1 conv, 8 channels", "linear 512 → 128 → 3"])}
            {arrow("", &[(92.0, 416.0), (92.0, 440.0)])}
            {arrow("", &[(248.0, 416.0), (248.0, 440.0)])}
            {label("label", 92.0, 456.0, "middle", "4,672 move scores")}
            {label("small", 92.0, 473.0, "middle", "73 types × 64 squares")}
            {label("label", 248.0, 456.0, "middle", "win, draw, loss")}
            {label("small", 248.0, 473.0, "middle", "v = P(win) − P(loss)")}
        </svg>
    }
    .into_any()
}

fn residual_block_panel() -> AnyView {
    view! {
        <svg
            class="panel-340"
            viewBox="0 0 340 482"
            role="img"
            aria-label="One residual block: convolution, batch norm, ReLU, convolution, batch norm, then squeeze and excitation, which averages each channel, passes the 64 averages through two linear layers, and scales each channel by the result. The block's input is added back before a final ReLU."
        >
            {label("label strong", 1.0, 16.0, "start", "One residual block")}
            <rect class="open-frame" x="1" y="28" width="338" height="446" rx="6"></rect>
            <rect class="band" x="176" y="150" width="154" height="172" rx="4"></rect>
            {label("small strong", 253.0, 169.0, "middle", "squeeze and excitation")}

            {arrow("", &[(102.0, 28.0), (102.0, 64.0)])}
            {node("", (40.0, 64.0), (124.0, 26.0), &["3 × 3 conv"])}
            {arrow("", &[(102.0, 90.0), (102.0, 108.0)])}
            {node("", (40.0, 108.0), (124.0, 26.0), &["batch norm, ReLU"])}
            {arrow("", &[(102.0, 134.0), (102.0, 152.0)])}
            {node("", (40.0, 152.0), (124.0, 26.0), &["3 × 3 conv"])}
            {arrow("", &[(102.0, 178.0), (102.0, 196.0)])}
            {node("", (40.0, 196.0), (124.0, 26.0), &["batch norm"])}

            {arrow("", &[(164.0, 209.0), (184.0, 209.0)])}
            {node("", (184.0, 182.0), (138.0, 42.0), &["average", "each channel, 64 × 1"])}
            {arrow("", &[(253.0, 224.0), (253.0, 240.0)])}
            {node("", (184.0, 240.0), (138.0, 26.0), &["linear 64 → 8, ReLU"])}
            {arrow("", &[(253.0, 266.0), (253.0, 284.0)])}
            {node("", (184.0, 284.0), (138.0, 26.0), &["linear 8 → 64, σ"])}
            {arrow("", &[(253.0, 310.0), (253.0, 346.0), (114.0, 346.0)])}
            {label("small", 124.0, 364.0, "start", "scale each channel by 0 to 1")}

            {arrow("", &[(102.0, 222.0), (102.0, 334.0)])}
            {join((102.0, 346.0), "×")}
            {arrow("", &[(102.0, 357.0), (102.0, 382.0)])}
            {arrow("played", &[(102.0, 46.0), (18.0, 46.0), (18.0, 394.0), (90.0, 394.0)])}
            {label("small", 26.0, 386.0, "start", "skip")}
            {join((102.0, 394.0), "+")}
            {arrow("", &[(102.0, 405.0), (102.0, 424.0)])}
            {node("", (40.0, 424.0), (124.0, 26.0), &["ReLU"])}
            {arrow("", &[(102.0, 450.0), (102.0, 474.0)])}
        </svg>
    }
    .into_any()
}

fn tree_panel() -> AnyView {
    let cards = ROOT_EDGES
        .into_iter()
        .enumerate()
        .map(|(index, (san, visits, prior, value))| {
            let x = 6.0 + index as f64 * 114.0;
            let followed = index == followed_edge();
            view! {
                <g>
                    <rect
                        class={if followed { "box played" } else { "box" }}
                        x={x}
                        y="106"
                        width="100"
                        height="74"
                        rx="4"
                    ></rect>
                    {label("label", x + 50.0, 124.0, "middle", san)}
                    <text class="small" x={x + 50.0} y="140" text-anchor="middle">{format!("N = {visits}")}</text>
                    <text class="small" x={x + 50.0} y="155" text-anchor="middle">{format!("Q = +{value:.2}")}</text>
                    <text class="small" x={x + 50.0} y="170" text-anchor="middle">{format!("P = {prior:.2}")}</text>
                </g>
            }
        })
        .collect_view();
    view! {
        <svg
            class="panel-340"
            viewBox="0 0 340 366"
            role="img"
            aria-label="One simulation. From the current position it follows d4, then e6, a position the tree has not seen. The network evaluates it, and the value goes back up the same path."
        >
            {label("label strong", 6.0, 16.0, "start", "One simulation")}
            {node("", (104.0, 32.0), (132.0, 28.0), &["position to play"])}
            <line class="edge" x1="140" y1="60" x2="56" y2="106"></line>
            <line class="edge" x1="200" y1="60" x2="284" y2="106"></line>
            {arrow("played", &[(164.0, 60.0), (164.0, 104.0)])}
            {cards}

            <line class="edge" x1="140" y1="180" x2="56" y2="222"></line>
            <line class="edge" x1="164" y1="180" x2="164" y2="222"></line>
            {arrow("played", &[(192.0, 180.0), (264.0, 220.0)])}
            {node("", (18.0, 222.0), (76.0, 42.0), &["d5", "N = 8"])}
            {node("", (126.0, 222.0), (76.0, 42.0), &["Nf6", "N = 4"])}
            {node("played", (234.0, 222.0), (92.0, 42.0), &["e6", "new position"])}

            {arrow("played", &[(272.0, 264.0), (272.0, 306.0)])}
            {node("", (204.0, 306.0), (134.0, 46.0), &["network", "returns P and v"])}
            {arrow("backup", &[(290.0, 306.0), (290.0, 266.0)])}
            {arrow("backup", &[(284.0, 220.0), (210.0, 180.0)])}
            {arrow("backup", &[(180.0, 104.0), (180.0, 62.0)])}

            <line class="key-line played" x1="6" y1="318" x2="28" y2="318"></line>
            {label("small", 36.0, 322.0, "start", "down: highest Q + U")}
            <line class="key-line backup" x1="6" y1="340" x2="28" y2="340"></line>
            {label("small", 36.0, 344.0, "start", "up: v averaged into Q")}
            {label("small", 36.0, 360.0, "start", "sign flips each level")}
        </svg>
    }
    .into_any()
}

fn selection_panel() -> AnyView {
    /// Drawing units per unit of score.
    const SCALE: f64 = 820.0;
    let parent: u32 = ROOT_EDGES.iter().map(|edge| edge.1).sum();
    let rows = ROOT_EDGES
        .into_iter()
        .enumerate()
        .map(|(index, (san, visits, prior, value))| {
            let y = 164.0 + index as f64 * 46.0;
            let bonus = exploration(prior, visits, parent);
            let (q_width, u_width) = (value * SCALE, bonus * SCALE);
            let class = if index == followed_edge() {
                "label strong"
            } else {
                "label"
            };
            view! {
                <g>
                    {label(class, 6.0, y + 17.0, "start", san)}
                    <rect class="bar-q" x="48" y={y} width={q_width} height="24"></rect>
                    <rect class="bar-u" x={50.0 + q_width} y={y} width={u_width} height="24"></rect>
                    <text class={class} x={60.0 + q_width + u_width} y={y + 17.0}>
                        {format!("{:.3}", value + bonus)}
                    </text>
                </g>
            }
        })
        .collect_view();
    view! {
        <svg
            class="panel-340"
            viewBox="0 0 340 366"
            role="img"
            aria-label="Choosing the move to follow. Q is the average value so far. U is 1.5 times P times the square root of all visits, divided by one plus this move's visits. d4 has the highest sum, 0.253, ahead of e4 at 0.225 and Nf3 at 0.210."
        >
            {label("label strong", 6.0, 16.0, "start", "Choosing the way down")}
            {label("formula", 6.0, 54.0, "start", "U = 1.5 · P · √ΣN / (1 + N)")}
            {label("small", 6.0, 78.0, "start", "P: the policy head's probability for the move")}
            {label("small", 6.0, 94.0, "start", "N: times the search has tried it")}
            {label("small", 6.0, 110.0, "start", "Q: average result when it did")}
            <rect class="bar-q" x="48" y="136" width="12" height="12"></rect>
            {label("small", 66.0, 146.0, "start", "Q")}
            <rect class="bar-u" x="96" y="136" width="12" height="12"></rect>
            {label("small", 114.0, 146.0, "start", "U")}
            {rows}
            {label("small", 6.0, 322.0, "start", "d4 is followed next: fewer visits leave it a")}
            {label("small", 6.0, 338.0, "start", "larger U. If the search stopped here, e4, with")}
            {label("small", 6.0, 354.0, "start", "the most visits, would be played.")}
        </svg>
    }
    .into_any()
}

#[component]
pub fn AlphaMiniHowItWorks() -> impl IntoView {
    view! {
        {figure(
            "The network",
            view! {
                <p>
                    "The board is flipped when AlphaMini plays Black, so its own pieces always move up. Beyond the repetition planes it gets no move history."
                </p>
            },
            view! { {network_panel()} {residual_block_panel()} },
        )}
        {figure(
            "The search",
            view! {
                <p>
                    "Monte Carlo tree search with PUCT selection. It repeats this simulation 10,000 times or for nine seconds, whichever ends first, then plays the most visited move. The numbers here are an example."
                </p>
            },
            view! { {tree_panel()} {selection_panel()} },
        )}
    }
}

// ---------------------------------------------------------------- MiniGPT

const GAME_TOKENS: [&str; 4] = ["start", "e4", "e5", "Nf3"];

fn transformer_panel() -> AnyView {
    let tokens = GAME_TOKENS
        .into_iter()
        .enumerate()
        .map(|(index, token)| {
            let x = 20.0 + index as f64 * 76.0;
            view! {
                <g>
                    <rect class="box" x={x} y="30" width="72" height="28" rx="4"></rect>
                    {label("label", x + 36.0, 48.5, "middle", token)}
                </g>
            }
        })
        .collect_view();
    view! {
        <svg
            class="panel-340"
            viewBox="19 0 340 470"
            role="img"
            aria-label="MiniGPT from top to bottom: one token per move, a move embedding plus a position embedding, 12 transformer blocks, a layer norm, and an output layer that shares its weights with the move embedding and returns 4,736 scores."
        >
            {label("label strong", 20.0, 16.0, "start", "Whole network")}
            {tokens}
            {arrow("", &[(92.0, 58.0), (92.0, 82.0)])}
            {arrow("", &[(248.0, 58.0), (248.0, 82.0)])}
            {node("", (20.0, 82.0), (138.0, 44.0), &["move embedding", "which move, 512 wide"])}
            {node("", (182.0, 82.0), (138.0, 44.0), &["position embedding", "how far in, 512 wide"])}
            {join((170.0, 104.0), "+")}
            {arrow("", &[(170.0, 115.0), (170.0, 148.0)])}
            {block_stack(148.0, 12, 8.0, 4.0)}
            {label("label", 214.0, 214.0, "start", "12 blocks")}
            {label("small", 214.0, 230.0, "start", "512 values a token")}
            {arrow("", &[(110.0, 288.0), (110.0, 312.0)])}
            {node("", (20.0, 312.0), (300.0, 28.0), &["layer norm"])}
            {arrow("", &[(170.0, 340.0), (170.0, 362.0)])}
            {node("", (20.0, 362.0), (300.0, 44.0), &["output layer", "the move embedding, transposed"])}
            {arrow("", &[(170.0, 406.0), (170.0, 430.0)])}
            {label("label", 170.0, 446.0, "middle", "4,736 scores")}
            {label("small", 170.0, 463.0, "middle", "read after the last token")}
        </svg>
    }
    .into_any()
}

fn transformer_block_panel() -> AnyView {
    const CELL: f64 = 26.0;
    const LEFT: f64 = 230.0;
    const TOP: f64 = 116.0;
    let mask = (0..16)
        .map(|index| {
            let (row, column) = (index / 4, index % 4);
            view! {
                <rect
                    class={if column <= row { "seen" } else { "unseen" }}
                    x={LEFT + column as f64 * CELL}
                    y={TOP + row as f64 * CELL}
                    width={CELL - 2.0}
                    height={CELL - 2.0}
                ></rect>
            }
        })
        .collect_view();
    let names = GAME_TOKENS
        .into_iter()
        .enumerate()
        .map(|(index, token)| {
            let middle = index as f64 * CELL + CELL / 2.0 - 1.0;
            view! {
                {label("tiny", LEFT + middle, TOP - 6.0, "middle", token)}
                {label("tiny", LEFT - 5.0, TOP + middle + 4.0, "end", token)}
            }
        })
        .collect_view();
    view! {
        <svg
            class="panel-340"
            viewBox="0 0 340 470"
            role="img"
            aria-label="One transformer block: layer norm, then masked self-attention with 8 heads, added back to the input; layer norm, then two linear layers with GELU between them, added back again. A triangular mask lets each move attend only to itself and the moves before it."
        >
            {label("label strong", 1.0, 16.0, "start", "One block")}
            <rect class="open-frame" x="1" y="28" width="338" height="434" rx="6"></rect>

            {arrow("", &[(108.0, 28.0), (108.0, 68.0)])}
            {node("", (40.0, 68.0), (136.0, 26.0), &["layer norm"])}
            {arrow("", &[(108.0, 94.0), (108.0, 114.0)])}
            {node("", (40.0, 114.0), (136.0, 58.0), &["self-attention", "8 heads, masked"])}
            {arrow("", &[(108.0, 172.0), (108.0, 196.0)])}
            {arrow("played", &[(108.0, 48.0), (18.0, 48.0), (18.0, 208.0), (96.0, 208.0)])}
            {join((108.0, 208.0), "+")}

            {arrow("", &[(108.0, 219.0), (108.0, 256.0)])}
            {node("", (40.0, 256.0), (136.0, 26.0), &["layer norm"])}
            {arrow("", &[(108.0, 282.0), (108.0, 302.0)])}
            {node("", (40.0, 302.0), (136.0, 60.0), &["MLP", "512 → 2,048, GELU", "2,048 → 512"])}
            {arrow("", &[(108.0, 362.0), (108.0, 388.0)])}
            {arrow("played", &[(108.0, 236.0), (18.0, 236.0), (18.0, 400.0), (96.0, 400.0)])}
            {join((108.0, 400.0), "+")}
            {arrow("", &[(108.0, 411.0), (108.0, 462.0)])}

            {label("small strong", 196.0, 84.0, "start", "attention mask")}
            {names}
            {mask}
            {label("small", 196.0, 240.0, "start", "Each row sees only")}
            {label("small", 196.0, 256.0, "start", "the filled moves:")}
            {label("small", 196.0, 272.0, "start", "itself and earlier.")}
        </svg>
    }
    .into_any()
}

/// An example of what the model might score after 1. e4 e5 2. Nf3: move, score,
/// and whether `chess_core` calls it legal there.
const SCORED_MOVES: [(&str, f64, bool); 8] = [
    ("Nc6", 4.0, true),
    ("Nf6", 3.4, true),
    ("d6", 3.1, true),
    ("Nd7", 2.9, false),
    ("d5", 2.6, true),
    ("Bc5", 2.5, true),
    ("Qd5", 1.9, false),
    ("Qe7", 1.8, true),
];
const LEGAL_REPLIES: usize = 29;
const TEMPERATURE: f64 = 0.5;
/// Softmax weight given to the legal replies the table does not name.
const OTHER_WEIGHT: f64 = 200.0;

fn weight(score: f64) -> f64 {
    (score / TEMPERATURE).exp()
}

/// Total softmax weight over the legal replies.
fn legal_weight() -> f64 {
    SCORED_MOVES
        .iter()
        .filter(|(_, _, legal)| *legal)
        .map(|(_, score, _)| weight(*score))
        .sum::<f64>()
        + OTHER_WEIGHT
}

fn sampling_table() -> AnyView {
    let total = legal_weight();
    let chance_cell = move |share: f64| {
        view! {
            <td>
                <i class="bar chance" style=format!("width:{:.1}%", share * 100.0)></i>
                <span>{format!("{:.0}%", share * 100.0)}</span>
            </td>
        }
    };
    let named = SCORED_MOVES.iter().filter(|(_, _, legal)| *legal).count();
    let rows = SCORED_MOVES
        .into_iter()
        .map(|(san, score, legal)| {
            view! {
                <tr class={if legal { "" } else { "illegal" }}>
                    <th scope="row">{san}</th>
                    <td>
                        <i class="bar" style=format!("width:{:.1}%", score / 4.0 * 70.0)></i>
                        <span>{format!("{score:.1}")}</span>
                    </td>
                    {if legal {
                        chance_cell(weight(score) / total).into_any()
                    } else {
                        view! { <td><span>"illegal, dropped"</span></td> }.into_any()
                    }}
                </tr>
            }
        })
        .collect_view();
    view! {
        <table class="sampling">
            <thead>
                <tr>
                    <th scope="col">"Move"</th>
                    <th scope="col">"Model's score"</th>
                    <th scope="col">"Chance of being played"</th>
                </tr>
            </thead>
            <tbody>
                {rows}
                <tr>
                    <th scope="row" colspan="2">{format!("{} other legal moves", LEGAL_REPLIES - named)}</th>
                    {chance_cell(OTHER_WEIGHT / total)}
                </tr>
            </tbody>
        </table>
    }
    .into_any()
}

#[component]
pub fn MiniGptHowItWorks() -> impl IntoView {
    view! {
        {figure(
            "The network",
            view! {
                <p>
                    "The whole game runs through the network again on every turn. It holds 256 tokens; in a longer game the oldest moves drop out."
                </p>
            },
            view! { {transformer_panel()} {transformer_block_panel()} },
        )}
        {figure(
            "From scores to a move",
            view! {
                <p>
                    "With no board, the model can rank a move that cannot be played. The rules engine drops those, and one legal move is sampled at temperature 0.5, which favours the top scores. Example scores after 1. e4 e5 2. Nf3."
                </p>
            },
            sampling_table(),
        )}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chess_core::Board;

    fn after(moves: &[&str]) -> Board {
        let mut board = Board::from_fen(crate::START_FEN).expect("valid start position");
        for san in moves {
            board.san_to_move(san).expect("legal move");
        }
        board
    }

    #[test]
    fn the_opening_position_has_the_moves_drawn() {
        assert_eq!(after(&[]).get_legal_moves().len(), START_MOVES.len());
        for san in START_MOVES {
            after(&[san]);
        }
    }

    #[test]
    fn the_sampling_example_matches_the_rules_engine() {
        let position = ["e4", "e5", "Nf3"];
        assert_eq!(after(&position).get_legal_moves().len(), LEGAL_REPLIES);
        for (san, _, legal) in SCORED_MOVES {
            assert_eq!(after(&position).san_to_move(san).is_ok(), legal, "{san}");
        }
    }

    #[test]
    fn the_search_example_follows_the_least_certain_move() {
        assert_eq!(ROOT_EDGES[followed_edge()].0, "d4");
        let most_visited = ROOT_EDGES.iter().max_by_key(|edge| edge.1).unwrap();
        assert_eq!(most_visited.0, "e4");
    }
}
