//! The rating chart every engine shares. Numbers are the full-game results in
//! `docs/ratings/full-game-elo.md`.

use crate::about::figure;
use leptos::prelude::*;

/// A fitted Elo and the ends of its 95% interval.
struct Fit {
    elo: u32,
    low: u32,
    high: u32,
}

/// Strongest first. `None` is Random, which sits below the scale.
const RATINGS: [(&str, Option<Fit>); 5] = [
    ("AlphaMini", fit(2289, 2229, 2353)),
    ("9-second Minimax", fit(2057, 1961, 2142)),
    ("Depth-3 Minimax", fit(1698, 1627, 1766)),
    ("MiniGPT", fit(1395, 1322, 1455)),
    ("Random", None),
];

const AXIS_LOW: u32 = 400;
const AXIS_HIGH: u32 = 2500;
const TICKS: [u32; 5] = [500, 1000, 1500, 2000, 2500];

const fn fit(elo: u32, low: u32, high: u32) -> Option<Fit> {
    Some(Fit { elo, low, high })
}

/// Where a rating falls on the axis, in percent of its width.
fn position(elo: u32) -> f64 {
    f64::from(elo - AXIS_LOW) / f64::from(AXIS_HIGH - AXIS_LOW) * 100.0
}

/// The ladder with `current` picked out. `note` is what this engine's rating
/// needs said about it, if anything.
#[component]
pub fn EloLadder(current: &'static str, note: &'static str) -> impl IntoView {
    let rows = RATINGS
        .iter()
        .map(|(name, rating)| {
            let (mark, value) = match rating {
                Some(Fit { elo, low, high }) => {
                    let interval = format!(
                        "left:{:.2}%;width:{:.2}%",
                        position(*low),
                        position(*high) - position(*low)
                    );
                    let point = format!("left:{:.2}%", position(*elo));
                    (
                        view! {
                            <i class="interval" style=interval></i>
                            <i class="point" style=point></i>
                        }
                        .into_any(),
                        view! {
                            <b>{*elo}</b>
                            <small>{format!("{low}–{high}")}</small>
                        }
                        .into_any(),
                    )
                }
                None => (
                    view! { <i class="off-scale"></i> }.into_any(),
                    view! { <b>"below 400"</b> }.into_any(),
                ),
            };
            let is_current = *name == current;
            view! {
                <li class={if is_current { "current" } else { "" }} aria-current=is_current.then_some("true")>
                    <span class="ladder-name">{*name}</span>
                    <span class="ladder-track" aria-hidden="true">{mark}</span>
                    <span class="ladder-value">{value}</span>
                </li>
            }
        })
        .collect_view();

    let ticks = TICKS
        .into_iter()
        .map(|tick| {
            view! { <span style=format!("left:{:.2}%", position(tick))>{tick}</span> }
        })
        .collect_view();

    figure(
        "Rating",
        view! {
            <p>
                "Elo fitted to full games against Stockfish 17.1 at fixed strengths, with 95% intervals. "
                {note}
            </p>
        },
        view! {
            <ol class="ladder">{rows}</ol>
            <div class="ladder-axis" aria-hidden="true"><div>{ticks}</div></div>
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ladder_is_sorted_and_every_interval_holds_its_rating() {
        let fits: Vec<_> = RATINGS.iter().filter_map(|(_, fit)| fit.as_ref()).collect();
        assert!(fits.windows(2).all(|pair| pair[0].elo > pair[1].elo));
        for fit in fits {
            assert!(AXIS_LOW <= fit.low && fit.low <= fit.elo);
            assert!(fit.elo <= fit.high && fit.high <= AXIS_HIGH);
        }
    }

    #[test]
    fn axis_ends_map_to_the_edges() {
        assert_eq!(position(AXIS_LOW), 0.0);
        assert_eq!(position(AXIS_HIGH), 100.0);
    }

    #[test]
    fn every_engine_has_a_row() {
        for model in crate::MODELS {
            assert!(RATINGS.iter().any(|(name, _)| *name == model.name()));
        }
    }
}
