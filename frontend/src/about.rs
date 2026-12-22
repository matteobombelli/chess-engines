use leptos::prelude::*;

/// The About section under the board. Every engine renders the same shape:
/// what it is, its numbers, how it works, how strong it is, how it was trained.
#[component]
pub fn AboutModel(
    title: &'static str,
    intro: &'static str,
    specs: &'static [(&'static str, &'static str)],
    how_it_works: AnyView,
    rating: AnyView,
    #[prop(optional_no_strip)] training: Option<AnyView>,
) -> impl IntoView {
    view! {
        <section class="about-model" id="about-model" aria-labelledby="about-model-title">
            <div class="about-heading">
                <div>
                    <h2 id="about-model-title">{title}</h2>
                    <p class="about-intro">{intro}</p>
                </div>
                <table class="specs" aria-label=format!("{title} specifications")>
                    <tbody>
                        {specs
                            .iter()
                            .map(|(name, value)| {
                                view! {
                                    <tr>
                                        <th scope="row">{*name}</th>
                                        <td>{*value}</td>
                                    </tr>
                                }
                            })
                            .collect_view()}
                    </tbody>
                </table>
            </div>

            {how_it_works}
            {rating}
            {training}
        </section>
    }
}

/// One figure: the drawing takes the board's column, the words take the side
/// column. On a phone the words come first and the drawing follows.
pub fn figure(
    title: &'static str,
    caption: impl IntoView + 'static,
    drawing: impl IntoView + 'static,
) -> impl IntoView {
    view! {
        <figure class="figure">
            <figcaption>
                <h3>{title}</h3>
                {caption.into_any()}
            </figcaption>
            <div class="drawing">{drawing.into_any()}</div>
        </figure>
    }
}
