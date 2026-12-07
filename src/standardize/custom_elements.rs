//! Port of `standardize.ts` -- replaceCustomElements (lines 600-618).
//!
//! A hyphenated tag name is a custom element, and to every later pass -- block flattening, the
//! inline/block split, scoring -- an unknown tag is neither fish nor fowl. Upstream rewrites each
//! one to a bare `<div>` so the rest of the pipeline sees a block container it recognises.

use dom_query::{Matcher, NodeRef, Selection};
use std::sync::LazyLock;

use crate::constants::INLINE_ELEMENTS;
use crate::dom::{closest_match, tag_name};

// Both selectors are literals rather than table entries, so `Matcher::new` cannot fail for
// reasons outside this file -- but they are still compiled once per process, not once per call.
static ALL_ELEMENTS: LazyLock<Matcher> =
    LazyLock::new(|| Matcher::new("*").expect("`*` is a valid selector"));
static SVG: LazyLock<Matcher> =
    LazyLock::new(|| Matcher::new("svg").expect("`svg` is a valid selector"));

/// True for an element that is, or sits inside, an `<svg>` -- `isSVGElement` in `utils.ts`.
///
/// Upstream is `el.closest?.('svg') !== null || el.namespaceURI === 'http://www.w3.org/2000/svg'`,
/// and the ancestor walk is the clause that does the work: upstream's own comment says the
/// namespace test is there only because linkedom may not set `namespaceURI`. `dom_query` exposes
/// no namespace accessor, so only the ancestor walk is ported -- html5ever nests foreign content
/// faithfully, so an SVG element always has an `<svg>` ancestor-or-self to find.
///
/// Upstream's optional call is also a latent bug worth naming: where `closest` is absent,
/// `undefined !== null` is true and *every* element is declared SVG. Not reachable here.
fn is_svg_element(el: &NodeRef<'_>) -> bool {
    closest_match(el, &SVG).is_some()
}

/// Replace the custom elements (hyphenated tag names) inside `element` with plain `<div>`s.
///
/// Custom elements that are inline by convention (`relative-time`) and anything inside an `<svg>`
/// are left as they are. `element` itself is never rewritten, only its descendants. Returns the
/// number of elements replaced.
pub fn replace_custom_elements(element: &NodeRef<'_>) -> usize {
    // `querySelectorAll('*')` is descendants-only, so a custom element handed in as the content
    // root survives untouched; this port keeps that.
    let mut custom: Vec<NodeRef<'_>> = Selection::from(*element)
        .select_matcher(&ALL_ELEMENTS)
        .nodes()
        .iter()
        .copied()
        .filter(|el| {
            // Upstream tests the DOM's `tagName` for the hyphen and lowercases only for the set
            // lookup. A hyphen is case-independent, so one lowercase name serves both tests.
            let tag = tag_name(el);
            tag.contains('-') && !INLINE_ELEMENTS.contains(&tag.as_str()) && !is_svg_element(el)
        })
        .collect();

    // Upstream reverses, i.e. works deepest-and-last first. Kept for fidelity, though it cannot
    // change the outcome: rewriting an outer custom element leaves the nested ones attached (they
    // move into the replacement div), so either order replaces exactly the same set.
    custom.reverse();

    let mut replaced = 0usize;
    for el in custom {
        if el.parent().is_none() {
            continue;
        }
        // Upstream creates a fresh `<div>`, moves the children across one at a time, then calls
        // `replaceWith`. Renaming in place yields the same tree -- same position, same children in
        // the same order -- and `remove_all_attrs` reproduces the part that is easy to miss: a
        // `createElement('div')` carries none of the original attributes over. Dropping them is
        // load-bearing rather than incidental, because class and id feed the scoring and
        // partial-selector passes, so a rename that kept `class="promo-card"` would change what
        // those passes see.
        el.rename("div");
        el.remove_all_attrs();
        replaced += 1;
    }

    replaced
}

#[cfg(test)]
mod tests {
    use super::*;
    use dom_query::Document;

    #[test]
    fn rewrites_a_custom_element_to_a_div() {
        let doc =
            Document::from(r#"<body><div id="root"><my-widget><p>hi</p></my-widget></div></body>"#);
        let scope = doc.select("#root").nodes()[0];
        assert_eq!(replace_custom_elements(&scope), 1);
        let html = doc.html().to_string();
        assert!(html.contains("<div><p>hi</p></div>"), "{html}");
        assert!(!html.contains("my-widget"), "{html}");
    }

    #[test]
    fn drops_the_attributes_of_the_element_it_replaces() {
        // The naive port -- rename and stop -- passes every other test here and fails this one:
        // upstream's replacement is a brand new div, so `class`, `id` and `data-*` do not survive.
        let doc = Document::from(
            r#"<body><div id="root"><promo-card class="promo" data-x="1">t</promo-card></div>
               </body>"#,
        );
        let scope = doc.select("#root").nodes()[0];
        assert_eq!(replace_custom_elements(&scope), 1);
        let html = doc.html().to_string();
        assert!(!html.contains("class="), "{html}");
        assert!(!html.contains("data-x"), "{html}");
        assert!(html.contains("<div>t</div>"), "{html}");
    }

    #[test]
    fn leaves_inline_custom_elements_alone() {
        // `relative-time` is the one hyphenated name in INLINE_ELEMENTS: GitHub's timestamp
        // element sits mid-sentence, and turning it into a div would break the line around it.
        let doc = Document::from(
            r#"<body><div id="root"><p>on <relative-time datetime="2020">then</relative-time>
               .</p></div></body>"#,
        );
        let scope = doc.select("#root").nodes()[0];
        assert_eq!(replace_custom_elements(&scope), 0);
        assert!(doc.html().to_string().contains("relative-time"));
    }

    #[test]
    fn leaves_hyphenated_elements_inside_svg_alone() {
        let doc = Document::from(
            r#"<body><div id="root"><svg><my-shape></my-shape></svg><my-widget>w</my-widget></div>
               </body>"#,
        );
        let scope = doc.select("#root").nodes()[0];
        assert_eq!(replace_custom_elements(&scope), 1);
        let html = doc.html().to_string();
        assert!(
            html.contains("my-shape"),
            "svg internals must survive: {html}"
        );
        assert!(html.contains("<div>w</div>"), "{html}");
    }

    #[test]
    fn replaces_nested_custom_elements_at_every_level() {
        let doc = Document::from(
            r#"<body><div id="root"><x-outer><x-inner>t</x-inner></x-outer></div></body>"#,
        );
        let scope = doc.select("#root").nodes()[0];
        assert_eq!(replace_custom_elements(&scope), 2);
        assert!(doc.html().to_string().contains("<div><div>t</div></div>"));
    }

    #[test]
    fn preserves_mixed_children_in_order() {
        let doc =
            Document::from(r#"<body><div id="root"><my-box>a<b>c</b>d</my-box></div></body>"#);
        let scope = doc.select("#root").nodes()[0];
        assert_eq!(replace_custom_elements(&scope), 1);
        assert!(doc.html().to_string().contains("<div>a<b>c</b>d</div>"));
    }

    #[test]
    fn never_rewrites_the_scope_element_itself() {
        // `querySelectorAll` excludes the element it is called on, so a page whose content root
        // *is* a custom element keeps that tag.
        let doc = Document::from(r#"<body><my-root><p>hi</p></my-root></body>"#);
        let scope = doc.select("my-root").nodes()[0];
        assert_eq!(replace_custom_elements(&scope), 0);
        assert!(doc.html().to_string().contains("<my-root>"));
    }
}
