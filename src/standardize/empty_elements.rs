//! Port of `standardize.ts` -- removeEmptyElements (lines 957-1006).
//!
//! The pass deletes elements that carry no visible content, scoped to one element's subtree.
//! Three details carry the behaviour and are easy to lose in translation:
//!
//! * **Reverse document order is the algorithm, not an optimisation.** A parent only looks empty
//!   once its empty children are gone, and upstream gets the cascade in a single pass by walking
//!   `querySelectorAll('*')` backwards. In document order the same input leaves empty wrappers
//!   standing.
//! * **`<br>` children do not count as content**, so a `<div><br></div>` goes -- even though `br`
//!   itself is in `ALLOWED_EMPTY_ELEMENTS` and would never be removed on its own.
//! * **Non-breaking spaces do count as content.** JavaScript's `trim()` strips U+00A0, so upstream
//!   tests for it separately; Rust's `str::trim` strips it too (U+00A0 has the White_Space
//!   property), which is why the explicit check is kept here rather than dropped as redundant.

use dom_query::NodeRef;
use std::collections::HashSet;
use std::sync::LazyLock;

use crate::constants::ALLOWED_EMPTY_ELEMENTS;
use crate::dom::tag_name;

/// Upstream holds this table as a `Set` and does a lookup per element; so do we.
static ALLOWED_EMPTY: LazyLock<HashSet<&'static str>> =
    LazyLock::new(|| ALLOWED_EMPTY_ELEMENTS.iter().copied().collect());

/// True when `el` holds nothing worth keeping, by defuddle's definition.
fn is_empty_element(el: &NodeRef<'_>) -> bool {
    let tag = tag_name(el);
    if ALLOWED_EMPTY.contains(tag.as_str()) {
        return false;
    }

    // Special case: divs that only contain spans with commas -- author-list and tag-list
    // scaffolding left behind once the names themselves have been removed.
    //
    // Surprise, ported as-is: the test looks only at *element* children, so a div whose direct
    // text is real content is still declared empty if every element child is a comma span.
    // `<div>Hello<span>,</span></div>` is removed, "Hello" included.
    if tag == "div" {
        let children = el.element_children();
        if !children.is_empty() {
            let mut all_comma_spans = true;
            for child in &children {
                if tag_name(child) != "span" {
                    all_comma_spans = false;
                    break;
                }
                let text = child.text();
                let content = text.trim();
                // The `!= " "` arm is upstream's and is unreachable -- `content` has already been
                // trimmed, so it can never be a lone space. Kept so the predicate matches
                // upstream line for line.
                if content != "," && !content.is_empty() && content != " " {
                    all_comma_spans = false;
                    break;
                }
            }
            if all_comma_spans {
                return true;
            }
        }
    }

    let text_content = el.text();
    if !text_content.trim().is_empty() || text_content.contains('\u{00A0}') {
        return false;
    }

    let child_nodes = el.children();
    if child_nodes.is_empty() {
        return true;
    }
    for node in &child_nodes {
        if node.is_element() && tag_name(node) == "br" {
            continue;
        }
        // Anything that is neither a `<br>` nor a text node keeps the element alive. Comments
        // land here: `<div><!-- ad slot --></div>` survives, despite its empty text content.
        if !node.is_text() {
            return false;
        }
        let node_text = node.text();
        if !node_text.trim().is_empty() || node_text.contains('\u{00A0}') {
            return false;
        }
    }
    true
}

/// Remove empty elements from `element`'s subtree, deepest first.
///
/// `element` itself is never considered -- upstream scopes the pass with
/// `element.querySelectorAll('*')`, which yields descendants only. Elements in
/// `ALLOWED_EMPTY_ELEMENTS` (`img`, `br`, `td`, SVG shapes, ...) are always kept.
///
/// Returns the number of elements removed.
pub fn remove_empty_elements(element: &NodeRef<'_>) -> usize {
    // `descendants()` is pre-order over every node; filtering to elements is exactly
    // `querySelectorAll('*')`, without compiling and running a `*` matcher per node. Upstream
    // snapshots the list with `Array.from` before mutating, and so does this -- the collected
    // `Vec` is the same snapshot, so removals below cannot disturb the walk.
    let all_elements: Vec<NodeRef<'_>> = element
        .descendants()
        .into_iter()
        .filter(|n| n.is_element())
        .collect();

    let mut removed_count = 0;
    for el in all_elements.iter().rev() {
        // The parent check is upstream's guard against acting on a node already detached by an
        // earlier iteration. Reverse order means descendants are visited before their ancestors,
        // so it should never fire; `remove_from_parent` clears `parent`, so it is a faithful
        // stand-in for `el.parentNode` if it ever does.
        if el.parent().is_some() && is_empty_element(el) {
            el.remove_from_parent();
            removed_count += 1;
        }
    }

    removed_count
}

#[cfg(test)]
mod tests {
    use super::*;
    use dom_query::Document;

    fn body(html: &str) -> Document {
        Document::from(&format!("<body>{html}</body>")[..])
    }

    fn run(doc: &Document) -> usize {
        remove_empty_elements(&doc.select("body").nodes()[0])
    }

    #[test]
    fn removes_empty_elements_but_keeps_the_allowed_ones() {
        let doc = body(r#"<p></p><span>   </span><img src="x"><hr><input><p>keep</p>"#);
        assert_eq!(run(&doc), 2);
        let html = doc.html();
        assert!(html.contains("<img"), "img is allowed-empty: {html}");
        assert!(html.contains("<hr"), "hr is allowed-empty: {html}");
        assert!(html.contains("<input"), "input is allowed-empty: {html}");
        assert!(html.contains("keep"));
    }

    #[test]
    fn cascades_deepest_first_in_one_pass() {
        // The case a document-order port fails: only the innermost span looks empty on the first
        // visit, so forward iteration leaves both wrapper divs behind.
        let doc = body(r#"<div id="outer"><div id="inner"><span></span></div></div><p>x</p>"#);
        assert_eq!(run(&doc), 3);
        let html = doc.html();
        assert!(!html.contains("outer") && !html.contains("inner"), "{html}");
        assert!(html.contains("<p>x</p>"));
    }

    #[test]
    fn keeps_elements_whose_only_content_is_a_non_breaking_space() {
        // Rust's trim strips U+00A0 just as JavaScript's does, so the explicit NBSP test is what
        // keeps these -- a port that only checked `trim().is_empty()` would delete them.
        let doc = body("<p>\u{00A0}</p><span>\u{00A0}</span><p></p>");
        assert_eq!(run(&doc), 1, "only the genuinely empty p goes");
        assert_eq!(doc.select("p").nodes().len(), 1);
        assert_eq!(doc.select("span").nodes().len(), 1);
    }

    #[test]
    fn treats_br_children_as_non_content() {
        let doc = body(r#"<div id="spacer"><br><br></div>"#);
        assert_eq!(run(&doc), 1, "the div goes, taking its brs with it");
        assert!(!doc.html().contains("spacer"));
    }

    #[test]
    fn a_comment_child_keeps_the_element() {
        let doc = body(r#"<div id="slot"><!-- ad --></div>"#);
        assert_eq!(run(&doc), 0);
        assert!(doc.html().contains("slot"));
    }

    #[test]
    fn removes_divs_of_comma_spans() {
        let doc = body(r#"<div id="authors"><span>,</span><span> </span></div>"#);
        // Two removals, not three: the blank span is removed on its own, then the div goes and
        // takes the comma span with it without the comma span ever being counted.
        assert_eq!(run(&doc), 2);
        assert!(!doc.html().contains("authors"));
    }

    #[test]
    fn comma_span_divs_are_removed_even_with_stray_text() {
        // Upstream's special case inspects element children only, so the div's own text node is
        // never consulted and "Hello" is collateral damage. Ported deliberately.
        let doc = body(r#"<div id="d">Hello<span>,</span></div>"#);
        assert_eq!(run(&doc), 1);
        let html = doc.html();
        assert!(
            !html.contains("Hello"),
            "upstream drops the text too: {html}"
        );
    }

    #[test]
    fn a_div_of_spans_with_real_text_survives() {
        let doc = body(r#"<div id="d"><span>Ada</span><span>,</span><span>Grace</span></div>"#);
        assert_eq!(run(&doc), 0);
        assert!(doc.html().contains("Ada") && doc.html().contains("Grace"));
    }

    #[test]
    fn the_scope_element_is_never_removed() {
        let doc = body(r#"<div id="scope"><p></p></div>"#);
        let scope = doc.select("#scope").nodes()[0];
        assert_eq!(remove_empty_elements(&scope), 1);
        assert!(
            doc.html().contains("scope"),
            "scope survives its emptied subtree"
        );
    }
}
