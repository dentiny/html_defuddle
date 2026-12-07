//! Port of `standardize.ts` -- standardizeDropCaps (lines 627-657).
//!
//! The Economist and friends mark a drop cap up as
//! `<span data-caps="initial">T</span><small>HE REST</small>`, usually with a source newline
//! between the two tags. Flattened, that reads "T HE REST"; merging the pair into a single text
//! node restores "THE REST".

use dom_query::{Matcher, NodeRef, Selection};
use std::sync::LazyLock;

use crate::dom::{compile, tag_name, unwrap_element};

/// Compiled once per process. Unlike the generated selector tables, this one is a literal: if it
/// ever stops parsing that is a bug in the port, not a table outrunning the engine.
static DROP_CAP: LazyLock<Matcher> = LazyLock::new(|| {
    compile(r#"span[data-caps="initial"]"#).expect("the drop-cap selector must compile")
});

/// Merge drop cap elements into their surrounding text.
///
/// Scans `element`'s descendants for `span[data-caps="initial"]`. A cap whose next *element*
/// sibling is a `<small>` is replaced -- along with that `<small>` -- by one text node holding
/// both their texts; every other cap is unwrapped. When at least one cap was found, `element`'s
/// subtree is normalized afterwards, as upstream does.
///
/// Returns the number of drop-cap spans handled.
pub fn standardize_drop_caps(element: &NodeRef<'_>) -> usize {
    // Upstream's `Array.from(querySelectorAll(...))`: the list is snapshotted before any
    // mutation, and each entry re-checked for a parent because an earlier iteration may have
    // detached it. `select_matcher` on a Selection is descendants-only, like querySelectorAll,
    // so `element` itself is never a candidate even if it carries the attribute.
    let caps: Vec<NodeRef<'_>> = Selection::from(*element)
        .select_matcher(&DROP_CAP)
        .nodes()
        .to_vec();
    let mut count = 0usize;

    for span in caps {
        if span.parent().is_none() {
            continue;
        }

        // `nextElementSibling`, not `nextSibling`: the whitespace between the two tags is
        // precisely what produces "T HE REST", so it must not be allowed to break the pairing.
        match span.next_element_sibling() {
            Some(small) if tag_name(&small) == "small" => {
                let initial = span.text();
                let rest = small.text();
                let mut merged = String::with_capacity(initial.len() + rest.len());
                merged.push_str(&initial);
                merged.push_str(&rest);

                if merged.is_empty() {
                    // `replace_with_html("")` merges no nodes and would therefore leave the span
                    // standing. Upstream inserts an empty text node and removes the span; an
                    // empty text node serializes to nothing, so dropping the span is that tree.
                    span.remove_from_parent();
                } else {
                    // There is no `createTextNode` on this API, so the text is round-tripped
                    // through the fragment parser: escaped going in, decoded back to the same
                    // string coming out. `replace_with_html` fuses upstream's
                    // `insertBefore(merged, span)` and `span.remove()` into one step -- and,
                    // like `Element.remove()`, it leaves the span's own children attached to the
                    // now-detached span, so a cap nested inside this one still has a parent on
                    // its own iteration and is still counted, exactly as upstream.
                    span.replace_with_html(escape_text(&merged).as_str());
                }
                // Upstream removes `next` before `span`; the two are siblings, so the order
                // makes no difference to the resulting tree.
                small.remove_from_parent();
            }
            _ => unwrap_element(&span),
        }
        count += 1;
    }

    if count > 0 {
        normalize(element);
    }
    count
}

/// HTML-escape text destined for the fragment parser.
///
/// `&` first, or the ampersands introduced by the later replacements would be escaped twice.
fn escape_text(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

/// `Node.normalize()` over `element`'s subtree: merge adjacent text nodes, drop empty ones.
///
/// `dom_query` has no equivalent, and this is not decoration -- the merge above leaves exactly
/// the adjacency upstream normalizes away ("a", "THE REST", "b" as three siblings of one `<p>`).
/// It is invisible in serialization, but later passes that count or inspect child nodes see the
/// difference, so it is ported rather than skipped.
fn normalize(element: &NodeRef<'_>) {
    let mut parents = vec![*element];
    parents.extend(element.descendants().into_iter().filter(|n| n.is_element()));

    for parent in parents {
        let mut run: Vec<NodeRef<'_>> = Vec::new();
        // `children()` is a snapshot, so the removals inside `flush_text_run` are safe here;
        // the live iterator would hold a borrow of the tree and panic on the first mutation.
        for child in parent.children() {
            if child.is_text() {
                run.push(child);
            } else {
                flush_text_run(&mut run);
            }
        }
        flush_text_run(&mut run);
    }
}

/// Collapse one run of adjacent text nodes into its first member, emptying `run`.
fn flush_text_run(run: &mut Vec<NodeRef<'_>>) {
    if run.is_empty() {
        return;
    }

    let mut merged = String::new();
    for node in run.iter() {
        merged.push_str(&node.text());
    }

    if merged.is_empty() {
        // A normalized subtree holds no empty text nodes at all, not even isolated ones.
        for node in run.iter() {
            node.remove_from_parent();
        }
    } else if run.len() > 1 {
        run[0].set_text(merged.as_str());
        for node in run.iter().skip(1) {
            node.remove_from_parent();
        }
    }

    run.clear();
}

#[cfg(test)]
mod tests {
    use super::*;
    use dom_query::Document;

    /// `body` inside the content root the function is called on.
    fn fixture(body: &str) -> Document {
        Document::from(format!(r#"<div id="main">{body}</div>"#))
    }

    fn run(doc: &Document) -> usize {
        standardize_drop_caps(&doc.select("#main").nodes()[0])
    }

    #[test]
    fn merges_the_initial_into_the_following_small() {
        let doc =
            fixture(r#"<p><span data-caps="initial">T</span><small>HE ECONOMIST</small> says</p>"#);
        assert_eq!(run(&doc), 1);
        let html = doc.html();
        assert!(
            !html.contains("data-caps") && !html.contains("<small>"),
            "{html}"
        );
        assert!(html.contains("<p>THE ECONOMIST says</p>"), "{html}");
    }

    #[test]
    fn whitespace_between_the_span_and_the_small_does_not_stop_the_merge() {
        // The case the function exists for, and the one a naive `next_sibling()` port fails: the
        // source newline is a text node, so only `nextElementSibling` reaches the `<small>`.
        // Note too that upstream removes only the span and the small -- that newline survives,
        // after the merged text rather than inside it.
        let doc = fixture("<p><span data-caps=\"initial\">T</span>\n<small>HE REST</small></p>");
        assert_eq!(run(&doc), 1);
        let p = doc.select("p").nodes()[0];
        assert_eq!(p.text().as_ref(), "THE REST\n");
    }

    #[test]
    fn unwraps_a_cap_with_no_small_after_it() {
        let doc = fixture(r#"<p><span data-caps="initial">T</span>he rest</p>"#);
        assert_eq!(run(&doc), 1);
        let html = doc.html();
        assert!(html.contains("<p>The rest</p>"), "{html}");
    }

    #[test]
    fn only_a_small_triggers_the_merge() {
        // `next.tagName === 'SMALL'` is an exact test: any other element takes the unwrap branch,
        // which keeps that element's own markup.
        let doc = fixture(r#"<p><span data-caps="initial">T</span><em>he rest</em></p>"#);
        assert_eq!(run(&doc), 1);
        let html = doc.html();
        assert!(html.contains("<p>T<em>he rest</em></p>"), "{html}");
    }

    #[test]
    fn normalizes_the_text_nodes_the_merge_leaves_behind() {
        let doc = fixture(r#"<p>a<span data-caps="initial">T</span><small>HE</small>b</p>"#);
        assert_eq!(run(&doc), 1);
        let p = doc.select("p").nodes()[0];
        assert_eq!(p.text().as_ref(), "aTHEb");
        assert_eq!(
            p.children().len(),
            1,
            "normalize() must leave one text node"
        );
    }

    #[test]
    fn a_cap_nested_in_a_merged_cap_is_still_visited() {
        // Upstream reads the outer span's textContent and then removes the span, which leaves the
        // inner span parented to the detached outer one -- `!span.parentNode` is false, so the
        // inner cap is processed (harmlessly, off-tree) and counted. A port that rebuilt the
        // outer span's contents instead of detaching it would orphan the inner cap and report 1.
        let doc = fixture(concat!(
            r#"<p><span data-caps="initial">A<span data-caps="initial">B</span></span>"#,
            "<small>C</small></p>",
        ));
        assert_eq!(run(&doc), 2);
        let html = doc.html();
        assert!(html.contains("<p>ABC</p>"), "{html}");
    }

    #[test]
    fn text_with_markup_characters_survives_the_merge() {
        // The merged text is round-tripped through the fragment parser, so anything that looks
        // like markup must be escaped going in and come back out unchanged.
        let doc = fixture(concat!(
            r#"<p><span data-caps="initial">A &amp; B</span>"#,
            "<small>&lt;C&gt;</small></p>",
        ));
        assert_eq!(run(&doc), 1);
        let p = doc.select("p").nodes()[0];
        assert_eq!(p.text().as_ref(), "A & B<C>");
    }

    #[test]
    fn leaves_a_document_without_drop_caps_alone() {
        let doc = fixture("<p>plain <small>text</small></p>");
        let before = doc.html().to_string();
        assert_eq!(run(&doc), 0);
        assert_eq!(doc.html().to_string(), before);
    }
}
