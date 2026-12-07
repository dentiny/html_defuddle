//! Port of `standardize.ts` -- `removeOrphanedDividers` (lines 362-407).
//!
//! Three passes over one element, in upstream's order: drop `<hr>` at the very start, drop `<hr>`
//! at the very end, then collapse runs of consecutive `<hr>`. All three step over whitespace-only
//! text nodes, which is the whole difficulty -- pretty-printed HTML puts a newline between every
//! pair of siblings, so a run of dividers is almost never a run of *adjacent* nodes.
//!
//! Only the first two passes are anchored to `element`'s own child list; the collapse pass runs
//! over every `<hr>` in the subtree. A divider leading a nested `<section>` is therefore kept,
//! which is upstream's behaviour and not an oversight in the port.

use dom_query::{Matcher, NodeRef, Selection};
use std::sync::LazyLock;

use crate::dom::{compile, tag_name};

static HR: LazyLock<Option<Matcher>> = LazyLock::new(|| compile("hr"));

/// True for a text node that is empty or all whitespace.
///
/// Rust's `trim` and JavaScript's agree on Unicode `White_Space`; they part company only on
/// U+FEFF, which JS trims and Rust does not, so a stray BOM between two dividers would stop the
/// scan here and not upstream. Not worth special-casing.
fn is_blank_text(node: &NodeRef<'_>) -> bool {
    node.is_text() && node.text().trim().is_empty()
}

/// True for an `<hr>` element.
///
/// [`tag_name`] is empty for non-elements, so this subsumes upstream's separate `isElement`
/// guard. Upstream also tests `tagName === 'HR'` in the third pass and `toLowerCase() === 'hr'`
/// in the first two; for the HTML-namespaced elements html5ever produces those are one test.
fn is_hr(node: &NodeRef<'_>) -> bool {
    tag_name(node) == "hr"
}

/// Remove orphaned `<hr>` dividers from `element`.
///
/// Strips dividers that lead or trail the element's content and collapses each run of
/// consecutive dividers down to the first. Whitespace-only text nodes are stepped over and left
/// in place. Mutates the tree; returns nothing, as upstream does.
pub fn remove_orphaned_dividers(element: &NodeRef<'_>) {
    // Leading <hr> elements (skipping whitespace text nodes).
    loop {
        let mut node = element.first_child();
        while node.is_some_and(|n| is_blank_text(&n)) {
            node = node.and_then(|n| n.next_sibling());
        }
        match node {
            Some(n) if is_hr(&n) => n.remove_from_parent(),
            _ => break,
        }
    }

    // Trailing <hr> elements (skipping whitespace text nodes).
    loop {
        let mut node = element.last_child();
        while node.is_some_and(|n| is_blank_text(&n)) {
            node = node.and_then(|n| n.prev_sibling());
        }
        match node {
            Some(n) if is_hr(&n) => n.remove_from_parent(),
            _ => break,
        }
    }

    let Some(hr) = HR.as_ref() else { return };

    // Collapse consecutive <hr> elements (skipping whitespace text nodes between them).
    //
    // `select_matcher` collects eagerly, which is what upstream relies on: `querySelectorAll`
    // hands back a static list, and entries removed during the walk are recognised later by
    // their missing parent rather than vanishing from the list.
    let dividers = Selection::from(*element).select_matcher(hr);
    for divider in dividers.nodes() {
        if divider.parent().is_none() {
            continue;
        }
        let mut node = divider.next_sibling();
        while let Some(n) = node {
            if is_blank_text(&n) {
                node = n.next_sibling();
                continue;
            }
            if is_hr(&n) {
                // The successor has to be read before the removal: `remove_from_parent` clears
                // the node's own sibling links, so asking a detached node for `next_sibling`
                // yields `None` and the rest of the run would survive. Upstream captures `next`
                // first for the same reason.
                let next = n.next_sibling();
                n.remove_from_parent();
                node = next;
                continue;
            }
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dom_query::Document;

    fn dividers_left(doc: &Document) -> usize {
        doc.select("hr").nodes().len()
    }

    #[test]
    fn trims_leading_and_trailing_dividers_across_whitespace() {
        let doc = Document::from(
            r#"<body><div id="c">
                 <hr>
                 <hr>
                 <p>a</p>
                 <hr>
                 <p>b</p>
                 <hr>
               </div></body>"#,
        );
        let el = doc.select("#c").nodes()[0];
        remove_orphaned_dividers(&el);
        assert_eq!(
            dividers_left(&doc),
            1,
            "only the divider between a and b survives"
        );
        assert!(doc.html().contains("<p>a</p>") && doc.html().contains("<p>b</p>"));
    }

    #[test]
    fn collapses_a_run_of_three_separated_by_newlines() {
        // The case a naive port fails twice over: without the whitespace skip all three survive,
        // and removing a divider before reading its successor leaves two of the three.
        let doc = Document::from(
            r#"<body><div id="c"><p>a</p>
<hr>
<hr>
<hr>
<p>b</p></div></body>"#,
        );
        let el = doc.select("#c").nodes()[0];
        remove_orphaned_dividers(&el);
        assert_eq!(dividers_left(&doc), 1);
    }

    #[test]
    fn a_comment_stops_the_leading_trim() {
        // Surprising but upstream's: the skip loop advances over text nodes only, and a comment
        // is not an element, so the divider behind it is never reached.
        let doc = Document::from(r#"<body><div id="c"><!-- ad slot --><hr><p>a</p></div></body>"#);
        let el = doc.select("#c").nodes()[0];
        remove_orphaned_dividers(&el);
        assert_eq!(dividers_left(&doc), 1);
    }

    #[test]
    fn non_whitespace_text_stops_both_trims() {
        let doc = Document::from(r#"<body><div id="c">intro<hr><p>a</p><hr>outro</div></body>"#);
        let el = doc.select("#c").nodes()[0];
        remove_orphaned_dividers(&el);
        assert_eq!(dividers_left(&doc), 2);
    }

    #[test]
    fn trims_only_the_elements_own_edges_but_collapses_the_whole_subtree() {
        let doc = Document::from(
            r#"<body><div id="c"><section><hr><p>a</p><hr><hr></section></div></body>"#,
        );
        let el = doc.select("#c").nodes()[0];
        remove_orphaned_dividers(&el);
        // The nested leading divider is out of reach of the trims; the nested pair still
        // collapses, and the already-removed member is skipped by the missing-parent guard.
        assert_eq!(dividers_left(&doc), 2);
    }

    #[test]
    fn removes_a_divider_that_is_the_only_content() {
        let doc = Document::from(r#"<body><div id="c"> <hr> </div></body>"#);
        let el = doc.select("#c").nodes()[0];
        remove_orphaned_dividers(&el);
        assert_eq!(dividers_left(&doc), 0);
    }
}
