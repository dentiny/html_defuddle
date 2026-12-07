//! Port of `standardize.ts` -- `unwrapBareSpans` (lines 699-725).
//!
//! A `<span>` with no attributes at all carries neither styling hook nor semantics, so it is pure
//! markup noise in the simplified output. Note the test is the *attribute count*, not the class
//! attribute: `<span class="">` and `<span data-x="1">` both survive, which is what keeps syntax
//! highlighting and inline annotations intact.
//!
//! Upstream's `logDebug(_debug, 'Unwrapped bare spans:', n)` is a return value here, as in the
//! other ported passes.

use dom_query::{Matcher, NodeRef, Selection};
use std::sync::LazyLock;

use crate::dom::compile;

static SPAN: LazyLock<Option<Matcher>> = LazyLock::new(|| compile("span"));

/// Replace every attribute-less `<span>` inside `element` with its children.
///
/// Spans carrying any attribute are left alone, as is `element` itself even when it is a bare
/// span -- upstream searches `element.querySelectorAll('span')`, which never returns the root.
/// Text nodes left adjacent by the unwrapping are merged afterwards.
///
/// Returns the number of spans unwrapped.
pub fn unwrap_bare_spans(element: &NodeRef<'_>) -> usize {
    let Some(matcher) = SPAN.as_ref() else {
        return 0;
    };

    // Upstream materialises the NodeList and reverses it, so the walk sees the deepest spans
    // first. Collecting up front is required here for a second reason: `select_matcher`'s
    // iterator holds a `RefCell` borrow of the arena, and mutating the tree while it is live
    // would panic rather than merely fail to compile. `Selection` collects, releasing the borrow.
    let spans = Selection::from(*element).select_matcher(matcher);
    let mut unwrapped = 0usize;

    for span in spans.nodes().iter().rev() {
        // Upstream tests `span.parentNode` twice, before and after reading it into `parent`; the
        // second test is unreachable. One check here, same effect. Detached spans are possible in
        // principle only -- unwrapping promotes descendants rather than orphaning them -- but the
        // guard is upstream's and costs nothing.
        if span.parent().is_none() {
            continue;
        }
        if !span.attrs().is_empty() {
            continue;
        }

        // Deliberately not `crate::dom::unwrap_element`: it goes through `unwrap_node`, which
        // declines when the span's parent is a non-element or is itself parentless. Upstream's
        // `insertBefore` loop has no such precondition, and the difference is observable for a
        // span sitting directly under a fragment root.
        while let Some(child) = span.first_child() {
            span.insert_before(&child.id);
        }
        span.remove_from_parent();
        unwrapped += 1;
    }

    // Conditional in upstream too: with nothing unwrapped there are no new text-node seams, and
    // normalising anyway would rewrite text nodes this pass never touched.
    //
    // `dom_query`'s `normalize` folds a run of text nodes into the *last* of the run while the
    // DOM's folds into the first. Both drop empty text nodes and both recurse, so the resulting
    // tree and serialisation are identical; only node identity differs, which nothing downstream
    // depends on.
    if unwrapped > 0 {
        element.normalize();
    }

    unwrapped
}

#[cfg(test)]
mod tests {
    use super::*;
    use dom_query::Document;

    #[test]
    fn unwraps_a_bare_span() {
        let doc = Document::from(r#"<body><p>Hello <span>world</span>!</p></body>"#);
        let body = doc.body().unwrap();
        assert_eq!(unwrap_bare_spans(&body), 1);
        let html = doc.html();
        assert!(html.contains("Hello world!"), "{html}");
        assert!(!html.contains("<span"), "{html}");
    }

    #[test]
    fn keeps_a_span_carrying_any_attribute() {
        // The naive test is "no class / no style"; upstream's is `attributes.length > 0`, so an
        // empty class attribute is still an attribute and the span stays.
        let doc = Document::from(
            r#"<body><p><span class="">a</span><span data-x="1">b</span>
               <span style="color:red">c</span></p></body>"#,
        );
        let body = doc.body().unwrap();
        assert_eq!(unwrap_bare_spans(&body), 0);
        assert_eq!(doc.select("span").nodes().len(), 3);
    }

    #[test]
    fn merges_the_text_nodes_it_leaves_behind() {
        // The case a port without `normalize()` fails: the serialisation looks right, but the
        // paragraph is left holding three adjacent text nodes instead of one.
        let doc = Document::from(r#"<body><p id="p">a<span>b</span>c</p></body>"#);
        let body = doc.body().unwrap();
        assert_eq!(unwrap_bare_spans(&body), 1);
        let p = doc.select("#p").nodes()[0];
        assert_eq!(p.children().len(), 1, "adjacent text nodes must be merged");
        assert_eq!(p.text().to_string(), "abc");
    }

    #[test]
    fn nested_bare_spans_collapse_in_one_pass() {
        let doc =
            Document::from(r#"<body><div id="d"><span><span>deep</span></span></div></body>"#);
        let body = doc.body().unwrap();
        assert_eq!(unwrap_bare_spans(&body), 2);
        let d = doc.select("#d").nodes()[0];
        assert_eq!(d.text().to_string(), "deep");
        assert_eq!(d.children().len(), 1);
    }

    #[test]
    fn unwraps_a_bare_span_nested_in_an_attributed_one() {
        let doc = Document::from(r#"<body><span class="k">a<span>b</span></span></body>"#);
        let body = doc.body().unwrap();
        assert_eq!(unwrap_bare_spans(&body), 1);
        let keeper = doc.select("span.k").nodes()[0];
        assert_eq!(keeper.text().to_string(), "ab");
        assert_eq!(keeper.children().len(), 1);
    }

    #[test]
    fn never_unwraps_the_element_it_is_called_on() {
        // `querySelectorAll` excludes the root, so a bare span passed in as the content element
        // survives however bare it is.
        let doc = Document::from(r#"<body><span id="root">x</span></body>"#);
        let root = doc.select("#root").nodes()[0];
        assert_eq!(unwrap_bare_spans(&root), 0);
        assert!(doc.html().contains(r#"<span id="root">x</span>"#));
    }

    #[test]
    fn leaves_a_document_without_bare_spans_untouched() {
        let doc = Document::from(r#"<body><p>plain <em>text</em></p></body>"#);
        let before = doc.html().to_string();
        let body = doc.body().unwrap();
        assert_eq!(unwrap_bare_spans(&body), 0);
        assert_eq!(doc.html().to_string(), before);
    }
}
