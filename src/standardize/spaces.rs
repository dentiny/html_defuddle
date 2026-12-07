//! Port of `standardize.ts` -- `standardizeSpaces` (lines 279-307).
//!
//! One walk of the subtree replacing U+00A0 with an ordinary space in text nodes, pruned at the
//! subtrees where the exact characters are load-bearing (`pre`, `code`, SVG).
//!
//! Despite the name, upstream standardizes *only* the non-breaking space: narrow no-break
//! (U+202F), figure space (U+2007), thin space (U+2009) and the rest survive untouched. Ported
//! as-is.

use dom_query::NodeRef;

use crate::dom::{closest, tag_name};

/// Replace every non-breaking space with an ordinary space in `element`'s text nodes.
///
/// `pre`, `code` and SVG subtrees are skipped whole -- upstream returns before recursing into
/// them, so a non-breaking space nested at any depth below a `<pre>` survives, and the check
/// applies to `element` itself as well (calling this on a `<code>` is a no-op). Mutates the
/// document in place and returns nothing.
pub fn standardize_spaces(element: &NodeRef<'_>) {
    // Upstream's `isSVGElement` is `closest('svg') !== null || namespaceURI === svg`, i.e. true
    // inside an SVG as well as on the `<svg>` itself. Because the walk below prunes at the first
    // `<svg>`, the only way a visited node can be *inside* one is for the root to be -- so that
    // ancestor query is hoisted here and the loop compares tag names. Same predicate, without an
    // ancestor walk per element.
    //
    // (Upstream's optional call `el.closest?.('svg')` yields `undefined` on a DOM without
    // `closest`, and `undefined !== null` is true -- so every element would read as SVG there.
    // Not reachable via a real DOM, and not reproduced.)
    if closest(element, "svg").is_some() {
        return;
    }

    // Upstream recurses. An explicit worklist keeps pathologically deep markup -- routine in
    // crawl data -- off the call stack, where overflow would abort the process rather than
    // raise. Each text node's edit is independent of every other, so visit order is unobservable.
    let mut stack = vec![*element];
    while let Some(node) = stack.pop() {
        if node.is_element() {
            let tag = tag_name(&node);
            // Note what is *not* here: `script`, `style` and `textarea` are not skipped, so a
            // non-breaking space inside a script literal is rewritten. Faithful to upstream.
            if tag == "pre" || tag == "code" || tag == "svg" {
                continue;
            }
        }

        if node.is_text() {
            let text = node.text();
            // Upstream's `newText !== text` guard, which holds exactly when a NBSP was present.
            // Testing for the character directly saves the allocation in the common case.
            if text.contains('\u{a0}') {
                let replaced = text.replace('\u{a0}', " ");
                node.set_text(replaced.as_str());
            }
        }

        // `children()` is dom_query's every-node-type child list, matching `node.childNodes`;
        // `element_children()` would drop exactly the nodes this pass exists to edit.
        stack.extend(node.children());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dom_query::Document;

    #[test]
    fn replaces_non_breaking_spaces_in_ordinary_text() {
        let doc = Document::from("<body>lead\u{a0}in<p>a\u{a0}b</p></body>");
        standardize_spaces(&doc.select("body").nodes()[0]);
        assert_eq!(doc.select("p").text().to_string(), "a b");
        assert!(!doc.select("body").text().contains('\u{a0}'));
    }

    #[test]
    fn keeps_non_breaking_spaces_nested_inside_pre_and_code() {
        // The case a naive "rewrite every descendant text node" port gets wrong: upstream
        // returns *before* recursing, so the whole subtree under a <pre> is exempt, not just
        // its immediate text.
        let doc = Document::from(
            "<body><pre><span>a\u{a0}b</span></pre><code>c\u{a0}d</code>\
             <p>e\u{a0}f</p></body>",
        );
        standardize_spaces(&doc.select("body").nodes()[0]);
        assert!(doc.select("pre").text().contains('\u{a0}'));
        assert!(doc.select("code").text().contains('\u{a0}'));
        assert_eq!(doc.select("p").text().to_string(), "e f");
    }

    #[test]
    fn keeps_non_breaking_spaces_inside_svg() {
        let doc = Document::from("<body><svg><text>a\u{a0}b</text></svg><p>c\u{a0}d</p></body>");
        standardize_spaces(&doc.select("body").nodes()[0]);
        assert!(doc.select("svg").text().contains('\u{a0}'));
        assert_eq!(doc.select("p").text().to_string(), "c d");
    }

    #[test]
    fn a_root_inside_an_svg_is_skipped_entirely() {
        // `<g>` is neither pre, code nor svg; only the ancestor test keeps it exempt.
        let doc = Document::from("<body><svg><g><text>a\u{a0}b</text></g></svg></body>");
        let g = doc.select("svg").nodes()[0].element_children()[0];
        standardize_spaces(&g);
        assert!(doc.select("svg").text().contains('\u{a0}'));
    }

    #[test]
    fn a_pre_or_code_root_is_a_no_op() {
        let doc = Document::from("<body><code>a\u{a0}b</code></body>");
        standardize_spaces(&doc.select("code").nodes()[0]);
        assert!(doc.select("code").text().contains('\u{a0}'));
    }

    #[test]
    fn leaves_every_other_unicode_space_alone() {
        // U+202F narrow no-break, U+2007 figure, U+2009 thin. Upstream's regex is /\xA0/g only.
        let doc = Document::from("<body><p>a\u{202f}b\u{2007}c\u{2009}d</p></body>");
        standardize_spaces(&doc.select("body").nodes()[0]);
        assert_eq!(
            doc.select("p").text().to_string(),
            "a\u{202f}b\u{2007}c\u{2009}d"
        );
    }

    #[test]
    fn rewrites_script_text_because_upstream_does_not_exempt_it() {
        // Surprising, and deliberate: the skip list is pre/code/SVG, so a non-breaking space in
        // a script or style body is rewritten like any other text.
        let doc = Document::from("<body><script>var a = \"x\u{a0}y\";</script></body>");
        standardize_spaces(&doc.select("body").nodes()[0]);
        let js = doc.select("script").text().to_string();
        assert!(js.contains("x y") && !js.contains('\u{a0}'));
    }

    #[test]
    fn leaves_markup_intact_when_rewriting_text() {
        let doc = Document::from(
            "<body><p>a\u{a0}&amp;\u{a0}b <em>c\u{a0}d</em></p><!-- k\u{a0}p --></body>",
        );
        standardize_spaces(&doc.select("body").nodes()[0]);
        assert_eq!(doc.select("p").text().to_string(), "a & b c d");
        // The ampersand must still be escaped on the way out, not doubled or dropped.
        assert!(doc.select("p").html().contains("&amp;"));
        // Comments are neither elements nor text nodes upstream, so they are left as found.
        assert!(doc.html().contains("k\u{a0}p"));
    }
}
