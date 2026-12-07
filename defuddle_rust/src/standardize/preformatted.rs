//! Port of `standardize.ts` -- wrapPreformattedCode (lines 262-277).
//!
//! A `<code>` carrying `white-space: pre` inline is a code *block* wearing inline-code markup.
//! Wrapping it in a `<pre>` is what makes the rest of the pipeline treat it as a block: the
//! passes that strip attributes, flatten wrappers and collapse whitespace all key off `pre`,
//! and without the wrapper a listing loses its line breaks.

use dom_query::{Matcher, NodeRef, Selection};
use regex::Regex;
use std::sync::LazyLock;

use crate::dom::{closest_match, compile};

static CODE: LazyLock<Option<Matcher>> = LazyLock::new(|| compile("code"));
static PRE: LazyLock<Option<Matcher>> = LazyLock::new(|| compile("pre"));

/// Upstream's `/white-space\s*:\s*pre/`, kept exactly as loose as the original.
///
/// Unanchored, so it also fires on `pre-wrap` and `pre-line` -- and on `white-space:prefoo`, or
/// on the substring inside some longer declaration. Case-sensitive, with no `i` flag, so an
/// uppercase `WHITE-SPACE: PRE` is valid CSS that upstream misses. Both are ported as-is.
///
/// Rust's `\s` is Unicode `White_Space` where JavaScript's also admits U+FEFF; a byte-order mark
/// between the property and its colon is not a case that occurs.
static WHITE_SPACE_PRE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"white-space\s*:\s*pre").unwrap());

/// Wraps `<code>` descendants styled `white-space: pre` in a `<pre>` so they read as code blocks.
///
/// `element` is the content root; only its descendants are examined, mirroring upstream's
/// `element.querySelectorAll('code')`. A `<code>` that already has a `<pre>` ancestor -- including
/// one created earlier in this same call -- is left alone. Returns the number wrapped.
pub fn wrap_preformatted_code(element: &NodeRef<'_>) -> usize {
    let (Some(code_matcher), Some(pre_matcher)) = (CODE.as_ref(), PRE.as_ref()) else {
        return 0;
    };

    // Snapshotted up front, as upstream's `Array.from`, but each element is still tested and
    // wrapped before the next is looked at. This deliberately is *not* the collect-then-mutate
    // shape used elsewhere in the crate: the `closest('pre')` test has to see wrappers made by
    // earlier iterations, which is what stops nested `<code>` elements being wrapped twice.
    let code_elements: Vec<NodeRef<'_>> = Selection::from(*element)
        .select_matcher(code_matcher)
        .nodes()
        .to_vec();

    let mut wrapped = 0;
    for code in code_elements {
        if closest_match(&code, pre_matcher).is_some() {
            continue;
        }

        let style = code.attr("style").unwrap_or_default();
        if !WHITE_SPACE_PRE.is_match(&style) {
            continue;
        }

        let Some(parent) = code.parent() else {
            // Upstream's `code.parentNode?.insertBefore` silently no-ops for a parentless node
            // and then appends the code into a `<pre>` that is itself detached -- invisible in
            // the output either way, and unreachable besides, since everything
            // `querySelectorAll` returns has a parent.
            continue;
        };

        // Upstream calls `doc.createElement('pre')` and attaches the wrapper afterwards. There is
        // no detached-element constructor here, so the `<pre>` is parsed into the tree as the
        // parent's last child and moved into place immediately; `append_html` appends the
        // fragment's nodes in order, which makes the new element the last child. The two moves
        // that follow are upstream's two statements, in upstream's order.
        parent.append_html("<pre></pre>");
        let Some(pre) = parent.last_child() else {
            continue;
        };
        code.insert_before(&pre.id);
        pre.append_child(&code.id);
        wrapped += 1;
    }

    wrapped
}

#[cfg(test)]
mod tests {
    use super::*;
    use dom_query::Document;

    /// Runs the pass over `<body>` and returns the serialized document plus the wrap count.
    fn wrap(html: &str) -> (String, usize) {
        let doc = Document::from(html);
        let body = doc.body().expect("body");
        let n = wrap_preformatted_code(&body);
        (doc.html().to_string(), n)
    }

    #[test]
    fn wraps_inline_styled_code_in_place() {
        let (html, n) =
            wrap(r#"<body><p>x</p><code style="white-space: pre">fn main()</code></body>"#);
        assert_eq!(n, 1);
        assert!(
            html.contains("<p>x</p><pre><code"),
            "wrapper goes where the code was: {html}"
        );
        assert!(
            html.contains("fn main()</code></pre>"),
            "code moves inside the wrapper: {html}"
        );
    }

    #[test]
    fn leaves_code_that_is_already_in_a_pre() {
        let (html, n) = wrap(r#"<body><pre><code style="white-space: pre">x</code></pre></body>"#);
        assert_eq!(n, 0);
        assert_eq!(
            html.matches("<pre>").count(),
            1,
            "no second wrapper: {html}"
        );
    }

    #[test]
    fn leaves_code_without_the_declaration() {
        let (html, n) = wrap(r#"<body><code>x</code><code style="color: red">y</code></body>"#);
        assert_eq!(n, 0);
        assert!(!html.contains("<pre"), "{html}");
    }

    #[test]
    fn wrapping_an_outer_code_suppresses_the_nested_one() {
        // The case a collect-then-mutate port gets wrong. Upstream tests `closest('pre')` inside
        // the loop, so by the time the inner `<code>` is reached the wrapper just built around
        // the outer one is already its ancestor and it is skipped. Collect every qualifying
        // element first and both get wrapped, producing `<pre><code><pre><code>`.
        let (html, n) = wrap(
            r#"<body><code style="white-space:pre">outer
               <code style="white-space:pre">inner</code></code></body>"#,
        );
        assert_eq!(n, 1, "only the outer code is wrapped: {html}");
        assert_eq!(
            html.matches("<pre>").count(),
            1,
            "exactly one wrapper: {html}"
        );
    }

    #[test]
    fn matches_upstream_regex_exactly_including_its_blind_spots() {
        // Case-sensitive and unanchored, both inherited from upstream: the uppercase
        // declaration is missed even though CSS is case-insensitive, `pre-wrap` matches even
        // though it is not `pre`, and whitespace around the colon is allowed.
        let (html, n) = wrap(
            r#"<body><code style="WHITE-SPACE: PRE">a</code>
               <code style="white-space:pre-wrap">b</code>
               <code style="white-space : pre">c</code></body>"#,
        );
        assert_eq!(n, 2, "{html}");
        assert!(
            !html.contains("a</code></pre>"),
            "uppercase is missed upstream too: {html}"
        );
        assert!(
            html.contains("b</code></pre>"),
            "pre-wrap matches upstream too: {html}"
        );
        assert!(
            html.contains("c</code></pre>"),
            "spaces around the colon match: {html}"
        );
    }

    #[test]
    fn keeps_the_code_elements_own_children_and_attributes() {
        let (html, n) = wrap(
            r#"<body><code class="lang-rs" style="white-space: pre">let <b>x</b> = 1</code></body>"#,
        );
        assert_eq!(n, 1);
        assert!(
            html.contains(r#"class="lang-rs""#),
            "attributes survive the move: {html}"
        );
        assert!(
            html.contains("<b>x</b>"),
            "children survive the move: {html}"
        );
    }

    #[test]
    fn only_descendants_of_the_given_root_are_considered() {
        let doc = Document::from(
            r#"<body><div id="main"><code style="white-space: pre">in</code></div>
               <code style="white-space: pre">out</code></body>"#,
        );
        let main = doc.select("#main").nodes()[0];
        assert_eq!(wrap_preformatted_code(&main), 1);
        let html = doc.html().to_string();
        assert!(html.contains("in</code></pre>"), "{html}");
        assert!(
            !html.contains("out</code></pre>"),
            "outside the root, untouched: {html}"
        );
    }
}
