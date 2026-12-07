//! Port of `standardize.ts` — removeEmptyLines (lines 1147-1287).
//!
//! `moveWhitespaceOutside` and `isFootnoteRef` (1113-1145) live in [`super::br_elements`] and
//! are imported here, the same way this function takes them from the shared module scope in the
//! TypeScript file.
//!
//! Two of upstream's DOM calls answer differently outside a browser, and the reference
//! environment is linkedom -- the Node sidecar in `parsers/js/` and `tools/defuddle_stages.mjs`
//! both run defuddle on a linkedom document, so linkedom's answers *are* the semantics this
//! port has to match. Same argument `removals/hidden.rs` makes about `getComputedStyle`:
//!
//! * **`getComputedStyle` resolves to `null`.** linkedom's window does not implement it and
//!   defuddle's `utils.getComputedStyle` returns `null` when the method is missing, so
//!   `isBlockElement` is `false` for every element. See `IS_BLOCK_ELEMENT` below for the two
//!   things that changes.
//! * **`Node.normalize()` does nothing.** linkedom defines it as `normalize() {}`, so the port
//!   does not emulate it either. It would be close to unobservable if it did: html5ever
//!   coalesces text on parse, so the only adjacent text nodes in play are the spaces this pass
//!   inserts itself, and merging those changes neither the serialized output nor any later
//!   decision -- a space next to an element satisfies `hasSpace` whether or not it was merged
//!   into its neighbour.

use dom_query::NodeRef;
use regex::Regex;
use std::sync::LazyLock;

use crate::constants::INLINE_ELEMENTS;
use crate::dom::tag_name;
use crate::standardize::br_elements::{is_footnote_ref, move_whitespace_outside, Side};

/// The characters JavaScript's `\s` matches, as the body of a regex character class.
///
/// Rust's `\s` is `\p{White_Space}`, a different set: it adds U+0085 and drops U+FEFF. U+FEFF is
/// one of the invisible characters this whole pass is about, so the difference is not academic
/// and the class is spelled out rather than delegated to `\s`.
const JS_SPACE: &str = concat!(
    r" \t\n\x0B\x0C\r\u{A0}\u{1680}\u{2000}-\u{200A}",
    r"\u{2028}\u{2029}\u{202F}\u{205F}\u{3000}\u{FEFF}"
);

/// Text nodes upstream deletes outright: empty, or nothing but invisible characters.
///
/// Note ZWNJ (U+200C) is in this class but not in `ZERO_WIDTH` below -- see `clean_text`.
static INVISIBLE_ONLY: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[\u{200C}\u{200B}\u{200D}\u{200E}\u{200F}\u{FEFF}]*$").unwrap());

static NEWLINES: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[\n\r]+").unwrap());
static TABS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\t+").unwrap());
static REPEATED_SPACES: LazyLock<Regex> = LazyLock::new(|| Regex::new(r" {2,}").unwrap());
static SPACE_BEFORE_PUNCTUATION: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(&format!(r"[{JS_SPACE}]+([,.!?:;])")).unwrap());
static ZERO_WIDTH: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[\u{200B}\u{200D}\u{200E}\u{200F}\u{FEFF}]+").unwrap());
static REPEATED_NBSP: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\u{A0}{2,}").unwrap());

/// Whitespace-only test applied at an element's first and last child, inline variant.
static EDGE_WHITESPACE_INLINE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^[\n\r\t\u{200C}\u{200B}\u{200D}\u{200E}\u{200F}\u{FEFF}]*$").unwrap()
});

/// The same test for a block element, which also eats plain spaces and non-breaking spaces.
static EDGE_WHITESPACE_BLOCK: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^[\n\r\t \u{200C}\u{200B}\u{200D}\u{200E}\u{200F}\u{FEFF}\u{A0}]*$").unwrap()
});

/// Characters that keep a space from being inserted when the *following* node starts with one.
const NEXT_PUNCTUATION: &[char] = &[',', '.', '!', '?', ':', ';', ')', ']'];

/// Upstream's `/[,.!?:;(\[]\s*$/`: the *preceding* node ends in punctuation, bar whitespace.
static PUNCTUATION_AT_END: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(&format!(r"[,.!?:;(\[][{JS_SPACE}]*$")).unwrap());

/// Upstream's `getComputedStyle(node)?.display === 'block'`, which is never true here.
///
/// Kept as a named constant rather than deleted, because it guards three separate decisions in
/// `cleanup_empty_elements` and a reader comparing this file to the TypeScript needs to see
/// where they went. Two consequences are visible in the output and both are intended: a
/// space-only text node is *not* stripped from a `<p>`'s or `<div>`'s edges, and the
/// "space between inline children" loop runs for every element rather than only inline ones --
/// which is why a space appears between two block siblings that had none.
const IS_BLOCK_ELEMENT: bool = false;

/// Remove empty and invisible text from `element` and its subtree, in place.
///
/// Runs defuddle's two passes in order. The first collapses newlines, tabs and repeated spaces
/// inside every text node and deletes the nodes that are empty or nothing but invisible
/// characters. The second trims whitespace-only text at element edges, moves leading and
/// trailing spaces out of inline elements, and inserts a space between adjacent children that
/// would otherwise run their words together. `<pre>` and `<code>` subtrees are left untouched
/// by both.
///
/// Returns upstream's `removedCount` -- characters removed, plus one per deleted node and per
/// whitespace move. Upstream only logs it; it is returned here the way `removals/hidden.rs`
/// returns its own count.
///
/// Upstream also takes the `Document`, solely to call `createTextNode`; `dom_query` creates
/// nodes from the node being inserted next to, so there is nothing for that parameter to do.
///
/// `attach_sup_sub` is `Divergences::attach_sup_sub`: no space is inserted beside a `<sup>` or `<sub>`.
pub fn remove_empty_lines(element: &NodeRef<'_>, attach_sup_sub: bool) -> usize {
    remove_empty_text_nodes(element) + cleanup_empty_elements(element, attach_sup_sub)
}

/// Depth-first post-order over `root`'s subtree, stopping at `<pre>` and `<code>`.
///
/// Upstream recurses. Collecting first instead avoids recursing to a depth chosen by the input
/// -- a stack overflow aborts the process, where Node's equivalent throws a catchable
/// RangeError -- and it is observationally identical to interleaving: pass 1 decides each text
/// node from its own content alone, and pass 2 neither creates nor destroys elements, so
/// neither the node set nor the order can change under the mutations.
fn post_order<'a>(root: &NodeRef<'a>, elements_only: bool) -> Vec<NodeRef<'a>> {
    let mut out = Vec::new();
    let mut stack = vec![(*root, false)];

    while let Some((node, expanded)) = stack.pop() {
        if expanded {
            out.push(node);
            continue;
        }
        if node.is_element() {
            let tag = tag_name(&node);
            if tag == "pre" || tag == "code" {
                continue;
            }
        } else if elements_only {
            continue;
        }

        stack.push((node, true));
        let children = if elements_only {
            node.element_children()
        } else {
            node.children()
        };
        for child in children.into_iter().rev() {
            stack.push((child, false));
        }
    }

    out
}

/// `Node.textContent` for the node kinds the spacing loop can meet.
///
/// `NodeRef::text` reports nothing for a comment, where the DOM reports the comment's data --
/// and that data decides whether a space is inserted next to it, so it is recovered from the
/// serialized form.
fn text_content(node: &NodeRef<'_>) -> String {
    if node.is_comment() {
        let html = node.html().to_string();
        return html
            .strip_prefix("<!--")
            .and_then(|rest| rest.strip_suffix("-->"))
            .unwrap_or(&html)
            .to_string();
    }
    node.text().to_string()
}

/// Upstream's replace chain for a text node that survives.
fn clean_text(text: &str) -> String {
    let collapsed = NEWLINES.replace_all(text, " ");
    let collapsed = TABS.replace_all(&collapsed, " ");
    let collapsed = REPEATED_SPACES.replace_all(&collapsed, " ");
    // Upstream's next link, `.replace(/^[ ]+$/, ' ')`, cannot do anything: the step above has
    // already collapsed an all-spaces string to a single space, which this would replace with
    // itself. Omitted rather than transcribed, to save a scan of every text node in the page.
    let collapsed = SPACE_BEFORE_PUNCTUATION.replace_all(&collapsed, "${1}");
    // ZWNJ (U+200C) is deliberately missing from `ZERO_WIDTH`: Farsi needs it inside words. It
    // is present in `INVISIBLE_ONLY` though, so a node of nothing but ZWNJ is deleted while a
    // ZWNJ between two letters is kept. The asymmetry is upstream's and is intended.
    let collapsed = ZERO_WIDTH.replace_all(&collapsed, "");
    REPEATED_NBSP.replace_all(&collapsed, "\u{A0}").into_owned()
}

/// Pass 1: delete invisible text nodes and normalize the whitespace inside the rest.
fn remove_empty_text_nodes(element: &NodeRef<'_>) -> usize {
    let mut removed = 0;

    for node in post_order(element, false) {
        if !node.is_text() {
            continue;
        }

        let text = node.text().to_string();
        // Upstream's `!text ||` is subsumed: the class is quantified with `*`, so the pattern
        // matches the empty string too.
        if INVISIBLE_ONLY.is_match(&text) {
            node.remove_from_parent();
            removed += 1;
            continue;
        }

        let cleaned = clean_text(&text);
        if cleaned != text {
            // UTF-16 code units, because upstream counts with `String.length`. The number is
            // only ever reported, never compared against a threshold.
            removed += text
                .encode_utf16()
                .count()
                .saturating_sub(cleaned.encode_utf16().count());
            node.set_text(cleaned);
        }
    }

    removed
}

/// Insert a space between adjacent children that would otherwise run together.
///
/// Upstream iterates an `Array.from(node.childNodes)` snapshot while inserting into the live
/// child list, so the inserted spaces are invisible to the pairs still to be tested. Collecting
/// the insertion points first and applying them afterwards reproduces that exactly; inserting
/// during the loop would not, since each new space would become somebody's neighbour.
///
/// Under `attach_sup_sub` (`Divergences::attach_sup_sub`, not upstream) no space goes beside a `<sup>` or
/// `<sub>`, but after one holding a link: the markdown step writes a linked marker as it is, and puts no space back.
fn insert_missing_spaces(node: &NodeRef<'_>, attach_sup_sub: bool) {
    let children = node.children();
    let mut needs_space_before = Vec::new();

    for pair in children.windows(2) {
        let (current, next) = (pair[0], pair[1]);
        if !(current.is_element() || next.is_element()) {
            continue;
        }

        if is_footnote_ref(&next) {
            continue;
        }
        if attach_sup_sub
            && ((is_sup_or_sub(&current) && !holds_link(&current)) || is_sup_or_sub(&next))
        {
            continue;
        }
        if text_content(&next).starts_with(NEXT_PUNCTUATION) {
            continue;
        }
        if PUNCTUATION_AT_END.is_match(&text_content(&current)) {
            continue;
        }
        let has_space = (current.is_text() && current.text().ends_with(' '))
            || (next.is_text() && next.text().starts_with(' '));
        if has_space {
            continue;
        }

        needs_space_before.push(next);
    }

    for next in needs_space_before {
        // `before_html(" ")` stands in for `createTextNode(' ')` + `insertBefore`, and produces
        // the same tree -- one fresh text node holding one space. See `br_elements`.
        next.before_html(" ");
    }
}

/// Whether `node` is a `<sup>` or `<sub>` element. One wrapped in an inline element (`<em><sup>2</sup></em>`) is
/// not: the wrapper is spaced as upstream spaces it.
fn is_sup_or_sub(node: &NodeRef<'_>) -> bool {
    node.is_element() && matches!(tag_name(node).as_str(), "sup" | "sub")
}

/// Whether `node` holds a link, as a footnote or reference marker does.
fn holds_link(node: &NodeRef<'_>) -> bool {
    node.descendants()
        .iter()
        .any(|n| n.is_element() && tag_name(n) == "a")
}

/// Pass 2: trim whitespace at element edges and fix the spacing between children.
fn cleanup_empty_elements(element: &NodeRef<'_>, attach_sup_sub: bool) -> usize {
    let mut removed = 0;
    let edge_pattern: &Regex = if IS_BLOCK_ELEMENT {
        &EDGE_WHITESPACE_BLOCK
    } else {
        &EDGE_WHITESPACE_INLINE
    };

    for node in post_order(element, true) {
        // node.normalize() goes here upstream; see the module docs for why nothing does.

        // Upstream re-reads `firstChild` after each removal; walking a snapshot forwards covers
        // the same leading run and cannot spin if a removal ever fails to detach.
        for child in node.children() {
            if !(child.is_text() && edge_pattern.is_match(&child.text())) {
                break;
            }
            child.remove_from_parent();
            removed += 1;
        }
        for child in node.children().into_iter().rev() {
            if !(child.is_text() && edge_pattern.is_match(&child.text())) {
                break;
            }
            child.remove_from_parent();
            removed += 1;
        }

        let tag = tag_name(&node);
        if !IS_BLOCK_ELEMENT && INLINE_ELEMENTS.contains(&tag.as_str()) && node.parent().is_some() {
            removed += move_whitespace_outside(&node, Side::Leading);
            removed += move_whitespace_outside(&node, Side::Trailing);
        }

        if !IS_BLOCK_ELEMENT {
            insert_missing_spaces(&node, attach_sup_sub);
        }
    }

    removed
}

#[cfg(test)]
mod tests {
    use super::*;
    use dom_query::Document;

    /// Run the pass over `#c` as upstream does and return its inner HTML.
    fn run(html: &str) -> String {
        run_with(html, false)
    }

    /// Run the pass over `#c`, `attach_sup_sub` as given, and return its inner HTML.
    fn run_with(html: &str, attach_sup_sub: bool) -> String {
        let doc = Document::from(html);
        let sel = doc.select("#c");
        let element = sel.nodes()[0];
        remove_empty_lines(&element, attach_sup_sub);
        element.inner_html().to_string()
    }

    /// Run the pass over `#c` and return its text, for assertions about invisible characters.
    fn run_text(html: &str) -> String {
        let doc = Document::from(html);
        let sel = doc.select("#c");
        let element = sel.nodes()[0];
        remove_empty_lines(&element, false);
        element.text().to_string()
    }

    #[test]
    fn collapses_newlines_tabs_and_runs_of_spaces() {
        assert_eq!(
            run("<div id=\"c\"><p>a\n\n\tb   c</p></div>"),
            "<p>a b c</p>"
        );
    }

    #[test]
    fn drops_spaces_before_punctuation_and_collapses_repeated_nbsp() {
        assert_eq!(
            run_text("<div id=\"c\"><p>word , next\u{A0}\u{A0}\u{A0}end</p></div>"),
            "word, next\u{A0}end"
        );
    }

    #[test]
    fn keeps_u0085_before_punctuation() {
        // U+0085 is whitespace to Rust's `\s` but not to JavaScript's, so a port that reached
        // for `\s` would delete it here. Upstream keeps it.
        assert_eq!(run_text("<div id=\"c\"><p>a\u{85},</p></div>"), "a\u{85},");
    }

    #[test]
    fn deletes_a_zwnj_only_node_but_keeps_zwnj_inside_a_word() {
        // The trap: ZWNJ is in the *deletion* class and not in the *cleanup* class, so one
        // character class for both -- the naive port -- either strips Farsi joiners out of
        // words or leaves stray ZWNJ nodes between blocks. Upstream does neither.
        let out = run("<div id=\"c\"><p>a\u{200C}b</p>\u{200C}<p>c</p></div>");
        assert_eq!(out, "<p>a\u{200C}b</p> <p>c</p>");
        assert_eq!(out.matches('\u{200C}').count(), 1);
    }

    #[test]
    fn strips_zero_width_characters_from_inside_text() {
        assert_eq!(
            run_text("<div id=\"c\"><p>a\u{200B}b\u{FEFF}c</p></div>"),
            "abc"
        );
    }

    #[test]
    fn leaves_pre_contents_untouched() {
        // The space between </pre> and <p> is not an accident: with no computed style to ask,
        // `<div>` is not known to be a block, so the spacing loop runs over its children too.
        assert_eq!(
            run("<div id=\"c\"><pre>a\n\n  b  </pre><p>x   y</p></div>"),
            "<pre>a\n\n  b  </pre> <p>x y</p>"
        );
    }

    #[test]
    fn moves_leading_and_trailing_spaces_out_of_inline_elements() {
        // A browser would also strip the leading space from `<p>`, whose computed display is
        // block. Nothing here can know that, so the space stays -- see IS_BLOCK_ELEMENT.
        assert_eq!(
            run("<div id=\"c\"><p><em> emphasis </em>rest</p></div>"),
            "<p> <em>emphasis</em> rest</p>"
        );
    }

    #[test]
    fn no_space_in_front_of_a_footnote_marker() {
        assert_eq!(
            run("<div id=\"c\"><p><span>word</span><sup id=\"fnref:1\">1</sup></p></div>"),
            "<p><span>word</span><sup id=\"fnref:1\">1</sup></p>"
        );
        // Same shape without the marker id: the space is inserted.
        assert_eq!(
            run("<div id=\"c\"><p><span>word</span><sup>1</sup></p></div>"),
            "<p><span>word</span> <sup>1</sup></p>"
        );
    }

    #[test]
    fn no_space_beside_a_sup_or_sub_under_attach_sup_sub() {
        let cases = [
            // A formula's counts, and an exponent with text on both sides.
            (
                "<p>C<sub>8</sub>H<sub>8</sub></p>",
                "<p>C <sub>8</sub> H <sub>8</sub></p>",
            ),
            ("<p>10<sup>8</sup>km</p>", "<p>10 <sup>8</sup> km</p>"),
            // An element on either side, and a marker without a footnote id.
            (
                "<p><em>x</em><sup>2</sup><span>y</span></p>",
                "<p><em>x</em> <sup>2</sup> <span>y</span></p>",
            ),
            (
                "<p><span>word</span><sup>1</sup></p>",
                "<p><span>word</span> <sup>1</sup></p>",
            ),
        ];
        for (html, upstream) in cases {
            let wrapped = format!("<div id=\"c\">{html}</div>");
            assert_eq!(run(&wrapped), upstream, "upstream spaces it");
            assert_eq!(
                run_with(&wrapped, true),
                html,
                "attached, the markup stays as it was"
            );
        }
        // A linked marker keeps the space upstream puts after it, which the markdown step does not put back; one
        // wrapped in an inline element is spaced as upstream spaces it.
        assert_eq!(
            run_with(
                "<div id=\"c\"><p>liquid.<sup id=\"fnref:2\"><a href=\"#fn:2\">2</a></sup>It boils</p></div>",
                true
            ),
            "<p>liquid.<sup id=\"fnref:2\"><a href=\"#fn:2\">2</a></sup> It boils</p>"
        );
        assert_eq!(
            run_with("<div id=\"c\"><p>10<i><sup>8</sup></i>m</p></div>", true),
            "<p>10 <i><sup>8</sup></i> m</p>"
        );
        // Every other pair is spaced as upstream spaces it.
        assert_eq!(
            run_with(
                "<div id=\"c\"><p><em>a</em><span>b</span><sup>2</sup></p></div>",
                true
            ),
            "<p><em>a</em> <span>b</span><sup>2</sup></p>"
        );
    }

    #[test]
    fn no_space_around_punctuation_or_brackets() {
        assert_eq!(
            run("<div id=\"c\"><p><em>word</em>, next</p></div>"),
            "<p><em>word</em>, next</p>"
        );
        assert_eq!(
            run("<div id=\"c\"><p>see (<a href=\"#\">link</a>)</p></div>"),
            "<p>see (<a href=\"#\">link</a>)</p>"
        );
    }
}
