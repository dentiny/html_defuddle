//! Port of `standardize.ts` -- `stripExtraBrElements`, `skipWhitespace`, `moveWhitespaceOutside`
//! and `isFootnoteRef` (lines 1008-1145).
//!
//! The three small helpers live here because `stripExtraBrElements` is their heaviest user;
//! `removeEmptyLines` imports `moveWhitespaceOutside` and `isFootnoteRef` from this module the
//! same way it takes them from the shared scope in the TypeScript file.
//!
//! Two seam notes that apply to everything below:
//!
//! * **Whitespace is JavaScript's, not Rust's.** Upstream tests emptiness with `String.trim()`
//!   and `/\s/`, which count U+FEFF and do *not* count U+0085; `char::is_whitespace` is the other
//!   way round on both. [`is_js_whitespace`] restores the original set, so a zero-width no-break
//!   space between two `<br>`s still reads as blank here, exactly as it does in the browser.
//! * **No `createTextNode`.** `dom_query` builds nodes by parsing a fragment, so an inserted
//!   space comes from `before_html(" ")` / `after_html(" ")` rather than
//!   `parentNode.insertBefore(doc.createTextNode(' '), ref)`. The resulting tree is the same --
//!   a fresh text node holding one space -- which is why `moveWhitespaceOutside` needs no `doc`
//!   argument in this port.

use dom_query::{Matcher, NodeRef, Selection};
use std::collections::HashSet;
use std::sync::LazyLock;

use crate::constants::BLOCK_LEVEL_ELEMENTS;
use crate::dom::{closest_match, compile, tag_name};

static BR: LazyLock<Matcher> = LazyLock::new(|| compile("br").expect("literal selector"));

static PRE_OR_CODE: LazyLock<Matcher> =
    LazyLock::new(|| compile("pre, code").expect("literal selector"));

/// Upstream's `BLOCK_LEVEL_ELEMENTS` is a `Set`; the generated table is a slice, and this is the
/// membership test it is used for here -- once per `<br>`, several times over.
static BLOCK_LEVEL: LazyLock<HashSet<&'static str>> =
    LazyLock::new(|| BLOCK_LEVEL_ELEMENTS.iter().copied().collect());

/// Which way [`skip_whitespace`] walks, mirroring upstream's `'previous' | 'next'`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Direction {
    Previous,
    Next,
}

/// Which edge [`move_whitespace_outside`] trims, mirroring upstream's `'leading' | 'trailing'`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Side {
    Leading,
    Trailing,
}

/// True for a character JavaScript treats as whitespace.
///
/// ECMAScript's WhiteSpace plus LineTerminator is Unicode `White_Space` with U+FEFF added and
/// U+0085 (NEL) left out; Rust's `char::is_whitespace` is the exact complement on those two.
/// Both `String.trim()` and `/\s/` -- the two constructs ported below -- use that set.
fn is_js_whitespace(c: char) -> bool {
    (c.is_whitespace() && c != '\u{85}') || c == '\u{feff}'
}

/// True when `s` is empty or all JavaScript whitespace, i.e. when `!s.trim()` holds in JS.
fn is_js_blank(s: &str) -> bool {
    s.chars().all(is_js_whitespace)
}

/// Walk siblings in one direction, skipping whitespace-only text nodes.
///
/// Returns the first sibling that is not a blank text node, or `None` at the end of the sibling
/// list. Comments and elements stop the walk, as upstream's `isTextNode` guard does.
pub fn skip_whitespace<'a>(node: &NodeRef<'a>, direction: Direction) -> Option<NodeRef<'a>> {
    let step = |n: &NodeRef<'a>| match direction {
        Direction::Previous => n.prev_sibling(),
        Direction::Next => n.next_sibling(),
    };

    let mut sibling = step(node);
    while let Some(current) = sibling {
        if !(current.is_text() && is_js_blank(&current.text())) {
            break;
        }
        sibling = step(&current);
    }
    sibling
}

/// Remove the extra `<br>` elements inside `element`.
///
/// Collapses runs of more than two consecutive `<br>`s down to two, then drops `<br>`s that sit
/// between block-level siblings or trail the end of a block. Returns the number removed; upstream
/// returns nothing and only logs that count.
pub fn strip_extra_br_elements<'a>(element: &NodeRef<'a>) -> usize {
    let mut processed = 0usize;

    // `getElementsByTagName('br')` is live, but upstream snapshots it with `Array.from` before
    // mutating, so collecting here is the same contract and not a Rust-imposed change.
    let br_elements: Vec<NodeRef<'a>> = Selection::from(*element)
        .select_matcher(&BR)
        .nodes()
        .to_vec();

    // Note there is no `pre`/`code` guard on this first pass -- only on the second. A run of four
    // `<br>`s inside a `<pre>` loses two of them. Surprising, and ported as-is.
    let mut consecutive: Vec<NodeRef<'a>> = Vec::new();
    for current in &br_elements {
        let is_consecutive = consecutive.last().is_some_and(|last| {
            skip_whitespace(current, Direction::Previous).is_some_and(|prev| prev.id == last.id)
        });

        if is_consecutive {
            consecutive.push(*current);
        } else {
            processed += trim_run(&mut consecutive);
            consecutive.push(*current);
        }
    }
    processed += trim_run(&mut consecutive);

    // Remove <br> elements (or groups of <br>) between block-level elements, and trailing <br>
    // inside blocks. CMS editors often insert standalone <br> as spacers between paragraphs,
    // figures, and headings. These are redundant because block elements already produce spacing.
    let remaining_brs: Vec<NodeRef<'a>> = Selection::from(*element)
        .select_matcher(&BR)
        .nodes()
        .to_vec();

    for br in &remaining_brs {
        // `parentElement` is null for a <br> this very loop already removed as part of an earlier
        // group, so this guard is what stops a group being processed and counted twice. It also
        // reproduces `parentElement` rather than `parentNode`: a non-element parent (the document
        // or fragment root) is treated as no parent at all.
        let Some(parent) = br.parent().filter(|p| p.is_element()) else {
            continue;
        };
        if closest_match(br, &PRE_OR_CODE).is_some() {
            continue;
        }

        let parent_tag = tag_name(&parent);

        // Case 1: <br> (or consecutive group) between block-level siblings
        // e.g. </p><br><p>, </figure><br><br><p>, </h2><br><p>
        //
        // `body` is spelled out because it is not in BLOCK_LEVEL_ELEMENTS.
        if BLOCK_LEVEL.contains(parent_tag.as_str()) || parent_tag == "body" {
            let mut group = vec![*br];
            let mut scan = skip_whitespace(br, Direction::Next);
            while let Some(node) = scan {
                if !(node.is_element() && tag_name(&node) == "br") {
                    break;
                }
                group.push(node);
                scan = skip_whitespace(&node, Direction::Next);
            }

            let prev = skip_whitespace(&group[0], Direction::Previous);
            let next = skip_whitespace(&group[group.len() - 1], Direction::Next);
            let prev_is_block =
                prev.is_some_and(|p| p.is_element() && BLOCK_LEVEL.contains(tag_name(&p).as_str()));
            let next_is_block =
                next.is_some_and(|n| n.is_element() && BLOCK_LEVEL.contains(tag_name(&n).as_str()));

            // The third clause has no block test at all: a group with nothing before it goes,
            // whatever follows it. So `<p><br>text</p>` loses its <br>.
            if (prev_is_block && next_is_block)
                || (prev_is_block && next.is_none())
                || prev.is_none()
            {
                for b in &group {
                    b.remove_from_parent();
                    processed += 1;
                }
                continue;
            }
        }

        // Case 2: trailing <br> inside a block element
        // e.g. <p>Some text. <br></p>
        //
        // `body` is deliberately absent here -- the case-1 test added it, this one did not -- so
        // a trailing <br> straight inside <body> survives where the same <br> in a <div> does not.
        if BLOCK_LEVEL.contains(parent_tag.as_str())
            && skip_whitespace(br, Direction::Next).is_none()
        {
            br.remove_from_parent();
            processed += 1;
        }
    }

    processed
}

/// Drop every `<br>` past the second in a completed run, empty the run, and return how many went.
///
/// Upstream's `processBrs` closure, hoisted to a function: a closure would have to capture both
/// the run and the counter mutably while the loop reads the run.
fn trim_run(run: &mut Vec<NodeRef<'_>>) -> usize {
    let mut removed = 0usize;
    if run.len() > 2 {
        for br in run.iter().skip(2) {
            br.remove_from_parent();
            removed += 1;
        }
    }
    run.clear();
    removed
}

/// Move a leading or trailing space out of an inline element and into its parent.
///
/// Trims the edge text node and ensures a space sits immediately outside `node`, so unwrapping
/// `<em> hi</em>` later cannot weld it to the preceding word. Returns 1 if anything moved, 0
/// otherwise. The `doc` parameter upstream needs for `createTextNode` has no counterpart here.
pub fn move_whitespace_outside(node: &NodeRef<'_>, side: Side) -> usize {
    let child = match side {
        Side::Leading => node.first_child(),
        Side::Trailing => node.last_child(),
    };
    let Some(child) = child.filter(|c| c.is_text()) else {
        return 0;
    };

    let text = child.text().to_string();
    let trimmed = match side {
        Side::Leading => text.trim_start_matches(is_js_whitespace),
        Side::Trailing => text.trim_end_matches(is_js_whitespace),
    };
    // The parent test comes before the mutation upstream too: a detached node keeps its
    // whitespace rather than losing it with nowhere to put it.
    if trimmed == text.as_str() || node.parent().is_none() {
        return 0;
    }

    child.set_text(trimmed);

    // Only a literal space counts as "already spaced" upstream, so a neighbour ending in a
    // newline still gets a space appended.
    let neighbor = match side {
        Side::Leading => node.prev_sibling(),
        Side::Trailing => node.next_sibling(),
    };
    let neighbor_has_space = neighbor.is_some_and(|n| {
        n.is_text()
            && match side {
                Side::Leading => n.text().ends_with(' '),
                Side::Trailing => n.text().starts_with(' '),
            }
    });

    if !neighbor_has_space {
        match side {
            Side::Leading => node.before_html(" "),
            // Upstream inserts before `node.nextSibling`, and `insertBefore(x, null)` appends to
            // the parent -- both spellings put the space directly after `node`.
            Side::Trailing => node.after_html(" "),
        }
    }

    1
}

/// True for a standardized footnote marker, `<sup id="fnref:N">`.
///
/// Produced by `standardizeFootnotes` earlier in the pipeline. These markers attach to the
/// preceding word, so the spacing passes must not push them away from it.
pub fn is_footnote_ref(node: &NodeRef<'_>) -> bool {
    node.is_element()
        && tag_name(node) == "sup"
        && node.attr("id").is_some_and(|id| id.starts_with("fnref:"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use dom_query::Document;

    fn container(html: &str) -> Document {
        Document::from(format!("<body><div id=\"c\">{html}</div></body>").as_str())
    }

    fn strip(doc: &Document) -> usize {
        strip_extra_br_elements(&doc.select("#c").nodes()[0])
    }

    fn br_count(doc: &Document) -> usize {
        doc.select("br").nodes().len()
    }

    #[test]
    fn keeps_two_brs_from_a_longer_run() {
        let doc = container("a<br><br><br><br>b");
        assert_eq!(strip(&doc), 2);
        assert_eq!(br_count(&doc), 2);
    }

    #[test]
    fn whitespace_between_brs_does_not_break_a_run() {
        // The run is detected through the text nodes, so this is one run of four, not four runs
        // of one: skipWhitespace, not previousSibling.
        let doc = container("a<br> <br>\n<br>\t<br>b");
        assert_eq!(strip(&doc), 2);
        assert_eq!(br_count(&doc), 2);
    }

    #[test]
    fn text_between_brs_does_break_a_run() {
        let doc = container("a<br>x<br>y<br>z<br>b");
        assert_eq!(strip(&doc), 0);
        assert_eq!(br_count(&doc), 4);
    }

    #[test]
    fn removes_a_br_group_between_block_siblings() {
        let doc = container("<p>a</p><br><br><p>b</p>");
        // Both go, and the second is not counted twice when the loop reaches it detached.
        assert_eq!(strip(&doc), 2);
        assert_eq!(br_count(&doc), 0);
    }

    #[test]
    fn keeps_a_br_between_inline_content() {
        let doc = container("line one<br>line two");
        assert_eq!(strip(&doc), 0);
        assert_eq!(br_count(&doc), 1);
    }

    #[test]
    fn removes_a_leading_br_even_when_text_follows() {
        // The `!prev` clause has no block test on the following node. A port that required
        // block-on-both-sides would keep this <br>.
        let doc = container("<p><br>text</p>");
        assert_eq!(strip(&doc), 1);
        assert_eq!(br_count(&doc), 0);
    }

    #[test]
    fn removes_a_trailing_br_inside_a_block() {
        let doc = container("<p>Some text. <br></p>");
        assert_eq!(strip(&doc), 1);
        assert_eq!(br_count(&doc), 0);
    }

    #[test]
    fn keeps_a_trailing_br_directly_inside_body() {
        // body is in the case-1 parent test and absent from the case-2 one, so this <br> lives
        // while the identical <br> in a <div> dies. Adding "body" to BLOCK_LEVEL_ELEMENTS to
        // "tidy up" the two tests into one breaks this.
        let doc = Document::from("<body>text<br></body>");
        let body = doc.body().unwrap();
        assert_eq!(strip_extra_br_elements(&body), 0);
        assert_eq!(br_count(&doc), 1);

        let in_div = container("text<br>");
        assert_eq!(strip(&in_div), 1);
        assert_eq!(br_count(&in_div), 0);
    }

    #[test]
    fn leaves_a_trailing_br_inside_pre_alone() {
        // <pre> is block-level, so only the pre/code guard saves this one.
        let doc = container("<pre>code<br></pre>");
        assert_eq!(strip(&doc), 0);
        assert_eq!(br_count(&doc), 1);
    }

    #[test]
    fn still_collapses_runs_inside_pre() {
        // The guard is on the second pass only; upstream collapses runs anywhere.
        let doc = container("<pre>a<br><br><br><br>b</pre>");
        assert_eq!(strip(&doc), 2);
        assert_eq!(br_count(&doc), 2);
    }

    #[test]
    fn skip_whitespace_stops_at_a_comment() {
        let doc = container("<br>  <!--c--><br>");
        let br = doc.select("br").nodes()[0];
        let found = skip_whitespace(&br, Direction::Next).unwrap();
        assert!(found.is_comment(), "a comment must stop the walk");
    }

    #[test]
    fn skip_whitespace_returns_none_at_the_edges() {
        let doc = container("<p>only</p>");
        let p = doc.select("p").nodes()[0];
        assert!(skip_whitespace(&p, Direction::Previous).is_none());
        assert!(skip_whitespace(&p, Direction::Next).is_none());
    }

    #[test]
    fn moves_a_leading_space_out_of_an_inline_element() {
        let doc = Document::from(r#"<body><p id="p">x<em id="e"> hi</em></p></body>"#);
        let em = doc.select("#e").nodes()[0];
        assert_eq!(move_whitespace_outside(&em, Side::Leading), 1);
        assert_eq!(em.text().to_string(), "hi");
        // The space survives as a node of the parent -- "xhi" would mean it was simply dropped.
        assert_eq!(doc.select("#p").nodes()[0].text().to_string(), "x hi");
    }

    #[test]
    fn does_not_double_a_space_the_neighbour_already_has() {
        let doc = Document::from(r#"<body><p id="p">x <em id="e"> hi</em></p></body>"#);
        let em = doc.select("#e").nodes()[0];
        assert_eq!(move_whitespace_outside(&em, Side::Leading), 1);
        assert_eq!(doc.select("#p").nodes()[0].text().to_string(), "x hi");
    }

    #[test]
    fn moves_a_trailing_space_out_when_there_is_no_next_sibling() {
        let doc = Document::from(r#"<body><p id="p"><em id="e">hi </em></p></body>"#);
        let em = doc.select("#e").nodes()[0];
        assert_eq!(move_whitespace_outside(&em, Side::Trailing), 1);
        assert_eq!(em.text().to_string(), "hi");
        assert_eq!(doc.select("#p").nodes()[0].text().to_string(), "hi ");
    }

    #[test]
    fn move_whitespace_outside_is_a_no_op_without_edge_whitespace() {
        let doc = Document::from(r#"<body><p><em id="e">hi</em></p></body>"#);
        let em = doc.select("#e").nodes()[0];
        assert_eq!(move_whitespace_outside(&em, Side::Leading), 0);
        assert_eq!(move_whitespace_outside(&em, Side::Trailing), 0);
    }

    #[test]
    fn move_whitespace_outside_ignores_a_non_text_edge_child() {
        let doc = Document::from(r#"<body><p><em id="e"><b> hi</b></em></p></body>"#);
        let em = doc.select("#e").nodes()[0];
        assert_eq!(move_whitespace_outside(&em, Side::Leading), 0);
    }

    #[test]
    fn recognizes_standardized_footnote_markers() {
        let doc = Document::from(
            r#"<body><sup id="fnref:1">1</sup><sup id="other">2</sup>
               <a id="fnref:2">3</a></body>"#,
        );
        // Selected by tag rather than by id: a `:` in an id selector needs escaping, which is a
        // property of the selector parser and nothing this function does.
        let sups = doc.select("sup");
        assert!(is_footnote_ref(&sups.nodes()[0]));
        assert!(!is_footnote_ref(&sups.nodes()[1]));
        // The prefix alone is not enough -- upstream also requires the element to be a <sup>.
        assert!(!is_footnote_ref(&doc.select("a").nodes()[0]));
        // A text node is not an element.
        let text = sups.nodes()[0].first_child().unwrap();
        assert!(!is_footnote_ref(&text));
    }
}
