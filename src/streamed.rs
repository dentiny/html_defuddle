//! Port of `resolveStreamedContent` from `src/defuddle.ts`: React streaming SSR's suspense swaps,
//! done without running the script that would do them.
//!
//! React's streaming renderer sends a page before every part of it is ready. Each unfinished
//! suspense boundary goes out as an empty `<template id="B:n">` placeholder followed by fallback
//! markup (a skeleton, a spinner) and a closing `<!--/$-->` comment. When the boundary's content is
//! ready it is streamed at the end of the body in a hidden `<div id="S:n">`, together with a script
//! calling `$RC("B:n","S:n")`, which deletes the fallback and moves the hidden content into place.
//! A crawl records the finished stream, so the article is on the page -- hidden, and out of place.
//!
//! Without the swap the port only got it back when the page was thin enough for the retry ladder's
//! keep-hidden rung, as on `general--react-streaming-ssr`. Anywhere else the removal passes dropped
//! the hidden segments: on GitBook documentation, most of the page.
//!
//! **Upstream's swap first.** Upstream recognises only `$RC` with decimal ids in double quotes. On
//! runs/yield/sample_20k, 197 pages carry such swaps, and doing exactly upstream's swaps put in the
//! same 577 segments as upstream's own function on every one of them. That alone made the port's
//! text match upstream's exactly on 723 of the 964 pages with a template, against 690 before, and
//! changed production text on 65 pages: 40 gained 51,831 characters (dev.ishare.eu 6.4K -> 30.3K),
//! 23 lost 17,029. 6.6K of that was on 15 pages, mostly menus, ads and loading placeholders, though
//! adwize.ai lost an article section that upstream drops too once the article is in place, and
//! autodots.io its hero subtitle. 10.5K was on 8 pages that also stream with `$RS`. On 2 of them
//! the root moved into content upstream leaves hidden: ainative.careers' 8.7K job posting, in an
//! `$RS` segment, and baerskintactical.com's, in the content of a letter-id `$RC` (`S:c`). The
//! other 6 kept their root and lost 871 characters.
//!
//! **Then wider than upstream, on purpose.** React's inline runtime has more that carries content:
//!
//! * `$RS("S:n","P:n")` completes a *segment*: the hidden `S:n` goes and its children replace the
//!   empty `<template id="P:n">` placeholder. Next.js App Router pages stream whole articles this
//!   way; 297 calls on 56 pages of the sample.
//! * `$RR("B:n","S:n",[...])` is React 19's `$RC` for a boundary that waits on stylesheets.
//! * Ids run past 9 into letters (`B:a`): 63 of the sample's 647 `$RC` calls, which upstream's `\d+`
//!   cannot match. A render may also prefix every id with its `identifierPrefix`, any string React
//!   writes as it is (`appB:0`, `app.v1-B:0`); no sampled page does, but React's runtime swaps them
//!   all the same.
//! * Content whose placeholder is gone -- removed with an enclosing fallback -- is deleted, as
//!   React's `$RC` and `$RS` delete it, rather than left hidden for the keep-hidden rung to find.
//!
//! These change production text on 42 more pages: 24 gain 37,804 characters, most of it content
//! (the ainative.careers posting, an annuityoutlookmagazine.com article section, eBay forum
//! threads, zalando.de product details) and some not (a 3.2K category menu), and 17 lose 1,798. The port's text matches upstream's exactly on 711 of the 964 template pages
//! rather than 723, because upstream leaves those segments hidden.
//!
//! Swaps are done in the order the page's scripts call them. That is a browser's order only where
//! the runtime swaps at once: React 18's `$RC`, and `$RS`. React 19's `$RC` queues the swap for the
//! next animation frame, and `$RR` waits for its stylesheets, so a browser completes every `$RS`
//! first. On the sample the difference never matters: doing every `$RS` first gives the same output
//! on all 56 pages that have one, and doing every `$RR` last on all 5.
//!
//! Otherwise faithful to upstream's `$RC`. The fallback goes up to the first `<!--/$-->` among the
//! placeholder's siblings rather than to the matching one React's runtime counts to; none of the
//! sample's 656 `$RC` and `$RR` fallbacks has a nested boundary among those siblings, so the two
//! walks stop at the same marker. A boundary without the marker is skipped after its fallback walk
//! has removed everything following the placeholder, as upstream's loop does, and is tried again if
//! the page calls it again, since a later swap can have moved its placeholder in front of a marker;
//! and every repeated call is made again, each looking its ids up as `getElementById` would at that
//! moment. Upstream swaps on its clone right before `findMainContent`, after reading noscript
//! images, metadata (the schema.org data with it) and small images from its live document, so the
//! port reads those first and swaps after, on each pass's fresh parse -- and before
//! [`crate::dom::remove_templates`], which would delete the `B:n` and `P:n` placeholders it needs.
//! Upstream's schema.org rung runs on a copy stripped of scripts and so swaps nothing; the port's
//! rung turns the swap off to match ([`crate::core::Options::resolve_streamed`]).
//!
//! A page's markup must never cost more than the page, so two refusals are the port's own, for
//! segments as for boundaries: content that holds its own placeholder (upstream hangs or throws on
//! it), and a swap that would nest a subtree past the depth guard's bound (16 chained segments on a
//! 45 KB page built a tree 3,800 levels deep and took 56 s). Neither occurs on the sample, and a
//! refused call is not made again. For the same reason ids are looked up through [`IdIndex`] rather
//! than by a scan of the page: scanning per lookup made 6,000 boundaries overrun the supervised
//! parser's 30 s deadline, and comparing the positions of an id's copies per lookup made 3,000
//! React roots sharing `B:0` and `S:0` overrun it too.

use dom_query::{Document, NodeRef};
use regex::Regex;
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::LazyLock;

use crate::depth_guard::MAX_NESTING_DEPTH;

/// A swap call from React's inline runtime: `$RC`, `$RR` or `$RS`, and its first two ids. Upstream's
/// `rcPattern` is `/\$RC\("(B:\d+)","(S:\d+)"\)/g`; this takes the other two calls, letter ids, and
/// ids carrying the `identifierPrefix` a render may set. React writes a prefix unescaped, so any
/// string but a quote or a backslash may precede `B:`, `P:` or `S:`.
static SWAP: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"\$R([CRS])\("([^"\\]*?[BPS]:[0-9a-z]+)","([^"\\]*?[BPS]:[0-9a-z]+)""#).unwrap()
});

/// Resolve every streamed swap the page's inline scripts call, in the order they call them.
/// Returns how many were completed.
pub fn resolve_streamed_content(doc: &Document) -> usize {
    let mut swaps: Vec<(char, String, String)> = Vec::new();
    for script in doc.select("script").nodes() {
        let text = script.text();
        if !text.contains("$R") {
            continue;
        }
        for found in SWAP.captures_iter(&text) {
            let kind = found[1].chars().next().unwrap_or('C');
            swaps.push((kind, found[2].to_string(), found[3].to_string()));
        }
    }
    if swaps.is_empty() {
        return 0;
    }

    // Every call is made, in order, as upstream makes them: a repeat of a completed call finds its
    // placeholder gone and does nothing, except on a page with two React roots sharing `B:0` and
    // `S:0`, whose second root it completes, and a boundary that had no end marker is tried again,
    // since a later swap can move its placeholder in front of one. Only a call the port refused is
    // not made again: nothing upstream does depends on it, and each attempt would walk the whole
    // segment.
    let mut index = IdIndex::new(doc);
    let mut refused: HashSet<&(char, String, String)> = HashSet::new();
    let mut completed = 0;
    for swap in &swaps {
        if refused.contains(swap) {
            continue;
        }
        let (kind, first, second) = swap;
        let outcome = match kind {
            'S' => complete_segment(&mut index, first, second),
            _ => complete_boundary(&mut index, first, second),
        };
        match outcome {
            Swap::Completed => completed += 1,
            Swap::Refused => {
                refused.insert(swap);
            }
            Swap::NotDone => {}
        }
    }
    completed
}

/// How one call went.
enum Swap {
    Completed,
    /// Not done, as upstream would not do it: an element it names is missing, or the boundary has
    /// no end marker. Either can change as other swaps move elements, so the call is made again --
    /// and an orphan deleted as React deletes it leaves the next copy of a repeated id to find.
    NotDone,
    /// Refused by one of the port's own two rules.
    Refused,
}

/// `document.getElementById`, without scanning the document for every call.
///
/// Looking an id up with a selector scans the whole document, twice per swap, and a streamed
/// listing with thousands of boundaries made that quadratic: 6,000 of them took the supervised
/// parser past its 30 s deadline. Swaps only move and remove elements, never create one or change
/// an id, so the elements that can answer are the ones carrying the id at the start, in the order
/// the page had them. A lookup drops the ones no longer in the document from the front of that
/// order and returns the first that is, so each is dropped once and a lookup costs next to nothing
/// however often a page repeats an id.
///
/// That order stays the document's until a swap moves one of an id's copies. For such an id the
/// lookup walks the document from the top instead, as `getElementById` does, and stops at the
/// first element carrying it. Those walks share a budget of [`WALK_BUDGET`] nodes per node of
/// the page, after which the page's order stands in for the document's: comparing the copies'
/// positions for every lookup made 3,000 React roots sharing `B:0` and `S:0` overrun the 30 s
/// deadline. No sampled page repeats an id.
struct IdIndex<'a> {
    root: NodeRef<'a>,
    by_id: HashMap<String, VecDeque<NodeRef<'a>>>,
    /// Ids carried by more than one element, one of which a swap has moved.
    reordered: HashSet<String>,
    /// Nodes the walks may still visit.
    budget: usize,
}

/// How many walks of the whole page the exact lookups of moved, repeated ids may cost.
const WALK_BUDGET: usize = 64;

impl<'a> IdIndex<'a> {
    fn new(doc: &'a Document) -> Self {
        let mut by_id: HashMap<String, VecDeque<NodeRef<'a>>> = HashMap::new();
        for node in doc.select("[id]").nodes() {
            if let Some(id) = node.attr("id") {
                by_id.entry(id.to_string()).or_default().push_back(*node);
            }
        }
        let root = doc.root();
        Self {
            root,
            by_id,
            reordered: HashSet::new(),
            budget: WALK_BUDGET * root.descendants_it().count(),
        }
    }

    fn get(&mut self, id: &str) -> Option<NodeRef<'a>> {
        let (first, repeated) = {
            let candidates = self.by_id.get_mut(id)?;
            while let Some(node) = candidates.front() {
                let attached = node
                    .ancestors_it(None)
                    .last()
                    .is_some_and(|top| top.id == self.root.id);
                if attached {
                    break;
                }
                // Removed elements never come back, so this one can never answer again.
                candidates.pop_front();
            }
            (*candidates.front()?, candidates.len() > 1)
        };
        if !repeated || !self.reordered.contains(id) {
            return Some(first);
        }
        for node in self.root.descendants_it() {
            if self.budget == 0 {
                break;
            }
            self.budget -= 1;
            if node.is_element() && node.attr("id").is_some_and(|v| &*v == id) {
                return Some(node);
            }
        }
        Some(first)
    }

    /// Record the repeated ids among the elements a swap is about to move out of `content`.
    fn note_moving(&mut self, content: &NodeRef<'a>) {
        for node in content.descendants_it() {
            if let Some(id) = node.attr("id") {
                if self.by_id.get(&*id).is_some_and(|c| c.len() > 1) {
                    self.reordered.insert(id.to_string());
                }
            }
        }
    }
}

/// `$RC`/`$RR`: the boundary's fallback goes, and the hidden content takes the placeholder's place.
fn complete_boundary(index: &mut IdIndex<'_>, template_id: &str, content_id: &str) -> Swap {
    let Some(content) = index.get(content_id) else {
        return Swap::NotDone;
    };
    // React's runtime deletes content whose placeholder has gone -- removed with an enclosing
    // fallback, say -- so the browser never shows it. Upstream leaves it hidden in the tree, where
    // a later swap or the keep-hidden rung could still bring it back.
    let Some(template) = index.get(template_id) else {
        content.remove_from_parent();
        return Swap::NotDone;
    };
    if template.parent().is_none() {
        return Swap::NotDone;
    }
    // Nothing follows the placeholder, so there is no marker to find and nothing the walk below
    // would remove: upstream's loop does nothing here, and so, cheaply, does the port. This is what
    // a repeat of a boundary that had no marker usually meets.
    if template.next_sibling().is_none() {
        return Swap::NotDone;
    }
    // Content that holds its own placeholder cannot be moved in front of it: the loop below would
    // move a child in front of the template forever, or move the content into itself and lose
    // the lot. React never streams this shape, and upstream hangs or throws on it.
    if contains(&content, &template) {
        return Swap::Refused;
    }
    // The depth guard bounds the tree the passes walk by prescanning the raw page, and a swap can
    // move a deep subtree under a deep placeholder. Refused rather than built past that bound.
    if depth(&template) + height(&content) >= MAX_NESTING_DEPTH {
        return Swap::Refused;
    }

    // Remove the fallback after the placeholder, up to and including the `<!--/$-->` marker.
    let mut next = template.next_sibling();
    let mut found_marker = false;
    while let Some(node) = next {
        let following = node.next_sibling();
        let is_marker = node.is_comment() && comment_data(&node) == "/$";
        node.remove_from_parent();
        if is_marker {
            found_marker = true;
            break;
        }
        next = following;
    }
    // Malformed streaming output. Upstream skips the swap here, having removed the siblings.
    if !found_marker {
        return Swap::NotDone;
    }

    index.note_moving(&content);
    while let Some(child) = content.first_child() {
        template.insert_before(&child);
    }
    template.remove_from_parent();
    content.remove_from_parent();
    Swap::Completed
}

/// `$RS`, as React's runtime defines it: the segment leaves its hidden parent, its children go in
/// front of the placeholder, and the placeholder goes. React removes the segment before it touches
/// the placeholder, so a segment whose placeholder is missing is removed too (and the runtime then
/// throws).
fn complete_segment(index: &mut IdIndex<'_>, segment_id: &str, placeholder_id: &str) -> Swap {
    let Some(segment) = index.get(segment_id) else {
        return Swap::NotDone;
    };
    let Some(placeholder) = index.get(placeholder_id) else {
        segment.remove_from_parent();
        return Swap::NotDone;
    };
    if placeholder.parent().is_none() {
        return Swap::NotDone;
    }
    // The same two refusals as a boundary's, for the same reasons.
    if contains(&segment, &placeholder)
        || depth(&placeholder) + height(&segment) >= MAX_NESTING_DEPTH
    {
        return Swap::Refused;
    }
    index.note_moving(&segment);
    segment.remove_from_parent();
    while let Some(child) = segment.first_child() {
        placeholder.insert_before(&child);
    }
    placeholder.remove_from_parent();
    Swap::Completed
}

/// True when `inner` is `outer` or inside it, mirroring `Node.contains`.
fn contains(outer: &NodeRef<'_>, inner: &NodeRef<'_>) -> bool {
    outer.id == inner.id || inner.ancestors_it(None).any(|a| a.id == outer.id)
}

/// How many elements enclose `node`.
fn depth(node: &NodeRef<'_>) -> usize {
    node.ancestors_it(None).filter(|a| a.is_element()).count()
}

/// How many levels of elements `node` holds below itself; iterative, as the tree may be deep.
fn height(node: &NodeRef<'_>) -> usize {
    let mut deepest = 0;
    let mut stack = vec![(*node, 0usize)];
    while let Some((current, level)) = stack.pop() {
        deepest = deepest.max(level);
        for child in current.element_children() {
            stack.push((child, level + 1));
        }
    }
    deepest
}

/// A comment node's data. `NodeRef::text` reports nothing for a comment, so it is read back from
/// the serialized form, as `standardize::empty_lines` does.
fn comment_data(node: &NodeRef<'_>) -> String {
    let html = node.html().to_string();
    html.strip_prefix("<!--")
        .and_then(|rest| rest.strip_suffix("-->"))
        .unwrap_or(&html)
        .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One boundary, the way React 18's Fizz streams it: placeholder, skeleton, marker, and later
    /// the hidden segment and the script that swaps it in.
    const ONE: &str = r#"<html><body><main><article><h1>T</h1><div id="body"><!--$?--><template
        id="B:0"></template><div class="skeleton">loading</div><!--/$--></div></article></main>
        <div hidden id="S:0"><p>First streamed paragraph.</p><p>Second.</p></div>
        <script>$RC("B:0","S:0")</script></body></html>"#;

    #[test]
    fn a_boundary_is_swapped_into_place() {
        let doc = Document::from(ONE);
        assert_eq!(resolve_streamed_content(&doc), 1);
        let body = doc.select("#body").html().to_string();
        assert!(
            body.contains("<p>First streamed paragraph.</p><p>Second.</p>"),
            "{body}"
        );
        assert!(
            !body.contains("skeleton") && !body.contains("B:0"),
            "{body}"
        );
        assert_eq!(doc.select(r#"[id="S:0"]"#).length(), 0);
        // The opening marker stays, as upstream leaves it: only what follows the placeholder goes.
        assert!(body.contains("<!--$?-->"), "{body}");
    }

    #[test]
    fn every_swap_in_every_script_is_resolved() {
        let doc = Document::from(
            r#"<body><div id="a"><template id="B:0"></template>x<!--/$--></div>
               <div id="b"><template id="B:1"></template>y<!--/$--></div>
               <div hidden id="S:0">zero</div><div hidden id="S:1">one</div>
               <script>$RC("B:0","S:0");</script><script>var z;$RC("B:1","S:1")</script></body>"#,
        );
        assert_eq!(resolve_streamed_content(&doc), 2);
        assert_eq!(doc.select("#a").text().to_string(), "zero");
        assert_eq!(doc.select("#b").text().to_string(), "one");
    }

    #[test]
    fn a_swap_with_a_missing_end_marker_is_skipped_after_its_fallback_is_gone() {
        // Upstream's walk removes siblings as it looks for the marker, so a malformed boundary
        // loses its fallback and keeps its hidden segment. Reproduced, not corrected.
        let doc = Document::from(
            r#"<body><div id="a"><template id="B:0"></template><span>fallback</span></div>
               <div hidden id="S:0">streamed</div><script>$RC("B:0","S:0")</script></body>"#,
        );
        assert_eq!(resolve_streamed_content(&doc), 0);
        assert_eq!(doc.select("#a span").length(), 0);
        assert_eq!(doc.select(r#"[id="S:0"]"#).text().to_string(), "streamed");
        assert_eq!(doc.select(r#"[id="B:0"]"#).length(), 1);
    }

    #[test]
    fn a_swap_naming_an_element_that_is_not_there_does_nothing() {
        let doc = Document::from(
            r#"<body><div id="a"><template id="B:0"></template>x<!--/$--></div>
               <script>$RC("B:0","S:9")</script></body>"#,
        );
        let before = doc.html().to_string();
        assert_eq!(resolve_streamed_content(&doc), 0);
        assert_eq!(doc.html().to_string(), before);
    }

    #[test]
    fn letter_ids_prefixed_ids_and_react_19s_rr_are_resolved_too() {
        // Upstream's pattern takes decimal ids and `$RC` only. React's ids run past 9 into letters,
        // a render may prefix them all (`identifierPrefix`), and React 19 completes a boundary that
        // waits on stylesheets with `$RR`.
        for (script, b, c) in [
            (r#"$RC("B:a","S:a")"#, "B:a", "S:a"),
            (r#"$RR("B:a","S:a",[["/s.css","high"]])"#, "B:a", "S:a"),
            (r#"$RC("appB:0","appS:0")"#, "appB:0", "appS:0"),
            (
                r#"$RC("app.v1-B:0","app.v1-S:0")"#,
                "app.v1-B:0",
                "app.v1-S:0",
            ),
            (
                r#"$RC("my app B:0","my app S:0")"#,
                "my app B:0",
                "my app S:0",
            ),
        ] {
            let doc = Document::from(format!(
                r#"<body><div id="x"><template id="{b}"></template>fallback<!--/$--></div>
                   <div hidden id="{c}">streamed</div><script>{script}</script></body>"#
            ));
            assert_eq!(resolve_streamed_content(&doc), 1, "{script}");
            assert_eq!(doc.select("#x").text().to_string(), "streamed", "{script}");
        }
    }

    #[test]
    fn a_call_in_single_quotes_is_left_alone() {
        // React's runtime always writes double quotes; no sampled page has anything else.
        let doc = Document::from(
            r#"<body><template id="B:0"></template><!--/$--><div hidden id="S:0">x</div>
               <script>$RC('B:0','S:0')</script></body>"#,
        );
        assert_eq!(resolve_streamed_content(&doc), 0);
    }

    #[test]
    fn a_segment_replaces_its_placeholder() {
        // `$RS("S:2","P:2")`: ainative.careers' job posting arrives this way.
        let doc = Document::from(
            r#"<body><main id="m"><h1>Job</h1><template id="P:2"></template></main>
               <div hidden id="S:2"><p>The posting.</p><p>More.</p></div>
               <script>$RS("S:2","P:2")</script></body>"#,
        );
        assert_eq!(resolve_streamed_content(&doc), 1);
        let main = doc.select("#m").html().to_string();
        assert!(
            main.contains("<h1>Job</h1><p>The posting.</p><p>More.</p>"),
            "{main}"
        );
        assert_eq!(doc.select(r#"[id="S:2"], [id="P:2"]"#).length(), 0);
    }

    #[test]
    fn an_id_a_segment_moved_is_looked_up_where_it_went() {
        // S:0's `$RS` moves a second B:1 into r1, in front of r2's. `getElementById` then finds the
        // moved one, so S:1 lands in r1, as React 18's own `$RS` and `$RC` leave this page.
        let doc = Document::from(
            r#"<body><div id="r1"><template id="P:0"></template></div>
               <div id="r2"><template id="B:1"></template>fb2<!--/$--></div>
               <div hidden id="S:0"><template id="B:1"></template>nested fb<!--/$--></div>
               <div hidden id="S:1">one</div>
               <script>$RS("S:0","P:0");$RC("B:1","S:1")</script></body>"#,
        );
        assert_eq!(resolve_streamed_content(&doc), 2);
        assert_eq!(doc.select("#r1").text().to_string(), "one");
        assert_eq!(doc.select("#r2").text().to_string(), "fb2");
    }

    #[test]
    fn content_whose_placeholder_is_gone_is_deleted_as_react_deletes_it() {
        // React's `$RC` and `$RS` remove the content when the placeholder is missing, so the
        // browser never shows it; left hidden, the keep-hidden rung could still bring it back.
        // Each call deletes one: repeated, it deletes the copies a page repeats.
        for script in [r#"$RC("B:9","S:0")"#, r#"$RS("S:0","P:9")"#] {
            let doc = Document::from(format!(
                r#"<body><p>page</p><div hidden id="S:0">orphan</div><div hidden id="S:0">copy</div>
                   <div hidden id="S:0">kept</div><script>{script};{script}</script></body>"#
            ));
            assert_eq!(resolve_streamed_content(&doc), 0, "{script}");
            assert_eq!(
                doc.select(r#"[id="S:0"]"#).text().to_string(),
                "kept",
                "{script}"
            );
        }
    }

    #[test]
    fn content_holding_its_own_placeholder_is_left_alone() {
        // Content that is the placeholder's parent made the move loop spin forever; content further
        // up, or with the placeholder first, was moved into itself and lost. React never streams
        // this shape. Each case must return at once, swap nothing, and keep the article -- on a
        // thread, so that a regression fails here instead of hanging the suite.
        let prose = "Enough prose to be the article. ".repeat(10);
        let rc = r#"$RC("B:0","S:0")"#;
        for (body, call) in [
            (
                format!(
                    r#"<p>{prose}</p><template id="B:0"></template><div>loading</div><!--/$-->"#
                ),
                rc,
            ),
            (
                format!(
                    r#"<p>{prose}</p><section><template id="B:0"></template>x<!--/$--></section>"#
                ),
                rc,
            ),
            (
                format!(
                    r#"<template id="B:0"></template><div>loading</div><!--/$--><p>{prose}</p>"#
                ),
                rc,
            ),
            (
                format!(r#"<p>{prose}</p><template id="P:0"></template>"#),
                r#"$RS("S:0","P:0")"#,
            ),
        ] {
            let html = format!(
                r#"<body><main><article id="S:0">{body}</article></main><script>{call}</script></body>"#
            );
            let (tx, rx) = std::sync::mpsc::channel();
            std::thread::spawn(move || {
                let doc = Document::from(html);
                let swapped = resolve_streamed_content(&doc);
                let _ = tx.send((swapped, doc.select("article").text().to_string()));
            });
            let (swapped, text) = rx
                .recv_timeout(std::time::Duration::from_secs(5))
                .unwrap_or_else(|_| panic!("did not return: {body}"));
            assert_eq!(swapped, 0, "{body}");
            assert!(text.contains("Enough prose"), "{body}");
        }
    }

    #[test]
    fn a_swap_that_would_nest_past_the_depth_guard_is_refused() {
        // The guard prescans the raw page, so it sees each part at its own depth: a placeholder
        // 200 levels down, content 100 levels deep. Swapped, the content would sit 300 down.
        let placeholder = format!(
            r#"{}<template id="B:0"></template>x<!--/$-->{}"#,
            "<div>".repeat(200),
            "</div>".repeat(200)
        );
        let content = format!(
            r#"<div hidden id="S:0">{}deep{}</div>"#,
            "<div>".repeat(100),
            "</div>".repeat(100)
        );
        let doc = Document::from(format!(
            r#"<body>{placeholder}{content}<script>$RC("B:0","S:0")</script></body>"#
        ));
        assert_eq!(resolve_streamed_content(&doc), 0);
        assert_eq!(doc.select(r#"[id="S:0"]"#).length(), 1);

        // And a segment, whose placeholder is as deep.
        let placeholder = format!(
            r#"{}<template id="P:0"></template>{}"#,
            "<div>".repeat(200),
            "</div>".repeat(200)
        );
        let doc = Document::from(format!(
            r#"<body>{placeholder}{content}<script>$RS("S:0","P:0")</script></body>"#
        ));
        assert_eq!(resolve_streamed_content(&doc), 0);
        assert_eq!(doc.select(r#"[id="S:0"]"#).length(), 1);
    }

    #[test]
    fn repeated_and_dead_calls_are_done_once() {
        let doc = Document::from(format!(
            r#"<body><div id="x"><template id="B:0"></template>x<!--/$--></div>
               <div hidden id="S:0">streamed</div>
               <script>{}$RC("B:0","S:0");$RC("B:0","S:0")</script></body>"#,
            r#"$RC("B:7","S:7");"#.repeat(1000)
        ));
        assert_eq!(resolve_streamed_content(&doc), 1);
        assert_eq!(doc.select("#x").text().to_string(), "streamed");
    }

    #[test]
    fn a_comment_inside_the_fallback_does_not_end_it() {
        // React's SSR separates adjacent text with `<!-- -->`, fallbacks included. Only `/$` ends
        // one.
        let doc = Document::from(
            r#"<body><div id="x"><template id="B:0"></template>Loading <!-- -->3 items<!--/$--></div>
               <div hidden id="S:0">streamed</div><script>$RC("B:0","S:0")</script></body>"#,
        );
        assert_eq!(resolve_streamed_content(&doc), 1);
        assert_eq!(
            doc.select("#x").html().to_string(),
            r#"<div id="x">streamed</div>"#
        );
    }

    #[test]
    fn calls_are_done_in_the_order_the_scripts_make_them() {
        // B:1 is inside B:0's fallback. In call order B:0's swap removes that fallback first, so
        // B:1 is gone when its call comes, and S:1 is deleted as React deletes it without being
        // swapped; in the reverse order S:1 would be swapped into the fallback and go with it.
        let doc = Document::from(
            r#"<body><div id="x"><template id="B:0"></template><div class="fb"><template
               id="B:1"></template>inner loading<!--/$--></div><!--/$--></div>
               <div hidden id="S:0"><p>outer</p></div><div hidden id="S:1"><p>inner</p></div>
               <script>$RC("B:0","S:0");$RC("B:1","S:1")</script></body>"#,
        );
        assert_eq!(resolve_streamed_content(&doc), 1);
        assert_eq!(doc.select("#x").text().to_string(), "outer");
        assert_eq!(doc.select(r#"[id="S:1"]"#).length(), 0);
    }

    #[test]
    fn a_failed_swap_does_not_stop_the_ones_after_it() {
        let doc = Document::from(
            r#"<body><div id="b"><template id="B:1"></template>x<!--/$--></div>
               <div hidden id="S:1">one</div>
               <script>$RC("B:0","S:9");$RC("B:1","S:1")</script></body>"#,
        );
        assert_eq!(resolve_streamed_content(&doc), 1);
        assert_eq!(doc.select("#b").text().to_string(), "one");
    }

    #[test]
    fn two_roots_sharing_ids_are_both_completed() {
        // Two React roots rendered without an `identifierPrefix` both number from zero. Each call
        // takes the first pair still in the document, so upstream completes both, as React 18's
        // runtime does.
        let doc = Document::from(
            r#"<body><div id="r1"><template id="B:0"></template>fb1<!--/$--></div>
               <div id="r2"><template id="B:0"></template>fb2<!--/$--></div>
               <div hidden id="S:0">one</div><div hidden id="S:0">two</div>
               <script>$RC("B:0","S:0")</script><script>$RC("B:0","S:0")</script></body>"#,
        );
        assert_eq!(resolve_streamed_content(&doc), 2);
        assert_eq!(doc.select("#r1").text().to_string(), "one");
        assert_eq!(doc.select("#r2").text().to_string(), "two");
    }

    #[test]
    fn an_id_is_looked_up_in_the_order_the_swaps_have_left() {
        // S:0 carries a second B:1, which its swap moves in front of the first. `getElementById`
        // then answers with the moved one, so S:1 lands in r1 and r2 keeps its fallback, as
        // upstream's own function does on this page.
        let doc = Document::from(
            r#"<body><div id="r1"><template id="B:0"></template>fb1<!--/$--></div>
               <div id="r2"><template id="B:1"></template>fb2<!--/$--></div>
               <div hidden id="S:0"><template id="B:1"></template>nested fb<!--/$--></div>
               <div hidden id="S:1">one</div>
               <script>$RC("B:0","S:0");$RC("B:1","S:1")</script></body>"#,
        );
        assert_eq!(resolve_streamed_content(&doc), 2);
        assert_eq!(doc.select("#r1").text().to_string(), "one");
        assert_eq!(doc.select("#r2").text().to_string(), "fb2");
    }

    /// A page's swaps must cost no more than the page: they run on every pass of every document.
    #[test]
    fn thousands_of_calls_are_resolved_in_linear_time() {
        use std::time::Instant;
        let n = 6000;
        let shells: String = (0..n)
            .map(|i| {
                format!(
                    r#"<div class="row"><template id="B:{i}"></template>loading<!--/$--></div>"#
                )
            })
            .collect();
        let segments: String = (0..n)
            .map(|i| format!(r#"<div hidden id="S:{i}"><p>row {i}</p></div>"#))
            .collect();
        // Every live call twice, then 20,000 calls naming ids the page does not have.
        let calls: String = (0..n)
            .map(|i| format!(r#"$RC("B:{i}","S:{i}");$RC("B:{i}","S:{i}");"#))
            .chain((n..n + 20_000).map(|i| format!(r#"$RC("B:{i}","S:{i}");"#)))
            .collect();
        let doc = Document::from(format!(
            "<body><main>{shells}</main>{segments}<script>{calls}</script></body>"
        ));
        let started = Instant::now();
        assert_eq!(resolve_streamed_content(&doc), n);
        let took = started.elapsed();
        assert!(took.as_millis() < 1_000, "{took:?} for {n} boundaries");
        assert_eq!(doc.select("main .row p").length(), n);
    }

    #[test]
    fn thousands_of_roots_sharing_ids_are_resolved_in_linear_time() {
        use std::time::Instant;
        // Every root numbers its boundaries from zero, so each id is carried n times: n calls
        // complete n pairs, and n more name a placeholder no root has.
        let n = 3000;
        let roots =
            r#"<div class="r"><template id="B:0"></template>loading<!--/$--></div>"#.repeat(n);
        let segments = r#"<div hidden id="S:0"><p>row</p></div>"#.repeat(n);
        let calls = r#"$RC("B:0","S:0");"#.repeat(n) + &r#"$RC("B:9","S:0");"#.repeat(n);
        let doc = Document::from(format!(
            "<body><main>{roots}</main>{segments}<script>{calls}</script></body>"
        ));
        let started = Instant::now();
        assert_eq!(resolve_streamed_content(&doc), n);
        let took = started.elapsed();
        assert!(took.as_millis() < 1_000, "{took:?} for {n} roots");
        assert_eq!(doc.select("main .r p").length(), n);
    }

    #[test]
    fn moved_repeated_ids_cost_a_bounded_number_of_walks() {
        use std::time::Instant;
        // Every root's segment carries a nested placeholder with the same id, and each swap moves
        // one of those copies, so every lookup of B:1 is of a moved, repeated id.
        let n = 3000;
        let roots =
            r#"<div class="r"><template id="B:0"></template>loading<!--/$--></div>"#.repeat(n);
        let outer =
            r#"<div hidden id="S:0"><template id="B:1"></template>inner<!--/$--></div>"#.repeat(n);
        let inner = r#"<div hidden id="S:1"><p>row</p></div>"#.repeat(n);
        let calls = r#"$RC("B:0","S:0");"#.repeat(n) + &r#"$RC("B:1","S:1");"#.repeat(n);
        let doc = Document::from(format!(
            "<body><main>{roots}</main>{outer}{inner}<script>{calls}</script></body>"
        ));
        let started = Instant::now();
        assert_eq!(resolve_streamed_content(&doc), 2 * n);
        let took = started.elapsed();
        assert!(took.as_millis() < 1_000, "{took:?} for {n} roots");
        assert_eq!(doc.select("main .r p").length(), n);
    }

    #[test]
    fn a_boundary_without_its_marker_is_tried_again_after_a_move() {
        // B:0 sits last in S:1, so its first call finds no `<!--/$-->`. S:1's swap then moves it
        // in front of a marker, and upstream's next call completes it; so does the port's.
        let doc = Document::from(
            r#"<body><div id="x"><template id="B:1"></template>loading<!--/$--><em>tail</em><!--/$--></div>
               <div hidden id="S:1"><p>one</p><template id="B:0"></template></div>
               <div hidden id="S:0"><p>zero</p></div>
               <script>$RC("B:0","S:0");$RC("B:1","S:1");$RC("B:0","S:0")</script></body>"#,
        );
        assert_eq!(resolve_streamed_content(&doc), 2);
        assert_eq!(
            doc.select("#x").html().to_string(),
            "<div id=\"x\"><p>one</p><p>zero</p></div>"
        );
    }

    #[test]
    fn a_boundary_without_its_marker_is_cheap_to_try_again() {
        use std::time::Instant;
        // After the first call's walk nothing follows the placeholder, so each repeat returns
        // before measuring the segment: 20,000 repeats must not walk it 20,000 times.
        let content = format!(
            r#"<div hidden id="S:0">{}</div>"#,
            "<p>wide</p>".repeat(5000)
        );
        let doc = Document::from(format!(
            r#"<body><div><template id="B:0"></template><span>fallback</span></div>{content}
               <script>{}</script></body>"#,
            r#"$RC("B:0","S:0");"#.repeat(20_000)
        ));
        let started = Instant::now();
        assert_eq!(resolve_streamed_content(&doc), 0);
        let took = started.elapsed();
        assert!(took.as_millis() < 1_000, "{took:?}");
        assert_eq!(doc.select(r#"[id="S:0"]"#).length(), 1);
    }

    #[test]
    fn a_refused_call_is_not_attempted_again() {
        use std::time::Instant;
        // Refused on depth, which walks the whole segment: 20,000 repeats of the call would walk it
        // 20,000 times.
        let placeholder = format!(
            r#"{}<template id="B:0"></template>x<!--/$-->{}"#,
            "<div>".repeat(200),
            "</div>".repeat(200)
        );
        let content = format!(
            r#"<div hidden id="S:0">{}{}{}</div>"#,
            "<div>".repeat(100),
            "<p>wide</p>".repeat(5000),
            "</div>".repeat(100)
        );
        let doc = Document::from(format!(
            r#"<body>{placeholder}{content}<script>{}</script></body>"#,
            r#"$RC("B:0","S:0");"#.repeat(20_000)
        ));
        let started = Instant::now();
        assert_eq!(resolve_streamed_content(&doc), 0);
        let took = started.elapsed();
        assert!(took.as_millis() < 1_000, "{took:?}");
        assert_eq!(doc.select(r#"[id="S:0"]"#).length(), 1);
    }

    #[test]
    fn a_page_without_a_swap_is_untouched() {
        let doc = Document::from("<body><template id=\"B:0\"></template><p>x</p></body>");
        let before = doc.html().to_string();
        assert_eq!(resolve_streamed_content(&doc), 0);
        assert_eq!(doc.html().to_string(), before);
    }
}
