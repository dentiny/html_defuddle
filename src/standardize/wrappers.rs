//! Port of `standardize.ts` -- flattenWrapperElements (lines 1584-1862).
//!
//! One element's subtree, three passes, repeated until a whole round changes nothing: its direct
//! children first, then every block element deepest-first, then a sweep that dissolves whatever
//! survived. This is the pass that turns a CMS's `<div><div><div><p>` scaffolding into a flat run
//! of paragraphs.
//!
//! Four properties of upstream are worth knowing before reading the transcription, because each
//! makes code below look redundant when it is in fact faithful:
//!
//! * **`isWrapperElement` collapses to `!hasDirectInlineContent`.** Its first test is the only
//!   one that can return `false`; every later test that can return `true` is implied by having
//!   got past it -- in particular "no non-empty child text nodes", which is exactly what the
//!   first test ruled out. So the class-name regex, the all-block-children test and the rest
//!   never decide anything. The ladder is transcribed anyway, in upstream's order.
//! * **Only nine tags ever reach `processElement`** -- both callers filter by `BLOCK_ELEMENTS`
//!   (div, section, article, main, aside, header, footer, nav, content). None of them is in
//!   `PRESERVE_ELEMENTS` or `ALLOWED_EMPTY_ELEMENTS`, so those two lookups can never fire from
//!   this pass. Ported as-is: `shouldPreserveElement` is also called on a *child* in case 5,
//!   where the tag is unconstrained.
//! * **Cases 5 and 6 are unreachable.** Case 3 fires for every element without direct inline
//!   content, and cases 5 and 6 are only ever asked about elements that have some -- case 6
//!   re-tests `!hasDirectInlineContent` outright, and case 5 needs a lone block-level element
//!   child that the deepest-first ordering will already have unwrapped or retagged. Both are
//!   transcribed, including case 5's data loss (see there).
//! * **The final sweep's "only paragraphs" branch ignores `shouldPreserveElement`.** A
//!   `<div class="article-content">` or a `<div data-callout>` is protected from the first two
//!   passes and then dissolved by the third the moment its content reduces to paragraphs. That
//!   is upstream's behaviour and the tests below pin it.
//!
//! Upstream's `doc` parameter only feeds `createElement`/`createDocumentFragment`; both are
//! expressed here as in-place tree surgery, so this port takes the element alone. Upstream
//! reports the work via `logDebug`; it is the return value here, as in the other ported passes.

use dom_query::{Matcher, NodeRef, Selection};
use regex::Regex;
use std::collections::HashSet;
use std::sync::LazyLock;

use crate::constants::{
    ALLOWED_EMPTY_ELEMENTS, BLOCK_ELEMENTS, BLOCK_LEVEL_ELEMENTS, INLINE_ELEMENTS,
    PRESERVE_ELEMENTS,
};
use crate::dom::{class_name, closest_match, compile, tag_name};

/// Upstream's `BLOCK_ELEMENTS_SET`: the tags this pass is allowed to act on.
static BLOCK: LazyLock<HashSet<&'static str>> =
    LazyLock::new(|| BLOCK_ELEMENTS.iter().copied().collect());

static BLOCK_LEVEL: LazyLock<HashSet<&'static str>> =
    LazyLock::new(|| BLOCK_LEVEL_ELEMENTS.iter().copied().collect());

static INLINE: LazyLock<HashSet<&'static str>> =
    LazyLock::new(|| INLINE_ELEMENTS.iter().copied().collect());

static PRESERVE: LazyLock<HashSet<&'static str>> =
    LazyLock::new(|| PRESERVE_ELEMENTS.iter().copied().collect());

static ALLOWED_EMPTY: LazyLock<HashSet<&'static str>> =
    LazyLock::new(|| ALLOWED_EMPTY_ELEMENTS.iter().copied().collect());

/// Upstream's `BLOCK_ELEMENTS_SELECTOR`, which is `BLOCK_ELEMENTS.join(',')`.
static BLOCK_SELECTOR: LazyLock<Option<Matcher>> =
    LazyLock::new(|| compile(&BLOCK_ELEMENTS.join(",")));

static SVG: LazyLock<Option<Matcher>> = LazyLock::new(|| compile("svg"));

static DATA_CALLOUT: LazyLock<Option<Matcher>> = LazyLock::new(|| compile("[data-callout]"));

/// Class names that mark an element as editorial content rather than layout.
///
/// Substring matching, as upstream -- `main` also matches `domain`, `content` also matches
/// `content-ad`. Applied to a lowercased class attribute, so no `(?i)` is needed.
static SEMANTIC_CLASS: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?:article|main|content|footnote|reference|bibliography)").unwrap()
});

/// Class names that mark an element as layout scaffolding.
///
/// `(?i)` mirrors upstream's `/i` flag, which is itself redundant there: the string has already
/// been lowercased. Substring matching again, so `col` matches `colour` and `row` matches
/// `arrow` -- broad by accident, but moot, since the test it guards never decides anything.
static WRAPPER_CLASS: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(?:wrapper|container|layout|row|col|grid|flex|outer|inner|content-area)")
        .unwrap()
});

/// Roles that mark an element as a landmark worth keeping intact.
const SEMANTIC_ROLES: [&str; 5] = ["article", "main", "navigation", "banner", "contentinfo"];

/// True when `el` is an `<svg>` or lives inside one.
///
/// Upstream is `el.closest?.('svg') !== null || el.namespaceURI === SVG_NS`. The namespace half
/// exists only because linkedom may not set `namespaceURI`; html5ever always does, but there is
/// no namespace accessor on `NodeRef`, and the `closest` half already covers every element the
/// namespace test would -- an SVG-namespaced node is by construction inside an `<svg>`.
fn is_svg_element(el: &NodeRef<'_>) -> bool {
    SVG.as_ref().is_some_and(|m| closest_match(el, m).is_some())
}

/// True when `el` holds text or an inline element as a *direct* child.
///
/// The signal that a `<div>` is being used as a paragraph rather than as a box, which is what
/// keeps it from being unwrapped and its text spilled into the parent.
fn has_direct_inline_content(el: &NodeRef<'_>) -> bool {
    // Naming trap: `dom_query`'s `children()` is the DOM's `childNodes` (text and comments
    // included) and its `element_children()` is the DOM's `children`. Both appear throughout
    // this file, and upstream distinguishes them at nearly every step.
    for child in el.children() {
        if child.is_text() && !child.text().trim().is_empty() {
            return true;
        }
        if child.is_element() && INLINE.contains(tag_name(&child).as_str()) {
            return true;
        }
    }
    false
}

/// True when `el` carries structure or semantics that flattening must not destroy.
fn should_preserve_element(el: &NodeRef<'_>) -> bool {
    let tag = tag_name(el);

    if is_svg_element(el) {
        return true;
    }

    if PRESERVE.contains(tag.as_str()) {
        return true;
    }

    // Upstream's `el.getAttribute('data-callout') || el.closest('[data-callout]')`. The attribute
    // test is subsumed by `closest`, which tests the element itself first -- except for
    // `data-callout=""`, which is falsy in JavaScript and still matched by the selector. Both
    // halves are kept so the predicate reads like upstream's.
    if el.attr("data-callout").is_some_and(|v| !v.is_empty()) {
        return true;
    }
    if DATA_CALLOUT
        .as_ref()
        .is_some_and(|m| closest_match(el, m).is_some())
    {
        return true;
    }

    if let Some(role) = el.attr("role") {
        if SEMANTIC_ROLES.contains(&&*role) {
            return true;
        }
    }

    let class = class_name(el);
    if !class.is_empty() && SEMANTIC_CLASS.is_match(&class.to_lowercase()) {
        return true;
    }

    // A wrapper is preserved by association: if any element child is itself content-bearing,
    // dissolving the parent would break the relationship between them.
    let children = el.element_children();
    let has_preserved_elements = children.iter().any(|child| {
        if PRESERVE.contains(tag_name(child).as_str()) {
            return true;
        }
        if child.attr("role").is_some_and(|r| &*r == "article") {
            return true;
        }
        let child_class = class_name(child);
        !child_class.is_empty() && SEMANTIC_CLASS.is_match(&child_class.to_lowercase())
    });
    has_preserved_elements
}

/// True when `el` is layout scaffolding rather than content.
///
/// Equivalent to `!has_direct_inline_content(el)` -- see the module docs for why. Transcribed as
/// the full ladder so it stays diffable against upstream.
fn is_wrapper_element(el: &NodeRef<'_>) -> bool {
    if has_direct_inline_content(el) {
        return false;
    }

    if el.text().trim().is_empty() {
        return true;
    }

    let children = el.element_children();
    if children.is_empty() {
        return true;
    }

    let all_block_elements = children
        .iter()
        .all(|child| BLOCK_LEVEL.contains(tag_name(child).as_str()));
    if all_block_elements {
        return true;
    }

    let class = class_name(el).to_lowercase();
    if WRAPPER_CLASS.is_match(&class) {
        return true;
    }

    let text_nodes = el
        .children()
        .into_iter()
        .filter(|node| node.is_text() && !node.text().trim().is_empty())
        .count();
    if text_nodes == 0 {
        return true;
    }

    let has_only_block_elements = !children.is_empty()
        && !children
            .iter()
            .any(|child| INLINE.contains(tag_name(child).as_str()));
    has_only_block_elements
}

/// Replace `el` with its child nodes, in order.
///
/// Upstream moves every child into a `DocumentFragment` and calls `el.replaceWith(fragment)`;
/// moving each child to just before `el` and then removing `el` lands the same nodes in the same
/// order at the same position, without needing a `Document` handle.
///
/// Deliberately not `crate::dom::unwrap_element`, for the reason given in `bare_spans.rs`: that
/// goes through `unwrap_node`, which declines when the parent is a non-element or is itself
/// parentless, and this pass is called on subtree roots that may sit directly under a fragment.
/// The parentless case even matches upstream's quirk -- the children end up detached, exactly as
/// they do when they have been moved into a fragment that `replaceWith` then refuses to insert.
fn unwrap_in_place(el: &NodeRef<'_>) {
    while let Some(child) = el.first_child() {
        el.insert_before(&child.id);
    }
    el.remove_from_parent();
}

/// Number of `BLOCK_ELEMENTS` ancestors above `el`.
///
/// Upstream writes this twice, identically: once inline as case 6's `nestingDepth` and once as
/// `getDepth` inside the second pass's sort comparator. One copy here. Note that the walk runs
/// past the pass's own subtree root all the way to the document, so wrappers *outside* the scope
/// count towards the depth -- upstream's behaviour, and it matters because the depth decides
/// both case 6 and the processing order.
fn block_ancestor_depth(el: &NodeRef<'_>) -> usize {
    let mut depth = 0;
    // `parentElement` stops at the document; filtering to elements is the same chain.
    let mut parent = el.parent().filter(|p| p.is_element());
    while let Some(p) = parent {
        if BLOCK.contains(tag_name(&p).as_str()) {
            depth += 1;
        }
        parent = p.parent().filter(|n| n.is_element());
    }
    depth
}

/// Apply the first matching flattening rule to `el`, within the subtree rooted at `root`.
///
/// Returns true when `el` was changed, which is also upstream's `processedCount++`.
fn process_element(el: &NodeRef<'_>, root: &NodeRef<'_>) -> bool {
    if el.parent().is_none() || should_preserve_element(el) {
        return false;
    }
    let tag = tag_name(el);

    // Case 1: truly empty and not a void element.
    if !ALLOWED_EMPTY.contains(tag.as_str())
        && el.element_children().is_empty()
        && el.text().trim().is_empty()
    {
        el.remove_from_parent();
        return true;
    }

    // Case 2: a direct child of the subtree root gets flattened on weaker evidence than anything
    // deeper -- any element children at all, none of them inline, and it goes.
    if el.parent().map(|p| p.id) == Some(root.id) {
        let children = el.element_children();
        let has_only_block_elements = !children.is_empty()
            && !children
                .iter()
                .any(|child| INLINE.contains(tag_name(child).as_str()));

        if has_only_block_elements {
            unwrap_in_place(el);
            return true;
        }
    }

    // Case 3: scaffolding.
    if is_wrapper_element(el) {
        unwrap_in_place(el);
        return true;
    }

    // Case 4: a block used as a paragraph becomes one. Upstream builds a fresh `<p>` and moves
    // the children into it; renaming in place and clearing the attributes produces the same tree
    // -- same tag, same children, same position, and no attributes, since upstream's new element
    // is created empty. Dropping the attributes is load-bearing: later passes branch on class.
    let child_nodes = el.children();
    let has_only_inline_or_text = !child_nodes.is_empty()
        && child_nodes.iter().all(|child| {
            child.is_text() || (child.is_element() && INLINE.contains(tag_name(child).as_str()))
        });

    if has_only_inline_or_text && !el.text().trim().is_empty() {
        el.rename("p");
        el.remove_all_attrs();
        return true;
    }

    // Case 5: a lone block-level child replaces its parent.
    let element_children = el.element_children();
    if element_children.len() == 1 {
        let child = element_children[0];
        let child_tag = tag_name(&child);

        if BLOCK.contains(child_tag.as_str()) && !should_preserve_element(&child) {
            // Surprise, ported as-is: `el.replaceWith(child)` promotes the one element child and
            // *discards* everything else `el` held -- text nodes, comments, `<br>`s. Reaching
            // here needs direct inline content (case 3 would have fired otherwise), so the text
            // that gets dropped is by definition non-empty. Unreachable in practice: the
            // deepest-first ordering unwraps or retags such a child before its parent is seen.
            el.insert_before(&child.id);
            el.remove_from_parent();
            return true;
        }
    }

    // Case 6: anything nested inside another block gets merged upwards.
    let nesting_depth = block_ancestor_depth(el);

    // Dead in practice: case 3 already returned for every element without direct inline content.
    if nesting_depth > 0 && !has_direct_inline_content(el) {
        unwrap_in_place(el);
        return true;
    }

    false
}

/// First pass: the subtree root's own block children.
fn process_top_level_elements(root: &NodeRef<'_>, count: &mut usize) -> bool {
    let top_elements: Vec<NodeRef<'_>> = root
        .element_children()
        .into_iter()
        .filter(|el| BLOCK.contains(tag_name(el).as_str()))
        .collect();

    let mut modified = false;
    for el in top_elements {
        if process_element(&el, root) {
            *count += 1;
            modified = true;
        }
    }
    modified
}

/// Second pass: every block element in the subtree, deepest first.
fn process_remaining_elements(root: &NodeRef<'_>, count: &mut usize) -> bool {
    let Some(matcher) = BLOCK_SELECTOR.as_ref() else {
        // Nine literal tag names, so unreachable; keeps the pass inert rather than panicking if
        // the selector engine ever regresses.
        return false;
    };

    // `Array.from(querySelectorAll(...))` is a snapshot taken before any mutation, and so is
    // this: `select_matcher` collects, which also releases the arena borrow that mutating during
    // iteration would otherwise panic on.
    let mut all_elements: Vec<(usize, NodeRef<'_>)> = Selection::from(*root)
        .select_matcher(matcher)
        .nodes()
        .iter()
        .map(|el| (block_ancestor_depth(el), *el))
        .collect();

    // Upstream sorts by depth descending with a comparator that recomputes the depth on every
    // comparison; since no mutation happens until the sort is finished, computing each depth once
    // up front is the same ordering for less work. `sort_by` is stable, as `Array#sort` is, so
    // equal depths stay in document order -- which is load-bearing, because a parent and child
    // pair is only guaranteed to be ordered by the depth key itself.
    all_elements.sort_by_key(|(depth, _)| std::cmp::Reverse(*depth));

    let mut modified = false;
    for (_, el) in all_elements {
        if process_element(&el, root) {
            *count += 1;
            modified = true;
        }
    }
    modified
}

/// Third pass: dissolve paragraph-only blocks and any remaining scaffolding.
fn final_cleanup(root: &NodeRef<'_>, count: &mut usize) -> bool {
    let Some(matcher) = BLOCK_SELECTOR.as_ref() else {
        return false;
    };

    let remaining = Selection::from(*root)
        .select_matcher(matcher)
        .nodes()
        .to_vec();
    let mut modified = false;

    for el in remaining {
        let children = el.element_children();
        let only_paragraphs = !children.is_empty() && children.iter().all(|c| tag_name(c) == "p");

        // No `parentNode` guard here, unlike `processElement` -- upstream has none either, and it
        // is safe for the same reason: unwrapping promotes descendants rather than orphaning
        // them, so nothing in this freshly queried list can be detached by an earlier iteration.
        //
        // The `only_paragraphs` branch short-circuits before `shouldPreserveElement` is ever
        // consulted, so preservation does not protect an element whose content has been reduced
        // to paragraphs by the earlier passes. See the module docs.
        if only_paragraphs || (!should_preserve_element(&el) && is_wrapper_element(&el)) {
            unwrap_in_place(&el);
            *count += 1;
            modified = true;
        }
    }
    modified
}

/// Flatten layout wrappers inside `element`, leaving the content they held in place.
///
/// Runs the three passes in order and repeats the whole round until none of them changes
/// anything: unwrapping one level exposes the next, and a single round would leave nested
/// scaffolding half-flattened. `element` itself is never unwrapped -- the first pass looks at its
/// children and the other two at its descendants.
///
/// Returns the number of elements removed, unwrapped or retagged.
pub fn flatten_wrapper_elements(element: &NodeRef<'_>) -> usize {
    let mut processed_count = 0usize;

    // Upstream's `do { ... } while (keepProcessing)`. All three passes run on every round -- the
    // `if pass()` form never short-circuits -- and the loop terminates because every pass that
    // reports a change has either removed an element or retagged one to `<p>`, which no longer
    // matches `BLOCK_ELEMENTS` and so cannot be seen again.
    loop {
        let mut keep_processing = false;
        if process_top_level_elements(element, &mut processed_count) {
            keep_processing = true;
        }
        if process_remaining_elements(element, &mut processed_count) {
            keep_processing = true;
        }
        if final_cleanup(element, &mut processed_count) {
            keep_processing = true;
        }
        if !keep_processing {
            break;
        }
    }

    processed_count
}

#[cfg(test)]
mod tests {
    use super::*;
    use dom_query::Document;

    fn body(html: &str) -> Document {
        Document::from(&format!("<body>{html}</body>")[..])
    }

    fn run(doc: &Document) -> usize {
        flatten_wrapper_elements(&doc.body().expect("body"))
    }

    #[test]
    fn collapses_nested_wrappers_to_their_content() {
        let doc = body(r#"<div class="wrapper"><div class="inner"><p>Hello world</p></div></div>"#);
        assert_eq!(run(&doc), 2, "one unwrap per level");
        let html = doc.html();
        assert!(!html.contains("<div"), "both wrappers must go: {html}");
        assert!(html.contains("<p>Hello world</p>"), "{html}");
    }

    #[test]
    fn a_div_of_inline_content_becomes_a_paragraph() {
        // The case a naive port fails: unwrapping on "no block children" alone would spill the
        // text into the body as a bare text node. Upstream's `hasDirectInlineContent` guard sends
        // it to case 4 instead, which retags the div -- and drops its attributes on the way.
        let doc = body(r#"<div id="t">Hello <b>world</b></div>"#);
        assert_eq!(run(&doc), 1);
        let html = doc.html();
        assert!(html.contains("<p>Hello <b>world</b></p>"), "{html}");
        assert!(
            !html.contains("id=\"t\""),
            "the new p is attribute-free: {html}"
        );
    }

    #[test]
    fn mixed_blocks_flatten_to_a_run_of_paragraphs() {
        let doc = body(r#"<section id="s"><div>Intro text</div><div><p>Body</p></div></section>"#);
        assert_eq!(
            run(&doc),
            3,
            "section unwrapped, one div retagged, one unwrapped"
        );
        let html = doc.html();
        assert!(
            !html.contains("<section") && !html.contains("<div"),
            "{html}"
        );
        assert!(html.contains("<p>Intro text</p><p>Body</p>"), "{html}");
    }

    #[test]
    fn removes_an_empty_block() {
        let doc = body(r#"<div id="gone">  </div><p>keep</p>"#);
        assert_eq!(run(&doc), 1);
        let html = doc.html();
        assert!(!html.contains("gone") && html.contains("keep"), "{html}");
    }

    #[test]
    fn keeps_a_wrapper_whose_child_is_a_list() {
        // `hasPreservedElements`: the div is protected by what it contains, not by what it is.
        let doc = body(r#"<div id="w"><ul><li>one</li><li>two</li></ul></div>"#);
        assert_eq!(run(&doc), 0);
        let html = doc.html();
        assert!(html.contains("id=\"w\"") && html.contains("<ul>"), "{html}");
    }

    #[test]
    fn keeps_a_callout_subtree_including_its_inner_divs() {
        // The inner div has no `data-callout` of its own and would otherwise be retagged to `<p>`
        // by case 4, which in the next round would leave the callout holding only paragraphs and
        // trip the final sweep's `only_paragraphs` branch -- destroying the callout. The
        // `closest('[data-callout]')` half of `shouldPreserveElement` is what prevents that.
        let doc = body(
            r#"<div data-callout="note"><div class="cb">Warning <span>here</span></div></div>"#,
        );
        assert_eq!(run(&doc), 0);
        let html = doc.html();
        assert!(html.contains("data-callout=\"note\""), "{html}");
        assert!(html.contains("class=\"cb\""), "{html}");
    }

    #[test]
    fn the_final_sweep_dissolves_even_a_preserved_paragraph_only_block() {
        // Ported surprise: `only_paragraphs` is checked before `shouldPreserveElement`, so the
        // semantic class that protected this div from the first two passes does not save it here.
        let doc = body(r#"<div class="article-content"><p>a</p><p>b</p></div>"#);
        assert_eq!(run(&doc), 1);
        let html = doc.html();
        assert!(
            !html.contains("article-content"),
            "upstream unwraps it anyway: {html}"
        );
        assert!(html.contains("<p>a</p><p>b</p>"), "{html}");
    }

    #[test]
    fn leaves_the_subtree_root_alone() {
        let doc = Document::from(r#"<body><div id="root"><div><p>x</p></div></div></body>"#);
        let root = doc.select("#root").nodes()[0];
        assert_eq!(flatten_wrapper_elements(&root), 1);
        let html = doc.html();
        assert!(
            html.contains("id=\"root\""),
            "the scope is never unwrapped: {html}"
        );
        assert!(html.contains("<p>x</p>"), "{html}");
    }
}
