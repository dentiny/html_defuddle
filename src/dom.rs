//! The DOM seam.
//!
//! Defuddle is written against the browser DOM; `dom_query` is an arena tree over html5ever.
//! Everything that bridges the two lives here, so the ported modules read as closely as possible
//! to the TypeScript they came from and only this file knows which crate is underneath.
//!
//! Two differences matter and are handled here rather than at every call site:
//!
//! * **`closest()` does not exist.** `NodeRef::ancestors` returns the chain, so [`closest`] walks
//!   it. Note the browser's `closest()` tests the element *itself* first; ours does too.
//! * **Selectors can fail to compile.** `Document::select` panics on a selector the engine cannot
//!   parse, which is unacceptable when the tables come from upstream and may outrun the engine.
//!   Note that `try_select` is *not* the answer: it returns `None` both for a parse failure and
//!   for a selector that simply matched nothing, so it cannot tell a porting gap from an ordinary
//!   miss. [`compile`] uses `Matcher::new`, which is the parse step alone.

use dom_query::{Document, Matcher, NodeId, NodeRef, Selection};
use regex::Regex;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::LazyLock;

use crate::constants::{FOOTNOTE_INLINE_REFERENCES, FOOTNOTE_LIST_SELECTORS};

static ENTITY: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"&#?\w+;").unwrap());

/// A map keyed by node, hashed with [`FxHasher`].
pub(crate) type NodeMap<V> = HashMap<NodeId, V, BuildHasherDefault<FxHasher>>;

/// A map keyed by string, hashed with [`FxHasher`] and looked up by `&str`.
type StrMap<V> = HashMap<String, V, BuildHasherDefault<FxHasher>>;

/// rustc's Fx hash: a rotate, an xor and a multiply per eight bytes.
///
/// For the maps here SipHash's resistance to chosen keys buys nothing -- every key is a selector
/// table's or a node id, and a page's strings only ever look up -- while its cost was most of
/// what a lookup cost.
#[derive(Default, Clone, Copy)]
pub(crate) struct FxHasher(u64);

impl FxHasher {
    #[inline]
    fn add(&mut self, word: u64) {
        self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let (chunks, rest) = bytes.as_chunks::<8>();
        for chunk in chunks {
            self.add(u64::from_le_bytes(*chunk));
        }
        if !rest.is_empty() {
            let mut last = [0u8; 8];
            last[..rest.len()].copy_from_slice(rest);
            self.add(u64::from_le_bytes(last));
        }
    }

    #[inline]
    fn write_u8(&mut self, n: u8) {
        self.add(u64::from(n));
    }

    #[inline]
    fn write_usize(&mut self, n: usize) {
        self.add(n as u64);
    }
}

/// Nearest ancestor-or-self matching `selector`, mirroring `Element.closest()`.
pub fn closest<'a>(node: &NodeRef<'a>, selector: &str) -> Option<NodeRef<'a>> {
    if node.is(selector) {
        return Some(*node);
    }
    node.ancestors(None).into_iter().find(|a| a.is(selector))
}

/// [`closest`] against a pre-compiled matcher.
///
/// The string form re-parses the selector on every call, which is fine once per document and
/// ruinous inside a loop over every element.
///
/// One selector cache serves the whole chain, and the chain is walked lazily: `is_match` builds a
/// cache for every element it tests, and `ancestors` collects the chain before the first test.
pub fn closest_match<'a>(node: &NodeRef<'a>, matcher: &Matcher) -> Option<NodeRef<'a>> {
    let mut caches = Default::default();
    let mut matches =
        |n: &NodeRef<'a>| n.is_element() && matcher.match_element_with_caches(n, &mut caches);
    if matches(node) {
        return Some(*node);
    }
    node.ancestors_it(None).find(|a| matches(a))
}

/// What each of `matchers` selects among the descendants of `root`, from one walk of the subtree.
///
/// The same elements in the same order that `Selection::from(*root).select_matcher(m)` returns
/// for each `m` -- this is its walk, `descendants_it`, with each matcher keeping its own selector
/// cache as that walk does -- but the subtree is walked once however many matchers there are.
pub fn select_each<'a>(root: &NodeRef<'a>, matchers: &[&Matcher]) -> Vec<Vec<NodeRef<'a>>> {
    let mut found: Vec<Vec<NodeRef<'a>>> = vec![Vec::new(); matchers.len()];
    let mut caches: Vec<_> = matchers.iter().map(|_| Default::default()).collect();
    for node in root.descendants_it() {
        if !node.is_element() {
            continue;
        }
        for ((matcher, cache), hits) in matchers.iter().zip(caches.iter_mut()).zip(found.iter_mut())
        {
            if matcher.match_element_with_caches(&node, cache) {
                hits.push(node);
            }
        }
    }
    found
}

/// True when the node or any ancestor matches `matcher`.
pub fn has_ancestor_match(node: &NodeRef<'_>, matcher: &Matcher) -> bool {
    closest_match(node, matcher).is_some()
}

/// Compile a selector, or `None` if this engine cannot parse it.
///
/// Compiling is worth doing once and caching: the exact-selector table alone is ~200 selectors,
/// and re-parsing all of them per document would cost more than the matching does.
pub fn compile(selector: &str) -> Option<Matcher> {
    Matcher::new(selector).ok()
}

/// Compile a table of selectors, dropping any this engine cannot parse.
pub fn compile_all(selectors: &[&str]) -> Vec<Matcher> {
    selectors.iter().filter_map(|s| compile(s)).collect()
}

/// The comma-separated selector list a generated table stands for.
///
/// `FOOTNOTE_INLINE_REFERENCES` and `FOOTNOTE_LIST_SELECTORS` are already-joined *strings*
/// upstream, and the generated `constants.rs` stores each of them as one entry per **character**
/// of that string, so joining them on `,` yields `d,i,v,.,f,...`, which does not compile, and a
/// `None` matcher turns its check off without an error. Concatenating restores the original
/// selector exactly. The shape is detected rather than assumed, so a table regenerated as a real
/// list still joins on `,` -- unless every entry is one character long, which reads as the split
/// shape (`join_selectors_reads_the_split_shape_and_a_real_list`).
pub fn join_selectors(table: &[&str]) -> String {
    if table.iter().all(|s| s.chars().count() <= 1) {
        table.concat()
    } else {
        table.join(",")
    }
}

/// The two footnote tables as upstream joins them, matched member by member: one copy of the
/// matchers for every pass. `None` when a table does not compile, which turns each check that
/// reads it off without an error -- upstream's `removeBySelector` and `scoreNonContentBlock` catch
/// that failure, while its footnote pass and content scorer would fail the parse instead -- so
/// `the_footnote_tables_compile` keeps them `Some`.
pub(crate) static FOOTNOTE_LISTS: LazyLock<Option<IndexedList>> =
    LazyLock::new(|| IndexedList::new(&join_selectors(FOOTNOTE_LIST_SELECTORS)));
pub(crate) static FOOTNOTE_INLINE_REFS: LazyLock<Option<IndexedList>> =
    LazyLock::new(|| IndexedList::new(&join_selectors(FOOTNOTE_INLINE_REFERENCES)));

/// The selectors in `candidates` that this engine cannot compile.
///
/// Asserted empty by the tests. The tables are generated from upstream defuddle, so an
/// unsupported construct is a porting gap to find and fix -- and one that would otherwise
/// surface as the port silently keeping boilerplate the original removes, which is far harder
/// to diagnose from extraction output than from a list of bad selectors.
pub fn unsupported<'a, I: IntoIterator<Item = &'a str>>(candidates: I) -> Vec<&'a str> {
    candidates
        .into_iter()
        .filter(|sel| Matcher::new(sel).is_err())
        .collect()
}

/// True when `ancestor` contains `node`, mirroring `Node.contains` -- which is true for self.
pub fn contains(ancestor: &NodeRef<'_>, node: &NodeRef<'_>) -> bool {
    ancestor.id == node.id || node.ancestors(None).iter().any(|a| a.id == ancestor.id)
}

/// Replace an element with its children, mirroring defuddle's `unwrapElement`.
///
/// `dom_query`'s `unwrap_node` removes a node's *parent*, which is the inverse of what is
/// wanted -- so it is called on a child, which promotes every sibling and drops the element.
/// An element with no children has nothing to promote and is simply removed.
pub fn unwrap_element(el: &NodeRef<'_>) {
    match el.first_child() {
        Some(child) => child.unwrap_node(),
        None => el.remove_from_parent(),
    }
}

/// Remove every `<template>`, contents and all. Returns how many were removed.
///
/// Almost nothing inside a template is page text. An inert template renders nothing until script
/// clones it: client-side templating (`{{title}}`, `<%= item %>`), cart drawers, login and consent
/// dialogs, React's empty streaming placeholders. A declarative shadow root (`shadowrootmode`, or
/// the older `shadowroot`) does render, but what it holds is a component's own chrome, while the
/// page's content is the host's light-DOM children, which stay. Dropping both is deliberate and has
/// a cost, measured on 20,000 crawl pages: Alpine `x-if` branches can hold the only copy of text a
/// browser renders (an astanahub.com article, and caminocompany.com's whole product listing in its
/// grid and list views), and one page's only text was a shadow root (an AI-built site preview).
///
/// Leaving templates in place is not the same as removing them. html5ever parks template contents
/// in a separate fragment, so no selector and no `text()` reaches them, and standardize's
/// empty-element pass deletes the element before output. Until then, though, it is an element
/// child of its host, and flattenWrapperElements turns a host into a `<p>` only when every child
/// is text or inline. On the Porsche dealer pages every option's label then ran into the next
/// (`All Models718/Boxster/Cayman (0)911 (0)Taycan (0)...`).
///
/// Upstream mostly reaches the same text by another route. linkedom keeps a template's children as
/// ordinary nodes and keeps the `<template>` element around them, and the markdown converter drops
/// that element whole. The exception is a template inside `<pre>`, which upstream's code-block
/// pass rebuilds from its text content: four Trustindex review widgets in the sample, whose
/// reviews upstream emits and this port does not. Upstream drops the Alpine and shadow-root text
/// above too.
///
/// This replaced hoisting every template's content into the tree (cf8a8d8), which made all of it
/// text. Removing the hoist changes production text on 91 of the 20,000 pages, all with templates,
/// and 89 lose 272K characters: 220K on six Porsche dealer pages that repeated a `// TODO` comment
/// the design system leaves in each option's shadow root, 18K of templating placeholders, UI
/// strings and JSON on 75 pages, and 34K of real text on 8 -- the Alpine listing and article above,
/// two review widgets, the shadow-root preview, a product description, an episode list and a
/// quick-view copy of a product page. It also raised the template pages on which the port's own text
/// matches upstream's exactly from 616 to 690 of 964.
/// The React streaming-SSR fixture the hoist was written for read the same with it or without
/// it: its one template is an empty placeholder, and its article is streamed into place by
/// [`crate::streamed::resolve_streamed_content`], which runs before this.
pub fn remove_templates(doc: &Document) -> usize {
    // Only templates in the main tree match. One nested in another's contents goes with it.
    let templates: Vec<_> = doc.select("template").nodes().to_vec();
    for template in &templates {
        template.remove_from_parent();
    }
    templates.len()
}

/// Lowercase tag name, or an empty string for non-elements.
pub fn tag_name(node: &NodeRef<'_>) -> String {
    node.node_name()
        .map(|n| n.to_lowercase())
        .unwrap_or_default()
}

/// An element's `class` attribute, or an empty string.
///
/// Mirrors defuddle's `getClassName`, which exists because `className` is an `SVGAnimatedString`
/// on SVG elements rather than a string.
pub fn class_name(node: &NodeRef<'_>) -> String {
    node.attr("class")
        .map(|c| c.to_string())
        .unwrap_or_default()
}

/// Whether a class or id string holds one of `words`, each class read on its own: joining across classes
/// would make `updates-overlay bg-light box` a lightbox. `words` is sorted, since it is binary-searched.
pub fn names_any(name: &str, words: &[&str]) -> bool {
    debug_assert!(
        words.is_sorted(),
        "a word list is binary-searched, so it must be sorted"
    );
    name.split_ascii_whitespace()
        .any(|class| class_names_any(class, words))
}

/// Whether an element's class or id holds one of `words` ([`names_any`]).
pub fn element_names_any(node: &NodeRef<'_>, words: &[&str]) -> bool {
    names_any(&class_name(node), words) || names_any(&node.attr("id").unwrap_or_default(), words)
}

/// Whether one class name or id holds one of `words`: a word of it, or two adjacent words joined.
fn class_names_any(name: &str, words: &[&str]) -> bool {
    let mut parts: Vec<String> = Vec::new();
    for token in name.split(|c: char| !c.is_ascii_alphanumeric()) {
        // camelCase and PascalCase name words too: `overlayContainer`, `SignupModal`.
        let mut part = String::new();
        let mut previous_lower = false;
        for c in token.chars() {
            if c.is_ascii_uppercase() && previous_lower && !part.is_empty() {
                parts.push(std::mem::take(&mut part));
            }
            previous_lower = c.is_ascii_lowercase() || c.is_ascii_digit();
            part.push(c.to_ascii_lowercase());
        }
        if !part.is_empty() {
            parts.push(part);
        }
    }
    let known = |w: &str| words.binary_search(&w).is_ok();
    parts.iter().any(|w| known(w))
        || parts
            .windows(2)
            .any(|pair| known(&format!("{}{}", pair[0], pair[1])))
}

/// Word count, counting CJK codepoints individually.
///
/// A faithful port of `countWords` in `utils.ts`. CJK scripts do not space their words, so
/// splitting on whitespace would score a dense Japanese paragraph as one word and drop it from
/// every threshold defuddle applies. BMP ranges only, as upstream.
pub fn count_words(text: &str) -> usize {
    let mut cjk = 0usize;
    let mut words = 0usize;
    let mut in_word = false;

    for ch in text.chars() {
        let c = ch as u32;
        if is_cjk(c) {
            cjk += 1;
            in_word = false;
        } else if c <= 32 {
            in_word = false;
        } else if !in_word {
            words += 1;
            in_word = true;
        }
    }

    cjk + words
}

/// The code points [`count_words`] counts one by one: BMP ranges only, as upstream.
pub(crate) fn is_cjk(c: u32) -> bool {
    (0x3040..=0x309f).contains(&c)   // Hiragana
        || (0x30a0..=0x30ff).contains(&c)   // Katakana
        || (0x3400..=0x4dbf).contains(&c)   // CJK Extension A
        || (0x4e00..=0x9fff).contains(&c)   // CJK Unified Ideographs
        || (0xf900..=0xfaff).contains(&c)   // CJK Compatibility Ideographs
        || (0xac00..=0xd7af).contains(&c) // Hangul
}

/// Whether [`count_words`] is inside a word after reading `ch`, whatever came before it.
pub(crate) fn in_word_after(ch: char) -> bool {
    let c = ch as u32;
    !is_cjk(c) && c > 32
}

/// Word count of an HTML fragment, tags stripped and common entities decoded.
///
/// A faithful port of `countHtmlWords`. Deliberately string-based rather than a DOM parse:
/// the retry ladder calls it on every rung, and re-parsing the output just to count it would
/// double the cost of a mechanism that already runs the pipeline several times.
pub fn count_html_words(content: &str) -> usize {
    let mut text = String::with_capacity(content.len());
    let mut in_tag = false;
    for ch in content.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => {
                in_tag = false;
                text.push(' ');
            }
            c if !in_tag => text.push(c),
            _ => {}
        }
    }

    let decoded = text
        .replace("&nbsp;", " ")
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"");
    // Any remaining entity (&#8212;, &mdash;) becomes a space, as upstream's two catch-all
    // substitutions do.
    let cleaned = ENTITY.replace_all(&decoded, " ");

    count_words(&cleaned)
}

/// True when any class token is a responsive show utility (`sm:block`, `lg:flex`, ...).
///
/// A faithful port of `hasResponsiveShowClass`. An element carrying both `hidden` and `sm:flex`
/// is visible at some breakpoint, so the hidden-class heuristics must leave it alone.
pub fn has_responsive_show_class(class_attr: &str) -> bool {
    const PREFIXES: [&str; 5] = ["sm:", "md:", "lg:", "xl:", "2xl:"];
    const DISPLAYS: [&str; 6] = ["block", "flex", "grid", "inline", "table", "contents"];

    class_attr.split_whitespace().any(|token| {
        let rest = PREFIXES
            .iter()
            .find_map(|p| token.strip_prefix(p))
            .or_else(|| {
                token
                    .strip_prefix("min-[")
                    .and_then(|_| token.split_once(':'))
                    .map(|(_, r)| r)
            })
            .or_else(|| {
                token
                    .strip_prefix("max-[")
                    .and_then(|_| token.split_once(':'))
                    .map(|(_, r)| r)
            });
        rest.is_some_and(|r| DISPLAYS.iter().any(|d| r.starts_with(d)))
    })
}

/// Snapshot descendants in document order so callers can mutate the tree afterwards.
pub(crate) fn select_all<'a>(root: &NodeRef<'a>, matcher: &Matcher) -> Vec<NodeRef<'a>> {
    Selection::from(*root)
        .select_matcher(matcher)
        .nodes()
        .to_vec()
}

pub(crate) fn select_first<'a>(root: &NodeRef<'a>, matcher: &Matcher) -> Option<NodeRef<'a>> {
    Selection::from(*root)
        .select_single_matcher(matcher)
        .nodes()
        .first()
        .copied()
}

pub(crate) fn select_all_optional<'a>(
    root: &NodeRef<'a>,
    matcher: &Option<Matcher>,
) -> Vec<NodeRef<'a>> {
    matcher
        .as_ref()
        .map_or_else(Vec::new, |m| select_all(root, m))
}

pub(crate) fn select_first_optional<'a>(
    root: &NodeRef<'a>,
    matcher: &Option<Matcher>,
) -> Option<NodeRef<'a>> {
    select_first(root, matcher.as_ref()?)
}

pub(crate) fn has_descendant(root: &NodeRef<'_>, matcher: &Matcher) -> bool {
    select_first(root, matcher).is_some()
}

pub(crate) fn attr_eq(node: &NodeRef<'_>, name: &str, value: &str) -> bool {
    node.attr(name).is_some_and(|v| &*v == value)
}

pub(crate) fn parent_element<'a>(node: &NodeRef<'a>) -> Option<NodeRef<'a>> {
    node.parent().filter(|p| p.is_element())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unwrap_element_promotes_children_and_drops_the_wrapper() {
        let doc = Document::from(r#"<body><div id="w"><p>a</p><p>b</p></div></body>"#);
        unwrap_element(&doc.select("#w").nodes()[0]);
        let html = doc.html();
        assert!(
            html.contains("<p>a</p><p>b</p>"),
            "children must survive in order: {html}"
        );
        assert!(!html.contains("id=\"w\""), "wrapper must be gone: {html}");
    }

    #[test]
    fn unwrap_element_removes_a_childless_element() {
        let doc = Document::from(r#"<body><p>keep</p><span id="e"></span></body>"#);
        unwrap_element(&doc.select("#e").nodes()[0]);
        let html = doc.html();
        assert!(html.contains("keep") && !html.contains("id=\"e\""));
    }

    #[test]
    fn a_fragment_with_a_meta_charset_cut_short_parses() {
        // The passes that rebuild markup parse it again as a fragment, and html5ever reads a
        // fragment's <meta> by the same rule as a document's.
        let doc = Document::from(r#"<body><div id="t"></div></body>"#);
        doc.select("#t").replace_with_html(
            r#"<meta http-equiv="content-type" content="text/html;charset"><p>kept</p>"#,
        );
        assert!(doc.html().contains("<p>kept</p>"), "{}", doc.html());
    }

    /// The shape of a Porsche Design System option, which carries both the standard attribute and
    /// the older one, beside an inert template.
    const TEMPLATES: &str = r#"<body><div id="a">visible<x-opt><template shadowroot="open"
        shadowrootmode="open"><style>a{}</style>SHADOW TEXT<slot></slot></template>light text</x-opt>
        <template><p>INERT TEXT</p></template></div></body>"#;

    #[test]
    fn template_contents_are_invisible_but_serialised() {
        // Why the templates are removed rather than left alone: html5ever keeps their contents
        // out of every query and every text() call, and the serialiser writes them anyway.
        let doc = Document::from(TEMPLATES);
        let a = doc.select("#a").nodes()[0];
        assert!(!a.text().contains("TEXT") && a.text().contains("light text"));
        assert_eq!(doc.select("#a p, #a style, #a slot").length(), 0);
        let html = a.html();
        assert!(html.contains("SHADOW TEXT") && html.contains("INERT TEXT"));
    }

    #[test]
    fn templates_are_removed_with_their_contents() {
        let doc = Document::from(TEMPLATES);
        assert_eq!(remove_templates(&doc), 2);
        let html = doc.html();
        assert!(!html.contains("<template"), "{html}");
        assert!(
            !html.contains("SHADOW TEXT") && !html.contains("INERT TEXT"),
            "{html}"
        );
        // The shadow root's host keeps its light DOM: that is the page's content.
        assert_eq!(doc.select("x-opt").text().to_string(), "light text");
    }

    #[test]
    fn a_nested_template_goes_with_its_parent() {
        let doc = Document::from(
            r#"<body><div id="a"><template><div><template><p>deep</p></template></div></template></div></body>"#,
        );
        assert_eq!(remove_templates(&doc), 1);
        assert!(!doc.html().contains("deep"));
    }

    #[test]
    fn a_document_without_templates_is_untouched() {
        let doc = Document::from(r#"<body><p>plain</p></body>"#);
        let before = doc.html().to_string();
        assert_eq!(remove_templates(&doc), 0);
        assert_eq!(doc.html().to_string(), before);
    }

    #[test]
    fn counts_cjk_characters_individually() {
        assert_eq!(count_words("hello there world"), 3);
        assert_eq!(count_words("日本語"), 3);
        assert_eq!(count_words("hello 日本語"), 4);
        assert_eq!(count_words(""), 0);
        assert_eq!(count_words("   \n\t "), 0);
    }

    #[test]
    fn counts_words_in_html_ignoring_tags_and_entities() {
        assert_eq!(count_html_words("<p>hello there</p>"), 2);
        assert_eq!(count_html_words("<p>a&nbsp;b</p>"), 2);
        assert_eq!(count_html_words("<p>x&mdash;y</p>"), 2);
        // Tag names and attribute values must not be counted as words.
        assert_eq!(
            count_html_words(r#"<div class="one two three"><p>only</p></div>"#),
            1
        );
        assert_eq!(count_html_words(""), 0);
    }

    #[test]
    fn closest_matches_the_node_itself_first() {
        let doc = Document::from(r#"<div class="a"><p class="a" id="inner">x</p></div>"#);
        let inner = doc.select("#inner").nodes()[0];
        assert_eq!(
            closest(&inner, ".a")
                .unwrap()
                .attr("id")
                .map(|s| s.to_string()),
            Some("inner".into())
        );
        assert!(closest(&inner, "div").is_some());
        assert!(closest(&inner, "section").is_none());
    }

    #[test]
    fn responsive_show_classes_are_detected() {
        assert!(has_responsive_show_class("hidden sm:flex"));
        assert!(has_responsive_show_class("lg:block"));
        assert!(!has_responsive_show_class("hidden"));
        assert!(!has_responsive_show_class("sm:hidden"));
    }

    #[test]
    fn unsupported_distinguishes_a_bad_selector_from_one_that_matches_nothing() {
        // The trap this replaced: `try_select` returns None for both cases, so probing against
        // an empty document reported every valid selector as unsupported.
        assert!(unsupported(["p", "article", "#post", "main"]).is_empty());
        assert_eq!(unsupported([":::nonsense:::"]), vec![":::nonsense:::"]);
    }

    #[test]
    fn servo_selectors_support_what_lxml_cannot() {
        // These are the two constructs that rule out a Python/cssselect port: `:has()` and the
        // case-insensitive attribute flag, which appears 39 times in defuddle's tables.
        let doc = Document::from(
            r#"<body><audio></audio><audio><source src="x"></audio><p class="AD-top">x</p></body>"#,
        );
        assert_eq!(
            doc.select("audio:not([src]):not(:has(source))")
                .nodes()
                .len(),
            1
        );
        assert_eq!(doc.select(r#"[class^="ad-" i]"#).nodes().len(), 1);
    }
}

/// What an element must carry for a selector to match it: one simple selector of the selector's
/// rightmost compound -- the element matched -- taken outside any `:not()` or `:has()`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Key {
    /// `#x`: an `id` attribute whose value is exactly `x` (no-quirks matching is case-sensitive).
    Id(String),
    /// `.x`: `x` among the class attribute's ASCII-whitespace-separated tokens, case-sensitive.
    Class(String),
    /// `x`: the tag; lowercased, as the selectors crate matches an HTML element's name.
    Tag(String),
    /// `[x...]`: an attribute named `x`, whatever the value test; names match lowercased.
    Attr(String),
}

/// The key a selector's subject must carry, or `None` when this cannot read one -- a top-level
/// comma, an escape, a universal or `:is()` subject -- and the selector must be tried everywhere.
///
/// Only necessity matters: the key must hold of every element the selector matches. Each simple
/// selector of the rightmost compound outside a pseudo-class's parentheses is such a condition,
/// because a compound is their conjunction. Which one is taken only changes how many selectors
/// an element is tried against; an id is rarer than a class, a class than a tag, a tag than an
/// attribute name.
pub(crate) fn subject_key(selector: &str) -> Option<Key> {
    let compound = rightmost_compound(selector)?;
    let bytes = compound.as_bytes();
    let ident_end = |from: usize| {
        let mut end = from;
        while end < bytes.len()
            && (bytes[end].is_ascii_alphanumeric() || bytes[end] == b'-' || bytes[end] == b'_')
        {
            end += 1;
        }
        end
    };
    let (mut tag, mut ids, mut classes, mut attrs) = (None, Vec::new(), Vec::new(), Vec::new());
    let mut i = ident_end(0);
    if i > 0 {
        tag = Some(compound[..i].to_ascii_lowercase());
    }
    while i < bytes.len() {
        let start = i + 1;
        let end = ident_end(start);
        match bytes[i] {
            b'#' if end > start => ids.push(compound[start..end].to_string()),
            b'.' if end > start => classes.push(compound[start..end].to_string()),
            b'[' if end > start => {
                attrs.push(compound[start..end].to_ascii_lowercase());
                i = closing(bytes, i, b'[', b']')?;
                continue;
            }
            b':' if end > start => {
                if bytes.get(end) == Some(&b'(') {
                    i = closing(bytes, end, b'(', b')')?;
                    continue;
                }
            }
            _ => return None,
        }
        i = end;
    }
    ids.into_iter()
        .next()
        .map(Key::Id)
        .or_else(|| classes.into_iter().next().map(Key::Class))
        .or(tag.map(Key::Tag))
        .or_else(|| attrs.into_iter().next().map(Key::Attr))
}

/// The selector after its last top-level combinator, or `None` for a selector list.
fn rightmost_compound(selector: &str) -> Option<&str> {
    let bytes = selector.trim().as_bytes();
    let selector = selector.trim();
    let (mut depth, mut quote, mut start) = (0usize, None::<u8>, 0usize);
    for (i, &b) in bytes.iter().enumerate() {
        match (quote, b) {
            (Some(q), _) if b == q => quote = None,
            (Some(_), _) => {}
            (None, b'"' | b'\'') => quote = Some(b),
            (None, b'[' | b'(') => depth += 1,
            (None, b']' | b')') => depth = depth.checked_sub(1)?,
            (None, b',') if depth == 0 => return None,
            (None, b' ' | b'>' | b'+' | b'~' | b'\t' | b'\n') if depth == 0 => start = i + 1,
            _ => {}
        }
    }
    let compound = &selector[start..];
    (!compound.is_empty() && quote.is_none() && depth == 0).then_some(compound)
}

/// The index just past the `close` that balances the `open` at `at`, skipping quoted strings.
fn closing(bytes: &[u8], at: usize, open: u8, close: u8) -> Option<usize> {
    let (mut depth, mut quote) = (0usize, None::<u8>);
    for (i, &b) in bytes.iter().enumerate().skip(at) {
        match (quote, b) {
            (Some(q), _) if b == q => quote = None,
            (Some(_), _) => {}
            (None, b'"' | b'\'') => quote = Some(b),
            (None, _) if b == open => depth += 1,
            (None, _) if b == close => {
                depth -= 1;
                if depth == 0 {
                    return Some(i + 1);
                }
            }
            _ => {}
        }
    }
    None
}

/// A table of selectors, indexed by key, so an element is tried only against the selectors
/// whose subject it could be.
#[derive(Default)]
pub(crate) struct KeyIndex {
    ids: StrMap<Vec<usize>>,
    classes: StrMap<Vec<usize>>,
    tags: StrMap<Vec<usize>>,
    attrs: StrMap<Vec<usize>>,
    always: Vec<usize>,
}

impl KeyIndex {
    pub(crate) fn new<'s>(selectors: impl Iterator<Item = &'s str>) -> Self {
        let mut index = Self::default();
        for (i, selector) in selectors.enumerate() {
            let (map, key) = match subject_key(selector) {
                Some(Key::Id(k)) => (&mut index.ids, k),
                Some(Key::Class(k)) => (&mut index.classes, k),
                Some(Key::Tag(k)) => (&mut index.tags, k),
                Some(Key::Attr(k)) => (&mut index.attrs, k),
                None => {
                    index.always.push(i);
                    continue;
                }
            };
            map.entry(key).or_default().push(i);
        }
        index
    }

    /// Into `out`, sorted and without repeats: the selectors `node` could match. Each element
    /// feature is read the way `dom_query` matches it -- the tag and every attribute name
    /// lowercased, every `id`-named attribute's whole value, the first `class` attribute split on
    /// ASCII whitespace -- so no selector that matches is left out.
    pub(crate) fn candidates(&self, node: &NodeRef<'_>, out: &mut Vec<usize>) {
        out.clear();
        out.extend_from_slice(&self.always);
        let Some(element) = node.element_ref() else {
            return;
        };
        // A key is all lower case, so a name with an upper-case letter is looked up lowered.
        let lookup = |map: &StrMap<Vec<usize>>, name: &str, out: &mut Vec<usize>| {
            if map.is_empty() {
                return;
            }
            let hits = if name.bytes().any(|b| b.is_ascii_uppercase()) {
                map.get(name.to_ascii_lowercase().as_str())
            } else {
                map.get(name)
            };
            if let Some(hits) = hits {
                out.extend_from_slice(hits);
            }
        };
        let tag: &str = &element.name.local;
        if !self.tags.is_empty() {
            match self.tags.get(tag) {
                Some(hits) => out.extend_from_slice(hits),
                None => {
                    if tag.bytes().any(|b| b.is_ascii_uppercase()) {
                        lookup(&self.tags, tag, out);
                    }
                }
            }
        }
        let mut class_read = false;
        for attr in &element.attrs {
            let name: &str = &attr.name.local;
            lookup(&self.attrs, name, out);
            if name == "id" && !self.ids.is_empty() {
                if let Some(hits) = self.ids.get(attr.value.as_ref()) {
                    out.extend_from_slice(hits);
                }
            }
            if name == "class" && !class_read {
                class_read = true;
                if !self.classes.is_empty() {
                    for class in attr.value.split_ascii_whitespace() {
                        if let Some(hits) = self.classes.get(class) {
                            out.extend_from_slice(hits);
                        }
                    }
                }
            }
        }
        if out.len() > 1 {
            out.sort_unstable();
            out.dedup();
        }
    }
}

/// The members of a selector list, split at its top-level commas; `None` for an empty member or
/// for brackets, parentheses or quotes left open.
pub(crate) fn split_list(list: &str) -> Option<Vec<&str>> {
    let bytes = list.as_bytes();
    let (mut depth, mut quote, mut start) = (0usize, None::<u8>, 0usize);
    let mut members = Vec::new();
    for (i, &b) in bytes.iter().enumerate() {
        match (quote, b) {
            (Some(q), _) if b == q => quote = None,
            (Some(_), _) => {}
            (None, b'"' | b'\'') => quote = Some(b),
            (None, b'[' | b'(') => depth += 1,
            (None, b']' | b')') => depth = depth.checked_sub(1)?,
            (None, b',') if depth == 0 => {
                members.push(list[start..i].trim());
                start = i + 1;
            }
            _ => {}
        }
    }
    members.push(list[start..].trim());
    (quote.is_none() && depth == 0 && members.iter().all(|m| !m.is_empty())).then_some(members)
}

/// A selector list matched member by member, each element tried only against the members whose
/// subject it could be (`KeyIndex`).
///
/// Built only from a list that compiles whole -- so from members that each compile -- and an
/// element matches a list exactly when it matches one of its members, which is what is tested.
/// A long list matched whole tries every member on every element: `FOOTNOTE_INLINE_REFERENCES`
/// alone has 39.
pub(crate) struct IndexedList {
    members: Vec<Matcher>,
    index: KeyIndex,
}

impl IndexedList {
    /// The list, indexed; `None` where the list does not compile, as `compile` would answer.
    pub(crate) fn new(list: &str) -> Option<Self> {
        compile(list)?;
        let parts = split_list(list)?;
        let members = parts
            .iter()
            .map(|p| compile(p))
            .collect::<Option<Vec<_>>>()?;
        Some(Self {
            members,
            index: KeyIndex::new(parts.into_iter()),
        })
    }

    /// `matches` for a caller that walks the tree itself: each member keeps its own selector cache
    /// from one call to the next, as it does over a `select_matcher` walk.
    pub(crate) fn tester(&self) -> impl FnMut(&NodeRef<'_>) -> bool + '_ {
        let mut caches: Vec<_> = self.members.iter().map(|_| Default::default()).collect();
        let mut candidates = Vec::new();
        move |node: &NodeRef<'_>| {
            if !node.is_element() {
                return false;
            }
            self.index.candidates(node, &mut candidates);
            candidates
                .iter()
                .any(|&i| self.members[i].match_element_with_caches(node, &mut caches[i]))
        }
    }

    /// Visit the descendants of `root` the list matches, in document order, while `visit` returns
    /// true.
    fn scan<'a>(&self, root: &NodeRef<'a>, mut visit: impl FnMut(NodeRef<'a>) -> bool) {
        let mut test = self.tester();
        for node in root.descendants_it() {
            if test(&node) && !visit(node) {
                return;
            }
        }
    }

    /// `Selection::from(*root).select_matcher(list).nodes()`, as a vector.
    pub(crate) fn select<'a>(&self, root: &NodeRef<'a>) -> Vec<NodeRef<'a>> {
        let mut out = Vec::new();
        self.scan(root, |node| {
            out.push(node);
            true
        });
        out
    }

    /// The first descendant the list matches, in document order.
    pub(crate) fn first<'a>(&self, root: &NodeRef<'a>) -> Option<NodeRef<'a>> {
        let mut found = None;
        self.scan(root, |node| {
            found = Some(node);
            false
        });
        found
    }

    /// Whether any descendant of `root` matches the list.
    pub(crate) fn exists_below(&self, root: &NodeRef<'_>) -> bool {
        self.first(root).is_some()
    }

    /// Whether `node` matches the list: `node.is_match(list)`.
    pub(crate) fn matches(&self, node: &NodeRef<'_>) -> bool {
        if !node.is_element() {
            return false;
        }
        let mut candidates = Vec::new();
        self.index.candidates(node, &mut candidates);
        candidates.iter().any(|&i| node.is_match(&self.members[i]))
    }

    /// Whether `node` or one of its ancestors matches the list: `closest_match(node, list).is_some()`.
    pub(crate) fn matches_here_or_above(&self, node: &NodeRef<'_>) -> bool {
        self.matches(node) || node.ancestors_it(None).any(|a| self.matches(&a))
    }
}

/// A table of selectors matched in one walk, each element tried only against the selectors whose
/// subject it could be (`KeyIndex`): [`select_each`] over a table indexed once.
pub(crate) struct IndexedTable {
    members: Vec<Matcher>,
    index: KeyIndex,
}

impl IndexedTable {
    /// The table, indexed; `None` when one of its selectors does not compile.
    pub(crate) fn new(selectors: &[&str]) -> Option<Self> {
        let members = selectors
            .iter()
            .map(|s| compile(s))
            .collect::<Option<Vec<_>>>()?;
        Some(Self {
            members,
            index: KeyIndex::new(selectors.iter().copied()),
        })
    }

    /// For a caller walking the tree itself: into `hits`, in table order, the members `node`
    /// matches. Each member keeps its own selector cache from one call to the next, as it does
    /// over a `select_matcher` walk.
    pub(crate) fn tester(&self) -> impl FnMut(&NodeRef<'_>, &mut Vec<usize>) + '_ {
        let mut caches: Vec<_> = self.members.iter().map(|_| Default::default()).collect();
        let mut candidates = Vec::new();
        move |node: &NodeRef<'_>, hits: &mut Vec<usize>| {
            hits.clear();
            if !node.is_element() {
                return;
            }
            self.index.candidates(node, &mut candidates);
            for &i in &candidates {
                if self.members[i].match_element_with_caches(node, &mut caches[i]) {
                    hits.push(i);
                }
            }
        }
    }
}

#[cfg(test)]
mod indexed_list_tests {
    use super::*;
    use crate::constants::{EXACT_SELECTORS, FOOTNOTE_INLINE_REFERENCES, FOOTNOTE_LIST_SELECTORS};
    use dom_query::Selection;

    /// The two shapes `join_selectors` tells apart, and the one it cannot.
    #[test]
    fn join_selectors_reads_the_split_shape_and_a_real_list() {
        assert!(join_selectors(FOOTNOTE_LIST_SELECTORS).starts_with("div.footnote ol,"));
        assert_eq!(join_selectors(&["a.x", "b.y"]), "a.x,b.y");
        assert_eq!(join_selectors(&["b", "i"]), "bi");
    }

    #[test]
    fn the_footnote_tables_compile() {
        assert!(
            FOOTNOTE_LISTS.is_some() && FOOTNOTE_INLINE_REFS.is_some(),
            "a footnote table does not compile, and every footnote check is off: {:.60} / {:.60}",
            join_selectors(FOOTNOTE_LIST_SELECTORS),
            join_selectors(FOOTNOTE_INLINE_REFERENCES)
        );
    }

    /// The selector pass asks once per page whether any element matches the footnote list. That
    /// equals asking each element only if removing or unwrapping cannot create a match, so no member
    /// may use a child or sibling combinator or a pseudo-class. Text inside `[...]` is skipped, so a
    /// `:` or `+` in an attribute value does not count.
    #[test]
    fn the_footnote_list_has_no_combinator_the_selector_pass_could_change() {
        let list = join_selectors(FOOTNOTE_LIST_SELECTORS);
        let outside_brackets = |member: &str| {
            let mut depth = 0i32;
            member
                .chars()
                .filter(|&c| {
                    depth += i32::from(c == '[') - i32::from(c == ']');
                    depth == 0 && c != ']'
                })
                .collect::<String>()
        };
        let changing: Vec<&str> = split_list(&list)
            .expect("a selector list")
            .into_iter()
            .filter(|m| outside_brackets(m).contains(['>', '+', '~', ':']))
            .collect();
        assert!(
            changing.is_empty(),
            "the selector pass's once-per-page footnote check assumes no member can start to match \
             during the pass: {changing:?}"
        );
    }

    fn lists() -> Vec<String> {
        vec![
            join_selectors(FOOTNOTE_INLINE_REFERENCES),
            join_selectors(FOOTNOTE_LIST_SELECTORS),
            EXACT_SELECTORS.join(", "),
        ]
    }

    #[test]
    fn an_indexed_table_selects_as_a_walk_per_selector() {
        use crate::constants::ENTRY_POINT_ELEMENTS;
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/testdata");
        let mut pages: Vec<_> = std::fs::read_dir(dir)
            .expect("the upstream fixtures")
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "html"))
            .collect();
        pages.sort();
        for table in [ENTRY_POINT_ELEMENTS, EXACT_SELECTORS] {
            let indexed = IndexedTable::new(table).expect("every selector compiles");
            // What each member selects below `root`, from the tester over one walk.
            let select_each_indexed = |root: &NodeRef<'_>| -> Vec<Vec<NodeId>> {
                let mut test = indexed.tester();
                let mut found = vec![Vec::new(); table.len()];
                let mut hits = Vec::new();
                for node in root.descendants_it() {
                    test(&node, &mut hits);
                    for &i in &hits {
                        found[i].push(node.id);
                    }
                }
                found
            };
            let matchers = compile_all(table);
            let refs: Vec<&Matcher> = matchers.iter().collect();
            let mut hits = 0usize;
            for path in &pages {
                let html = std::fs::read_to_string(path).unwrap_or_default();
                let doc = Document::from(html.as_str());
                for root in [doc.root()]
                    .into_iter()
                    .chain(doc.select("body, main, article").nodes().iter().copied())
                {
                    let ids = |found: Vec<Vec<NodeRef<'_>>>| -> Vec<Vec<_>> {
                        found
                            .iter()
                            .map(|v| v.iter().map(|n| n.id).collect())
                            .collect()
                    };
                    let got = select_each_indexed(&root);
                    assert_eq!(got, ids(select_each(&root, &refs)), "{}", path.display());
                    hits += got.iter().map(Vec::len).sum::<usize>();
                }
            }
            assert!(hits > 0);
        }
    }

    /// `KeyIndex::candidates` as first written, before its lookups were made cheaper.
    fn candidates_reference(index: &KeyIndex, node: &NodeRef<'_>) -> Vec<usize> {
        let mut out = index.always.clone();
        let Some(element) = node.element_ref() else {
            return out;
        };
        let lower = |s: &str| -> String { s.to_ascii_lowercase() };
        let tag: &str = &element.name.local;
        if let Some(hits) = index
            .tags
            .get(tag)
            .or_else(|| index.tags.get(lower(tag).as_str()))
        {
            out.extend_from_slice(hits);
        }
        let mut class_read = false;
        for attr in &element.attrs {
            let name: &str = &attr.name.local;
            let name = if name.bytes().any(|b| b.is_ascii_uppercase()) {
                lower(name)
            } else {
                name.to_string()
            };
            if let Some(hits) = index.attrs.get(name.as_str()) {
                out.extend_from_slice(hits);
            }
            if attr.name.local.as_str() == "id" {
                if let Some(hits) = index.ids.get(attr.value.as_ref()) {
                    out.extend_from_slice(hits);
                }
            }
            if attr.name.local.as_str() == "class" && !class_read {
                class_read = true;
                for class in attr.value.split_ascii_whitespace() {
                    if let Some(hits) = index.classes.get(class) {
                        out.extend_from_slice(hits);
                    }
                }
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    #[test]
    fn candidates_are_the_lookups_first_written() {
        use crate::constants::ENTRY_POINT_ELEMENTS;
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/testdata");
        let mut paths: Vec<_> = std::fs::read_dir(dir)
            .expect("the upstream fixtures")
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "html"))
            .collect();
        paths.sort();
        let footnote_lists = lists();
        let mut tables: Vec<Vec<&str>> =
            vec![EXACT_SELECTORS.to_vec(), ENTRY_POINT_ELEMENTS.to_vec()];
        for list in &footnote_lists[..2] {
            tables.push(split_list(list).expect("splits"));
        }
        let indexes: Vec<KeyIndex> = tables
            .iter()
            .map(|t| KeyIndex::new(t.iter().copied()))
            .collect();
        let mut pages: Vec<String> = paths
            .iter()
            .map(|p| std::fs::read_to_string(p).unwrap_or_default())
            .collect();
        pages.push(String::from(r#"<body><div id="api"></div></body>"#));
        let mut out = Vec::new();
        let mut nonempty = 0usize;
        for (n, html) in pages.iter().enumerate() {
            let doc = Document::from(html.as_str());
            if n + 1 == pages.len() {
                // Names only an edit makes: upper-case tags and attribute names.
                let host = doc.select("#api").nodes()[0];
                for (tag, attrs) in [
                    (
                        "DIV",
                        vec![("ID", "footnotes"), ("Class", "post-content footnotes")],
                    ),
                    ("Sup", vec![("id", "fnref:1"), ("CLASS", "reference")]),
                    ("ARTICLE", vec![("ROLE", "main"), ("Data-Defuddle", "x")]),
                    ("a", vec![("HREF", "#fn1"), ("Role", "doc-biblioref")]),
                ] {
                    let el = doc.tree.new_element(tag);
                    for (name, value) in attrs {
                        el.set_attr(name, value);
                    }
                    host.append_child(&el.id);
                }
            }
            for node in doc.root().descendants_it().filter(|e| e.is_element()) {
                for index in &indexes {
                    index.candidates(&node, &mut out);
                    assert_eq!(out, candidates_reference(index, &node));
                    nonempty += usize::from(!out.is_empty());
                }
            }
        }
        assert!(nonempty > 1000, "{nonempty}");
    }

    #[test]
    fn a_list_splits_at_its_top_level_commas() {
        assert_eq!(
            split_list("a, b.c ,[x=\"1,2\"], :not(p, q)"),
            Some(vec!["a", "b.c", "[x=\"1,2\"]", ":not(p, q)"])
        );
        assert_eq!(split_list("a,,b"), None);
        assert_eq!(split_list("a[b"), None);
        assert_eq!(split_list("a\"b"), None);
    }

    #[test]
    fn an_indexed_list_answers_as_the_list_compiled_whole() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/testdata");
        let mut pages: Vec<_> = std::fs::read_dir(dir)
            .expect("the upstream fixtures")
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "html"))
            .collect();
        pages.sort();
        assert!(pages.len() > 100);
        for list in lists() {
            let whole = compile(&list).expect("each list compiles whole");
            let indexed = IndexedList::new(&list).expect("and indexes");
            let mut hits = 0usize;
            for path in &pages {
                let html = std::fs::read_to_string(path).unwrap_or_default();
                let doc = Document::from(html.as_str());
                let root = doc.root();
                let expected: Vec<_> = Selection::from(root)
                    .select_matcher(&whole)
                    .nodes()
                    .iter()
                    .map(|n| n.id)
                    .collect();
                let got: Vec<_> = indexed.select(&root).iter().map(|n| n.id).collect();
                assert_eq!(got, expected, "{}", path.display());
                hits += got.len();
                for node in root.descendants_it().filter(|n| n.is_element()) {
                    assert_eq!(indexed.matches(&node), node.is_match(&whole));
                    assert_eq!(
                        indexed.matches_here_or_above(&node),
                        closest_match(&node, &whole).is_some()
                    );
                    let below = !Selection::from(node).select_matcher(&whole).is_empty();
                    assert_eq!(indexed.exists_below(&node), below);
                }
            }
            assert!(hits > 0, "the fixtures exercise {}", &list[..30]);
        }
    }
}
