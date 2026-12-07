//! Port of `src/elements/footnotes.ts` -- `FOOTNOTE_SECTION_RE`, `getHrefFragment`,
//! `INLINE_REF_EXTRACTORS`, the `FootnoteHandler` class and `standardizeFootnotes`
//! (lines 1-1394).
//!
//! One pass that rewrites every footnote dialect defuddle knows about into a single shape:
//! inline markers become `<sup id="fnref:N"><a href="#fn:N">N</a></sup>`, and the definitions
//! are re-emitted as `<div id="footnotes"><ol><li class="footnote" id="fn:N">`. The bulk of the
//! module is the dialect zoo -- MediaWiki, Substack, Word and Google Docs exports, Hugo,
//! mdBook, Texinfo, O'Reilly, two WordPress plugins -- plus a ladder of heuristic fallbacks for
//! pages with no machine-readable footnote markup at all.
//!
//! Three structural differences from the TypeScript, all forced by `dom_query` and all
//! behaviour-preserving:
//!
//! * **There is no `document.createElement`.** Every "detached" element upstream builds is made
//!   here by parsing a fragment into a scratch host and detaching it -- see
//!   [`FootnoteHandler::create_html`].
//!   The same trick stands in for `cloneNode(true)`, via an outer-HTML round trip.
//! * **There is no `DocumentFragment`.** The three places upstream builds one and calls
//!   `replaceWith(fragment)` insert the nodes before the target and then drop the target, which
//!   is what `replaceWith` does anyway.
//! * **JavaScript's whitespace is not Rust's.** `String.prototype.trim` and the regex `\s` cover
//!   U+FEFF but *not* U+0085 (NEL); Rust's `str::trim` and `\s` are the other way round. Every
//!   trim and every `\s` in a ported regex therefore goes through [`js_trim`] / [`JS_WS`], because
//!   several of the detectors turn on whether a trimmed marker is *exactly* a number. Likewise
//!   JavaScript's `\d` is ASCII-only while Rust's is every Unicode decimal digit, so all the
//!   ported patterns spell it `[0-9]`.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::LazyLock;

use dom_query::{Matcher, NodeRef, Selection};
use regex::Regex;

use crate::constants::BLOCK_LEVEL_ELEMENTS;
use crate::dom::{
    class_name, compile, contains, tag_name, IndexedList, FOOTNOTE_INLINE_REFS, FOOTNOTE_LISTS,
};
use crate::standardize::dividers::remove_orphaned_dividers;

// ---------------------------------------------------------------------------------------------
// JavaScript compatibility shims
// ---------------------------------------------------------------------------------------------

/// The characters ECMAScript's `WhiteSpace` and `LineTerminator` productions cover, as a regex
/// character-class body.
///
/// Not the same set as Rust's `\s`: U+FEFF is here and U+0085 is not. Both differences are
/// reachable from crawl data -- a BOM glued to a marker, a NEL from a Windows-1252 mis-decode.
const JS_WS_INNER: &str = concat!(
    r"\t\n\x{b}\x{c}\r \x{a0}\x{feff}\x{1680}",
    r"\x{2000}-\x{200a}\x{2028}\x{2029}\x{202f}\x{205f}\x{3000}"
);

/// [`JS_WS_INNER`] as a complete character class, for interpolation into ported patterns.
static JS_WS: LazyLock<String> = LazyLock::new(|| format!("[{}]", JS_WS_INNER));

/// True for a character `String.prototype.trim` would strip.
fn is_js_space(c: char) -> bool {
    matches!(
        c,
        '\u{9}'
            | '\u{a}'
            | '\u{b}'
            | '\u{c}'
            | '\u{d}'
            | '\u{20}'
            | '\u{a0}'
            | '\u{feff}'
            | '\u{1680}'
            | '\u{2000}'
            ..='\u{200a}' | '\u{2028}' | '\u{2029}' | '\u{202f}' | '\u{205f}' | '\u{3000}'
    )
}

/// `String.prototype.trim`, which is not `str::trim`.
///
/// Rust trims U+0085 (NEL) and leaves U+FEFF; JavaScript does the opposite. The detectors here
/// compare a trimmed marker against `String(n)` for exact equality, so the difference decides
/// whether a paragraph is recognised as a footnote at all.
fn js_trim(s: &str) -> &str {
    s.trim_matches(is_js_space)
}

/// `parseInt(s, 10)`, returning `None` for JavaScript's `NaN`.
///
/// Leading whitespace and an optional sign are skipped, digits are consumed greedily, and
/// trailing junk is ignored -- `parseInt("3 items")` is 3. Callers that need exactness re-check
/// with `String(n) === s`, exactly as upstream does.
fn js_parse_int(s: &str) -> Option<i64> {
    let s = s.trim_start_matches(is_js_space);
    let (negative, rest) = match s.strip_prefix('-') {
        Some(r) => (true, r),
        None => (false, s.strip_prefix('+').unwrap_or(s)),
    };
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    if digits.is_empty() {
        return None;
    }
    let value: i64 = digits.parse().ok()?;
    Some(if negative { -value } else { value })
}

/// Escape text for re-insertion as parsed markup.
fn escape_text(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

/// Escape a value for use inside a double-quoted attribute in a parsed fragment.
fn escape_attr(value: &str) -> String {
    escape_text(value).replace('"', "&quot;")
}

/// Escape a value for use inside a double-quoted CSS attribute selector.
///
/// Upstream interpolates the id straight into `a[id="${id}"]`, which throws a `SyntaxError` for
/// an id containing a quote. Escaping instead of throwing is the one place this port is
/// deliberately kinder than the original: the selector then matches exactly the element upstream
/// meant it to, and for the ids that actually occur the two are character-identical.
fn escape_css_string(value: &str) -> String {
    value.replace('\\', "\\\\").replace('"', "\\\"")
}

/// An element's `id`, or `""` -- mirroring the DOM's `Element.id`, which is never null.
fn dom_id(node: &NodeRef<'_>) -> String {
    node.attr("id").map(|v| v.to_string()).unwrap_or_default()
}

/// True for `h1`..`h6`, standing in for upstream's `/^h[1-6]$/` on a lowercased tag name.
fn is_heading_tag(tag: &str) -> bool {
    matches!(tag, "h1" | "h2" | "h3" | "h4" | "h5" | "h6")
}

// ---------------------------------------------------------------------------------------------
// Selector and pattern tables
// ---------------------------------------------------------------------------------------------

/// Matches heading text for loose footnote section delimiters.
///
/// Upstream's `/^(foot\s*notes?|end\s*notes?|notes?|references?)$/i`, with `\s` respelled as
/// JavaScript's whitespace set.
pub static FOOTNOTE_SECTION_RE: LazyLock<Regex> = LazyLock::new(|| {
    let ws = &*JS_WS;
    Regex::new(&format!(
        r"(?i)^(foot{ws}*notes?|end{ws}*notes?|notes?|references?)$"
    ))
    .unwrap()
});

/// Return/backref symbols used as backlink text (Unicode arrows + ASCII caret).
static BACKREF_SYMBOLS_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^[\^\x{21A9}\x{21A5}\x{2191}\x{21B5}\x{2934}\x{2935}\x{23CE}]+$").unwrap()
});

/// Numeric footnote marker with optional wrapping brackets/parens (e.g. "1", "[1]", "(23)").
///
/// Capture group 1 is the digits. `[0-9]` rather than `\d`: Rust's `\d` is every Unicode decimal
/// digit, so `\d` here would accept Arabic-Indic and Devanagari numerals that upstream rejects.
static FOOTNOTE_MARKER_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\[?\(?([0-9]{1,4})\)?\]?$").unwrap());

static LEADING_DOT_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(&format!(r"^{ws}*\.{ws}*", ws = *JS_WS)).unwrap());
static NUMERIC_ANCHOR_TEXT_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(&format!(r"^[0-9]+[.)]*{ws}*$", ws = *JS_WS)).unwrap());
static LEADING_NUM_DOT_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(&format!(r"^[0-9]+\.{ws}*", ws = *JS_WS)).unwrap());
static LEADING_WS_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(&format!(r"^{ws}+", ws = *JS_WS)).unwrap());
static BACKREF_RESIDUE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(&format!(r"^[{inner}\^,.;]*$", inner = JS_WS_INNER)).unwrap());
static BLANK_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(&format!(r"^{ws}*$", ws = *JS_WS)).unwrap());

static FOOTNOTEREF_ID_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^footnoteref-([0-9]+)$").unwrap());
static CITE_NOTE_OR_REF_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?:cite_note|cite_ref)-(.+)").unwrap());
static CITE_NOTE_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"cite_note-(.+)").unwrap());
static BIB_BIB_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"bib\.bib([0-9]+)").unwrap());
static FTNREF_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^_ftnref([0-9]+)$").unwrap());
static FTNT_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^ftnt([0-9]+)$").unwrap());
static FOOTNOTE_NUM_ID_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^footnote-([0-9]+)$").unwrap());
static NON_DIGIT_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[^0-9]").unwrap());

macro_rules! sel {
    ($name:ident, $selector:expr) => {
        static $name: LazyLock<Option<Matcher>> = LazyLock::new(|| compile($selector));
    };
}

sel!(DIV_FOOTNOTES_FOOTER, "div.footnotes-footer");
sel!(DIV_FOOTNOTE_FOOTER, "div.footnote-footer");
sel!(DIV_FOOTNOTE_DEFINITION, "div.footnote-definition");
sel!(DIV_FOOTNOTE_DEFINITIONS, "div.footnote-definitions");
sel!(SUP_DEFINITION_LABEL, "sup.footnote-definition-label");
sel!(SUP_WITH_ID, "sup[id]");
sel!(FOOTNOTE_BODY, ".footnote-body");
sel!(OL_EASY_WRAPPER, "ol.easy-footnotes-wrapper");
sel!(LI_EASY_SINGLE, "li.easy-footnote-single");
sel!(SPAN_EASY_BOTTOM, r#"span[id^="easy-footnote-bottom-"]"#);
sel!(A_EASY_TO_TOP, "a.easy-footnote-to-top");
sel!(SPAN_EASY_MARGIN, "span.easy-footnote-margin-adjust");
sel!(DIV_FOOTNOTES_SEGMENT, "div.footnotes-segment");
sel!(H5_BODY_HEADING, "h5.footnote-body-heading");
sel!(A_WITH_ID, "a[id]");
sel!(
    DIV_SUBSTACK_FOOTNOTE,
    r#"div.footnote[data-component-name="FootnoteToDOM"]"#
);
sel!(A_FOOTNOTE_NUMBER, "a.footnote-number");
sel!(FOOTNOTE_CONTENT, ".footnote-content");
sel!(LIST_ITEMS, r#"li, div[role="listitem"]"#);
sel!(P_DATA_TYPE_FOOTNOTE, r#"p[data-type="footnote"][id]"#);
sel!(A_HREF_HASH, r##"a[href*="#"]"##);
sel!(A_HREF_STARTS_HASH, r##"a[href^="#"]"##);
sel!(GENERIC_CONTAINERS, "div, section, aside, footer, ol, ul");
sel!(LI_P_DIV, "li, p, div");
sel!(A_ID_OR_NAME, "a[id], a[name]");
sel!(A_NAME, "a[name]");
sel!(LI, "li");
sel!(A_HREF_FTNREF_HASH, r##"a[href*="#_ftnref"]"##);
sel!(A_HREF_FTNREF, r#"a[href*="_ftnref"]"#);
sel!(SUP, "sup");
sel!(P_ID_FTNT, r#"p[id^="ftnt"]"#);
sel!(A_HREF_FTNT_REF, r##"a[href*="#ftnt_ref"]"##);
sel!(P_FOOTNOTE, "p.footnote");
sel!(DIV_SECTION_ASIDE, "div, section, aside");
sel!(HEADINGS, "h1, h2, h3, h4, h5, h6");
sel!(P, "p");
sel!(OL, "ol");
sel!(P_OR_DIV, "p, div");
sel!(ANY_A, "a");
sel!(BR, "br");
sel!(IMG_OR_BR, "img, br");
sel!(CITATIONS, ".citations");
sel!(CITATION_CONTENT, ".citation-content");
sel!(P_LAST_OF_TYPE, "p:last-of-type");
sel!(CITE_LTX_CITE, "cite.ltx_cite");
sel!(
    SIDENOTE_CONTAINERS,
    "span.footnote-container, span.sidenote-container, span.inline-footnote"
);
sel!(LABEL_FOOTREF, "label.footref");
sel!(
    SIDENOTE_CONTENT,
    "span.footnote, span.sidenote, span.footnoteContent"
);
sel!(FOOTER, "footer");
sel!(FOOTDEF, ".footdef");
sel!(SPAN_SIDENOTE, "span.sidenote");
sel!(SIDENOTES_COLUMN, ".sidenotes-column");
sel!(SIDENOTE_WITH_ID, ".sidenote[id]");
sel!(SIDENOTE_ID_SPAN, ".sidenote__id");
sel!(ASIDE_OL_START, "aside > ol[start]");
sel!(SPAN_DATA_DEFINITION, "span[data-definition]");
sel!(ASIDE_WITH_ID, "aside[id]");
sel!(SUP_OR_SPAN_FOOTNOTE_REF, "sup, span.footnote-ref");
sel!(ID_STARTS_FNREF_COLON, r#"[id^="fnref:"]"#);
sel!(FOOTNOTES_CONTAINER, "#footnotes");
sel!(A_ID_FOOTNOTEREF, r#"a[id^="footnoteref-"]"#);

/// Every descendant of `root` matching `matcher`, in document order -- `querySelectorAll`.
///
/// Eagerly collected, which is what upstream relies on: `querySelectorAll` returns a static
/// NodeList and several of these loops remove nodes as they go.
fn qsa<'a>(root: &NodeRef<'a>, matcher: &Option<Matcher>) -> Vec<NodeRef<'a>> {
    match matcher.as_ref() {
        Some(m) => Selection::from(*root).select_matcher(m).nodes().to_vec(),
        None => Vec::new(),
    }
}

/// [`qsa`] for an [`IndexedList`].
fn qsa_list<'a>(root: &NodeRef<'a>, list: &Option<IndexedList>) -> Vec<NodeRef<'a>> {
    list.as_ref().map_or_else(Vec::new, |l| l.select(root))
}

/// The first descendant of `root` matching `matcher` -- `querySelector`.
fn qs<'a>(root: &NodeRef<'a>, matcher: &Option<Matcher>) -> Option<NodeRef<'a>> {
    matcher.as_ref().and_then(|m| {
        Selection::from(*root)
            .select_single_matcher(m)
            .nodes()
            .first()
            .copied()
    })
}

/// `Element.matches`, false when the selector did not compile or the node is not an element.
fn matches(node: &NodeRef<'_>, matcher: &Option<Matcher>) -> bool {
    matcher.as_ref().is_some_and(|m| node.is_match(m))
}

/// `Element.closest(selector)` against a pre-compiled matcher, false when it did not compile.
///
/// `crate::dom::closest` takes a string and re-parses it on every call; these call sites run
/// once per candidate element, so the matcher is cached instead.
fn closest_m<'a>(node: &NodeRef<'a>, matcher: &Option<Matcher>) -> Option<NodeRef<'a>> {
    matcher
        .as_ref()
        .and_then(|m| crate::dom::closest_match(node, m))
}

/// `Node.replaceWith(node)`, for a replacement that is currently detached.
///
/// `insert_before` reparents, so the pair is one move plus one removal. A parentless target
/// makes both calls no-ops, matching `replaceWith`'s behaviour on a detached node.
fn replace_with_node(target: &NodeRef<'_>, replacement: &NodeRef<'_>) {
    target.insert_before(&replacement.id);
    target.remove_from_parent();
}

/// `Node.replaceWith(fragment)` -- there is no `DocumentFragment` here, so the nodes go in
/// one at a time immediately before the target, which yields the same sibling order.
fn replace_with_nodes(target: &NodeRef<'_>, nodes: &[NodeRef<'_>]) {
    for node in nodes {
        target.insert_before(&node.id);
    }
    target.remove_from_parent();
}

/// `transferContent` from `utils/dom.ts`: empty `target`, then move every child of `source` into
/// it.
///
/// `children()` hands back a snapshot, so removing and re-parenting while walking it is safe --
/// upstream's `while (source.firstChild)` loop is the same thing one node at a time.
fn transfer_content(source: &NodeRef<'_>, target: &NodeRef<'_>) {
    for child in target.children() {
        child.remove_from_parent();
    }
    for child in source.children() {
        target.append_child(&child.id);
    }
}

// ---------------------------------------------------------------------------------------------
// getHrefFragment and the inline-reference extractor table
// ---------------------------------------------------------------------------------------------

/// Lowercase fragment id from an anchor's href (the part after the last `#`).
///
/// Surprising and deliberate: `href.split('#').pop()` returns the *whole* href when there is no
/// `#` at all, so `href="ch02.html"` yields `"ch02.html"`. The O'Reilly extractor depends on
/// that -- its ids carry a same-document filename prefix.
fn get_href_fragment(anchor: Option<&NodeRef<'_>>) -> String {
    let href = anchor
        .and_then(|a| a.attr("href"))
        .map(|h| h.to_string())
        .unwrap_or_default();
    href.rsplit('#').next().unwrap_or("").to_lowercase()
}

/// How one inline-reference dialect names the footnote it points at.
type ExtractFn = for<'n, 't> fn(&'n NodeRef<'t>) -> String;

/// Per-selector rules for extracting the footnote id from an inline reference element.
///
/// First matching selector wins, so the order is load-bearing. Arxiv's multi-citation
/// `cite.ltx_cite` is handled as a special case in [`FootnoteHandler::run`], not through this
/// table. Selectors that fail to compile are dropped, which is indistinguishable from a
/// selector that never matches; a test asserts none of them do.
static INLINE_REF_EXTRACTORS: LazyLock<Vec<(Matcher, ExtractFn)>> = LazyLock::new(|| {
    let table: Vec<(&str, ExtractFn)> = vec![
        ("sup.footnoteref", |el| {
            let link = qs(el, &A_ID_FOOTNOTEREF);
            link.and_then(|l| {
                FOOTNOTEREF_ID_RE
                    .captures(&dom_id(&l))
                    .map(|c| c[1].to_string())
            })
            .unwrap_or_default()
        }),
        // Nature.com
        (r#"a[id^="ref-link"]"#, |el| js_trim(&el.text()).to_string()),
        // Science.org
        (r#"a[role="doc-biblioref"]"#, |el| {
            if let Some(xml_rid) = el.attr("data-xml-rid") {
                // `if (xmlRid) return xmlRid` -- an empty attribute is falsy and falls through.
                if !xml_rid.is_empty() {
                    return xml_rid.to_string();
                }
            }
            let href = el.attr("href").map(|h| h.to_string()).unwrap_or_default();
            if href.starts_with("#core-R") {
                href["#core-".len()..].to_string()
            } else {
                String::new()
            }
        }),
        // Substack
        (
            "a.footnote-anchor, span.footnote-hovercard-target a",
            |el| {
                // `String.prototype.replace` with a string pattern replaces the FIRST match only.
                dom_id(el)
                    .replacen("footnote-anchor-", "", 1)
                    .to_lowercase()
            },
        ),
        // MediaWiki / Wikipedia: take the id from the last matching child anchor.
        ("sup.reference", |el| {
            let mut id = String::new();
            for link in qsa(el, &ANY_A) {
                let href = link.attr("href").map(|h| h.to_string()).unwrap_or_default();
                let last = href.rsplit('/').next().unwrap_or("");
                if let Some(caps) = CITE_NOTE_OR_REF_RE.captures(last) {
                    id = caps[1].to_lowercase();
                }
            }
            id
        }),
        (r#"sup[id^="fnref:"], span[id^="fnref:"]"#, |el| {
            dom_id(el).replacen("fnref:", "", 1).to_lowercase()
        }),
        (r#"sup[id^="fnr"]"#, |el| {
            dom_id(el).replacen("fnr", "", 1).to_lowercase()
        }),
        ("sup.footnote-reference", |el| {
            get_href_fragment(qs(el, &A_HREF_STARTS_HASH).as_ref())
        }),
        // LessWrong uses id="fnrefXXX" on the span when data-footnote-id is missing.
        ("span.footnote-reference", |el| {
            let attr_id = el
                .attr("data-footnote-id")
                .map(|v| v.to_string())
                .unwrap_or_default();
            if !attr_id.is_empty() {
                return attr_id;
            }
            let id = dom_id(el);
            if id.starts_with("fnref") {
                id.replacen("fnref", "", 1).to_lowercase()
            } else {
                String::new()
            }
        }),
        ("span.footnote-link", |el| {
            el.attr("data-footnote-id")
                .map(|v| v.to_string())
                .unwrap_or_default()
        }),
        ("a.citation", |el| js_trim(&el.text()).to_string()),
        (r#"a[id^="fnref"]"#, |el| {
            dom_id(el).replacen("fnref", "", 1).to_lowercase()
        }),
        // O'Reilly/HTMLBook: <a data-type="noteref" href="chNN.html#chMMfnK"> -- the id is the
        // href fragment, which may include a same-document filename prefix.
        (r#"a[data-type="noteref"]"#, |el| {
            get_href_fragment(Some(el))
        }),
    ];
    table
        .into_iter()
        .filter_map(|(sel, f)| compile(sel).map(|m| (m, f)))
        .collect()
});

/// The selector strings behind [`INLINE_REF_EXTRACTORS`], for the compile test.
#[cfg(test)]
const INLINE_REF_SELECTORS: &[&str] = &[
    "sup.footnoteref",
    r#"a[id^="ref-link"]"#,
    r#"a[role="doc-biblioref"]"#,
    "a.footnote-anchor, span.footnote-hovercard-target a",
    "sup.reference",
    r#"sup[id^="fnref:"], span[id^="fnref:"]"#,
    r#"sup[id^="fnr"]"#,
    "sup.footnote-reference",
    "span.footnote-reference",
    "span.footnote-link",
    "a.citation",
    r#"a[id^="fnref"]"#,
    r#"a[data-type="noteref"]"#,
];

// ---------------------------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------------------------

/// One collected footnote: its content subtree, the id it was found under, and the ref ids of
/// every inline marker pointing at it.
struct FootnoteData<'a> {
    content: NodeRef<'a>,
    original_id: String,
    refs: Vec<String>,
}

/// Upstream's `Record<number, FootnoteData>`.
///
/// A JavaScript object with array-index keys iterates in ascending numeric order regardless of
/// insertion order, and the final `<ol>` is built by walking it -- so a `BTreeMap` is the
/// faithful container, not an insertion-ordered one.
type Footnotes<'a> = BTreeMap<u64, FootnoteData<'a>>;

struct CollectState<'a> {
    footnotes: Footnotes<'a>,
    processed_ids: HashSet<String>,
    count: u64,
}

/// A numbered definition paragraph found by one of the loose-footnote heuristics.
struct NumberedParagraph<'a> {
    num: i64,
    el: NodeRef<'a>,
}

/// `fnref:N` for the first reference to a footnote, `fnref:N-K` for the Kth after that.
fn make_ref_id(footnote_number: &str, refs_length: usize) -> String {
    if refs_length > 0 {
        format!("fnref:{}-{}", footnote_number, refs_length + 1)
    } else {
        format!("fnref:{footnote_number}")
    }
}

/// Copy every entry of `source` whose key `target` does not already hold.
fn merge_footnotes<'a>(target: &mut Footnotes<'a>, source: Footnotes<'a>) {
    for (num, data) in source {
        target.entry(num).or_insert(data);
    }
}

// ---------------------------------------------------------------------------------------------
// FootnoteHandler
// ---------------------------------------------------------------------------------------------

/// Port of the internal `FootnoteHandler` class (lines 100-1383).
struct FootnoteHandler<'a> {
    /// Detached host that stands in for `doc.createElement` -- fragments are parsed as its
    /// children and immediately detached, which is as close to a DOM constructor as `dom_query`
    /// gets. It is never attached to the document, so nothing here is ever selectable.
    scratch: NodeRef<'a>,
    pending_removals: Vec<NodeRef<'a>>,
}

impl<'a> FootnoteHandler<'a> {
    /// Build a handler whose scratch host lives in `element`'s tree.
    fn new(element: &NodeRef<'a>) -> Option<Self> {
        element.append_html("<div></div>");
        let scratch = element.last_child()?;
        scratch.remove_from_parent();
        Some(FootnoteHandler {
            scratch,
            pending_removals: Vec::new(),
        })
    }

    /// Parse `html` and return its first node, detached -- `doc.createElement` and friends.
    ///
    /// Spillover nodes are dropped. They only arise when the source markup is non-conforming
    /// (`<p><div>` re-parses as two siblings), which a tree html5ever itself produced cannot be.
    fn create_html(&self, html: &str) -> Option<NodeRef<'a>> {
        self.scratch.append_html(html);
        let children = self.scratch.children();
        for extra in children.iter().skip(1) {
            extra.remove_from_parent();
        }
        let first = children.first().copied()?;
        first.remove_from_parent();
        Some(first)
    }

    /// `doc.createElement(tag)`.
    fn create(&self, tag: &str) -> Option<NodeRef<'a>> {
        self.create_html(&format!("<{tag}></{tag}>"))
    }

    /// `node.cloneNode(true)`, via an outer-HTML round trip.
    ///
    /// The only clone available: `dom_query` has no node-copy API. Equivalent for everything
    /// that reaches this module, with one edge -- a clone taken outside its required parent
    /// (a bare `<tr>`, say) would be dropped by the fragment parser. Footnote definitions are
    /// paragraphs, list items and divs, so that case does not arise.
    fn clone_deep(&self, node: &NodeRef<'a>) -> Option<NodeRef<'a>> {
        let html = node.html();
        if html.is_empty() {
            return None;
        }
        self.create_html(&html)
    }

    /// `doc.createTextNode(text)`.
    ///
    /// Parsed inside a throwaway element and lifted out: a whitespace-only fragment at the top
    /// level can be swallowed by the tree builder, and the Arxiv multi-citation path needs a
    /// bare `" "` separator node.
    fn create_text(&self, text: &str) -> Option<NodeRef<'a>> {
        let holder = self.create_html(&format!("<i>{}</i>", escape_text(text)))?;
        let node = holder.first_child()?;
        node.remove_from_parent();
        Some(node)
    }

    /// Record a footnote if `id` is non-empty and unseen.
    ///
    /// Without `explicit_num`, assigns the next sequential slot. With it, uses that key and
    /// advances `state.count` past it so later sequential adds do not collide.
    fn add_footnote(
        state: &mut CollectState<'a>,
        id: &str,
        content: NodeRef<'a>,
        explicit_num: Option<u64>,
    ) -> bool {
        if id.is_empty() || state.processed_ids.contains(id) {
            return false;
        }
        let key = explicit_num.unwrap_or(state.count);
        state.footnotes.insert(
            key,
            FootnoteData {
                content,
                original_id: id.to_string(),
                refs: Vec::new(),
            },
        );
        state.processed_ids.insert(id.to_string());
        match explicit_num {
            None => state.count += 1,
            Some(n) if n >= state.count => state.count = n + 1,
            Some(_) => {}
        }
        true
    }

    // -- item and reference construction ------------------------------------------------------

    /// Build the `<li class="footnote" id="fn:N">` for one footnote, backlinks included.
    ///
    /// Upstream also accepts a raw HTML string as `content`; nothing in this module ever passes
    /// one (every collector produces an element), so that branch is unreachable and not ported.
    fn create_footnote_item(
        &self,
        footnote_number: i64,
        content: &NodeRef<'a>,
        refs: &[String],
    ) -> Option<NodeRef<'a>> {
        let new_item = self.create_html(&format!(
            r#"<li class="footnote" id="fn:{footnote_number}"></li>"#
        ))?;

        let children = content.element_children();
        let has_paragraphs = children.iter().any(|c| tag_name(c) == "p");
        let has_block_children = children
            .iter()
            .any(|c| BLOCK_LEVEL_ELEMENTS.contains(&tag_name(c).as_str()));

        if !has_paragraphs && !has_block_children {
            // Wrap inline content in a paragraph.
            let paragraph = self.create("p")?;
            transfer_content(content, &paragraph);
            self.remove_backrefs(&paragraph);
            new_item.append_child(&paragraph.id);
        } else if !has_paragraphs {
            // Append block children directly to avoid invalid <p><div> nesting. Note that text
            // nodes between the block children are dropped -- upstream walks `content.children`,
            // which is elements only.
            for child in &children {
                if self.is_backref_link(child) {
                    continue;
                }
                let Some(clone) = self.clone_deep(child) else {
                    continue;
                };
                self.remove_backrefs(&clone);
                new_item.append_child(&clone.id);
            }
        } else {
            for child in &children {
                if self.is_backref_link(child) {
                    continue;
                }
                if tag_name(child) == "p" {
                    if js_trim(&child.text()).is_empty() && qs(child, &IMG_OR_BR).is_none() {
                        continue;
                    }
                    let new_p = self.create("p")?;
                    transfer_content(child, &new_p);
                    self.remove_backrefs(&new_p);
                    new_item.append_child(&new_p.id);
                } else {
                    let Some(clone) = self.clone_deep(child) else {
                        continue;
                    };
                    self.remove_backrefs(&clone);
                    new_item.append_child(&clone.id);
                }
            }
        }

        // `querySelector('p:last-of-type')` is the first element in *document order* that is the
        // last <p> among its own siblings -- so a <p> nested in a leading <div> wins over the
        // item's own trailing <p>. Surprising, and reproduced.
        let last_paragraph = qs(&new_item, &P_LAST_OF_TYPE).unwrap_or(new_item);
        for (index, ref_id) in refs.iter().enumerate() {
            let trailing = if index + 1 < refs.len() { " " } else { "" };
            last_paragraph.append_html(format!(
                r##"<a href="#{}" title="return to article" class="footnote-backref">↩{}</a>"##,
                escape_attr(ref_id),
                trailing
            ));
        }

        Some(new_item)
    }

    /// Build the inline `<sup id="fnref:N"><a href="#fn:N">N</a></sup>` marker.
    fn create_footnote_reference(
        &self,
        footnote_number: &str,
        ref_id: &str,
    ) -> Option<NodeRef<'a>> {
        self.create_html(&format!(
            r##"<sup id="{}"><a href="#fn:{}">{}</a></sup>"##,
            escape_attr(ref_id),
            escape_attr(footnote_number),
            escape_text(footnote_number)
        ))
    }

    // -- the footnote-list sweep ---------------------------------------------------------------

    /// Collect footnote definitions from every recognised list container, then fall back to the
    /// heuristic ladder if nothing was found.
    fn collect_footnotes(&mut self, element: &NodeRef<'a>) -> Footnotes<'a> {
        let mut state = CollectState {
            footnotes: BTreeMap::new(),
            processed_ids: HashSet::new(),
            count: 1,
        };

        for list in qsa_list(element, &FOOTNOTE_LISTS) {
            // Wikidot uses div.footnotes-footer containing div.footnote-footer children.
            if matches(&list, &DIV_FOOTNOTES_FOOTER) {
                for div in qsa(&list, &DIV_FOOTNOTE_FOOTER) {
                    // The id is bound before matching: a `Captures` borrows its haystack, so a
                    // temporary `dom_id(...)` would not outlive the `let`.
                    let div_id = dom_id(&div);
                    let Some(caps) = FOOTNOTE_NUM_ID_RE.captures(&div_id) else {
                        continue;
                    };
                    let id = caps[1].to_string();
                    // Redundant with add_footnote's own check; upstream has both.
                    if state.processed_ids.contains(&id) {
                        continue;
                    }
                    // Clone to avoid modifying the original DOM.
                    let Some(clone) = self.clone_deep(&div) else {
                        continue;
                    };
                    if let Some(back_link) = qs(&clone, &ANY_A) {
                        back_link.remove_from_parent();
                    }
                    let inner = clone.inner_html();
                    let text = LEADING_DOT_RE.replace(&inner, "");
                    let Some(content_div) = self.create("div") else {
                        continue;
                    };
                    content_div.set_html(js_trim(&text));
                    Self::add_footnote(&mut state, &id, content_div, None);
                }
                continue;
            }

            // pulldown-cmark / mdBook / zola: standalone div.footnote-definition.
            // Skip if wrapped in div.footnote-definitions (handled by the next branch).
            let wrapped = list
                .parent()
                .is_some_and(|p| matches(&p, &DIV_FOOTNOTE_DEFINITIONS));
            if matches(&list, &DIV_FOOTNOTE_DEFINITION) && !wrapped {
                let id = dom_id(&list).to_lowercase();
                let Some(clone) = self.clone_deep(&list) else {
                    continue;
                };
                if let Some(label) = qs(&clone, &SUP_DEFINITION_LABEL) {
                    label.remove_from_parent();
                }
                Self::add_footnote(&mut state, &id, clone, None);
                continue;
            }

            // Hugo/org-mode: div.footnote-definitions containing div.footnote-definition children
            // Each child: <sup id="footnote-N"><a href="#footnote-reference-N">N</a></sup>
            //              <div class="footnote-body"><p>content</p></div>
            if matches(&list, &DIV_FOOTNOTE_DEFINITIONS) {
                for def in qsa(&list, &DIV_FOOTNOTE_DEFINITION) {
                    let (Some(sup_el), Some(body)) =
                        (qs(&def, &SUP_WITH_ID), qs(&def, &FOOTNOTE_BODY))
                    else {
                        continue;
                    };
                    let Some(clone) = self.clone_deep(&body) else {
                        continue;
                    };
                    Self::add_footnote(&mut state, &dom_id(&sup_el).to_lowercase(), clone, None);
                }
                if let Some(parent) = list.parent() {
                    if parent.id != element.id && parent.has_class("footnotes") {
                        self.pending_removals.push(parent);
                    }
                }
                continue;
            }

            // Easy Footnotes WP plugin: li items have no id, id is on a child span.
            if matches(&list, &OL_EASY_WRAPPER) {
                for li in qsa(&list, &LI_EASY_SINGLE) {
                    let Some(id_span) = qs(&li, &SPAN_EASY_BOTTOM) else {
                        continue;
                    };
                    let Some(clone) = self.clone_deep(&li) else {
                        continue;
                    };
                    if let Some(n) = qs(&clone, &SPAN_EASY_BOTTOM) {
                        n.remove_from_parent();
                    }
                    if let Some(n) = qs(&clone, &A_EASY_TO_TOP) {
                        n.remove_from_parent();
                    }
                    Self::add_footnote(&mut state, &dom_id(&id_span).to_lowercase(), clone, None);
                }
                // Track empty anchor spans left in the body by the plugin for later removal.
                for span in qsa(element, &SPAN_EASY_MARGIN) {
                    self.pending_removals.push(span);
                }
                continue;
            }

            // GNU Texinfo / makeinfo: <div class="footnotes-segment"> with one heading per
            // footnote -- <h5 class="footnote-body-heading"><a id="FOOTn" href="#DOCFn">(n)</a>
            // </h5> followed by the body <p>. Inline markers (<a class="footnote" id="DOCFn"
            // href="#FOOTn">) reference the heading anchor id, so register under that id.
            if matches(&list, &DIV_FOOTNOTES_SEGMENT) {
                for heading in qsa(&list, &H5_BODY_HEADING) {
                    let id = qs(&heading, &A_WITH_ID)
                        .map(|a| dom_id(&a))
                        .unwrap_or_default()
                        .to_lowercase();
                    if id.is_empty() {
                        continue;
                    }
                    let Some(content_div) = self.create("div") else {
                        continue;
                    };
                    let mut sibling = heading.next_element_sibling();
                    while let Some(sib) = sibling {
                        if tag_name(&sib) == "h5" && sib.has_class("footnote-body-heading") {
                            break;
                        }
                        if !js_trim(&sib.text()).is_empty() || qs(&sib, &IMG_OR_BR).is_some() {
                            content_div.append_html(sib.html());
                        }
                        sibling = sib.next_element_sibling();
                    }
                    Self::add_footnote(&mut state, &id, content_div, None);
                }
                self.pending_removals.push(list);
                continue;
            }

            // Substack has individual footnote divs with no parent.
            if matches(&list, &DIV_SUBSTACK_FOOTNOTE) {
                let anchor = qs(&list, &A_FOOTNOTE_NUMBER);
                let content = qs(&list, &FOOTNOTE_CONTENT);
                if let (Some(anchor), Some(content)) = (anchor, content) {
                    // Note: the live node, not a clone -- createFootnoteItem will later move its
                    // children out of the document. Upstream does the same.
                    let id = dom_id(&anchor).replacen("footnote-", "", 1).to_lowercase();
                    Self::add_footnote(&mut state, &id, content, None);
                }
                continue;
            }

            for li in qsa(&list, &LIST_ITEMS) {
                let (id, content) = self.extract_list_item_id_and_content(&li);
                Self::add_footnote(&mut state, &id, content.unwrap_or(li), None);
            }
        }

        // Upstream's array of `this`-bound methods. Spelled as fn pointers rather than closures
        // so the call below can take `&mut self` for each in turn.
        let fallbacks: [fn(&mut Self, &NodeRef<'a>, &mut CollectState<'a>); 8] = [
            Self::try_data_type_footnotes,
            Self::try_generic_id_detection,
            Self::try_word_export,
            Self::try_google_docs,
            Self::try_labeled_section,
            Self::try_loose_footnotes,
            Self::try_class_footnote,
            Self::try_br_separated_footnotes,
        ];
        for fallback in fallbacks {
            if state.count > 1 {
                break;
            }
            fallback(self, element, &mut state);
        }

        state.footnotes
    }

    // -- fallback ladder -----------------------------------------------------------------------

    /// O'Reilly / HTMLBook: footnote definitions are `<p data-type="footnote" id="chNNfnK">`,
    /// each opening with a `<sup><a href="#…-marker">K</a></sup>` backlink.
    ///
    /// The body text (including the inline `<a data-type="noteref">` markers) is otherwise
    /// indistinguishable from definitions to [`Self::try_generic_id_detection`], which would
    /// mis-collect surrounding paragraphs as footnote content (#296), so this explicit markup is
    /// handled first.
    fn try_data_type_footnotes(&mut self, element: &NodeRef<'a>, state: &mut CollectState<'a>) {
        for def in qsa(element, &P_DATA_TYPE_FOOTNOTE) {
            let id = dom_id(&def).to_lowercase();
            if id.is_empty() {
                continue;
            }
            let Some(content_div) = self.create("div") else {
                continue;
            };
            let Some(clone) = self.clone_deep(&def) else {
                continue;
            };
            // Strip the leading backlink marker (<sup><a href="#…-marker">K</a></sup>).
            if let Some(marker) = clone.element_children().first().copied() {
                if tag_name(&marker) == "sup" && qs(&marker, &A_HREF_HASH).is_some() {
                    marker.remove_from_parent();
                    trim_leading_whitespace(&clone);
                }
            }
            content_div.append_child(&clone.id);
            Self::add_footnote(state, &id, content_div, None);
            self.pending_removals.push(def);
        }
    }

    /// Generic fallback: detect footnotes by numeric anchor text referencing an in-container id.
    fn try_generic_id_detection(&mut self, element: &NodeRef<'a>, state: &mut CollectState<'a>) {
        let mut candidate_refs: HashMap<String, Vec<NodeRef<'a>>> = HashMap::new();
        for a in qsa(element, &A_HREF_HASH) {
            let fragment = get_href_fragment(Some(&a));
            if fragment.is_empty() {
                continue;
            }
            let text = js_trim(&a.text()).to_string();
            if !FOOTNOTE_MARKER_RE.is_match(&text) {
                continue;
            }
            candidate_refs.entry(fragment).or_default().push(a);
        }

        if candidate_refs.len() < 2 {
            return;
        }

        let fragment_set: HashSet<String> = candidate_refs.keys().cloned().collect();
        // Quadratic in the worst case -- `findMatchingFootnoteElements` is a subtree scan run
        // once per container. Upstream is identical; left alone rather than silently re-shaped.
        let mut best_container: Option<NodeRef<'a>> = None;
        let mut best_match_count = 0usize;

        for container in qsa(element, &GENERIC_CONTAINERS) {
            if container.id == element.id {
                continue;
            }
            let match_count = self
                .find_matching_footnote_elements(&container, &fragment_set)
                .len();
            // `>=` on the running best, so the LAST container with the maximal count wins.
            if match_count >= 2 && match_count >= best_match_count {
                best_match_count = match_count;
                best_container = Some(container);
            }
        }

        let Some(container) = best_container else {
            return;
        };

        // Validate: require >=75% of external candidate refs (anchors outside the container,
        // i.e. not back-links) to point to footnote elements in this container.
        // This prevents equation/theorem cross-references in the body from being
        // mis-classified as footnotes when only a subset link to any one container.
        let ordered_elements = self.find_matching_footnote_elements(&container, &fragment_set);
        let footnote_fragments: HashSet<String> =
            ordered_elements.iter().map(|(_, id)| id.clone()).collect();
        let mut external_total = 0usize;
        let mut external_match = 0usize;
        for (frag, anchors) in &candidate_refs {
            if anchors.iter().any(|a| contains(&container, a)) {
                continue; // back-link
            }
            external_total += 1;
            if footnote_fragments.contains(frag) {
                external_match += 1;
            }
        }
        let threshold = std::cmp::max(2, ((external_total as f64) * 0.75).ceil() as usize);
        // Upstream nulls `bestContainer` here but still runs the collection loop below -- only
        // the container removal is skipped. That reads like a bug (a failed validation should
        // presumably discard the footnotes too), but it is the shipped behaviour and it is what
        // the fixtures encode, so it is reproduced exactly.
        let validated = external_match >= threshold;

        for (el, id) in &ordered_elements {
            if state.processed_ids.contains(id) {
                continue;
            }

            let Some(content_div) = self.create("div") else {
                continue;
            };
            let Some(clone) = self.clone_deep(el) else {
                continue;
            };

            // Remove empty/numeric ID anchors (e.g. <a id="r1"></a> or <a id="r1">1.</a>).
            // The selector is built from the *lowercased* fragment, so an element whose real id
            // has capitals never matches -- upstream's behaviour, since attribute values are
            // matched case-sensitively.
            let id_anchor = compile(&format!(r#"a[id="{}"]"#, escape_css_string(id)))
                .and_then(|m| qs(&clone, &Some(m)));
            if let Some(anchor) = id_anchor {
                let text = js_trim(&anchor.text()).to_string();
                if text.is_empty() || NUMERIC_ANCHOR_TEXT_RE.is_match(&text) {
                    anchor.remove_from_parent();
                }
            }

            // Remove named anchor footnote marker (e.g. Gutenberg).
            if let Some(named) = qs(&clone, &A_NAME) {
                if named
                    .attr("name")
                    .map(|n| n.to_lowercase())
                    .is_some_and(|n| &n == id)
                {
                    named.remove_from_parent();
                }
            }

            if let Some(first_text) = clone.first_child() {
                if first_text.is_text() {
                    let t = first_text.text();
                    let stripped = LEADING_NUM_DOT_RE.replace(&t, "");
                    let stripped = LEADING_WS_RE.replace(&stripped, "");
                    first_text.set_text(&*stripped);
                }
            }

            if matches(&clone, &LI) {
                transfer_content(&clone, &content_div);
            } else {
                content_div.append_child(&clone.id);
            }

            let mut sibling = el.next_element_sibling();
            while let Some(sib) = sibling {
                if !dom_id(&sib).is_empty() {
                    break;
                }
                let sib_anchor_id = self.get_child_anchor_id(&sib);
                if !sib_anchor_id.is_empty() && fragment_set.contains(&sib_anchor_id) {
                    break;
                }
                content_div.append_html(sib.html());
                sibling = sib.next_element_sibling();
            }

            Self::add_footnote(state, id, content_div, None);
        }

        if validated {
            self.pending_removals.push(container);
        }
    }

    /// Microsoft Word HTML export: body refs use `href="#_ftn[N]"`, footnote list items contain
    /// back-links `href="..#_ftnref[N]"` (no IDs on elements).
    fn try_word_export(&mut self, element: &NodeRef<'a>, state: &mut CollectState<'a>) {
        let word_backrefs = qsa(element, &A_HREF_FTNREF_HASH);
        if word_backrefs.len() < 2 {
            return;
        }

        let mut pairs: Vec<(i64, NodeRef<'a>)> = Vec::new();
        for anchor in word_backrefs {
            if let Some(caps) = FTNREF_RE.captures(&get_href_fragment(Some(&anchor))) {
                if let Some(num) = js_parse_int(&caps[1]) {
                    pairs.push((num, anchor));
                }
            }
        }
        // JavaScript's `Array.prototype.sort` is stable, as is `sort_by_key`.
        pairs.sort_by_key(|(num, _)| *num);

        for (num, anchor) in pairs {
            let original_id = format!("_ftn{num}");
            if state.processed_ids.contains(&original_id) {
                continue;
            }

            let mut container = anchor.parent();
            while let Some(c) = container {
                if c.id == element.id {
                    break;
                }
                let tag = tag_name(&c);
                if tag == "p" || tag == "div" || tag == "li" {
                    break;
                }
                container = c.parent();
            }
            let Some(container) = container else { continue };
            if container.id == element.id {
                continue;
            }

            let Some(clone) = self.clone_deep(&container) else {
                continue;
            };
            if let Some(backref_anchor) = qs(&clone, &A_HREF_FTNREF) {
                match closest_m(&backref_anchor, &SUP) {
                    Some(wrap_sup) => wrap_sup.remove_from_parent(),
                    None => backref_anchor.remove_from_parent(),
                }
            }

            let Some(content_div) = self.create("div") else {
                continue;
            };
            content_div.append_child(&clone.id);

            Self::add_footnote(state, &original_id, content_div, Some(num.max(0) as u64));
            self.pending_removals.push(container);
        }
    }

    /// Google Docs/Sites: `p[id^="ftnt"]` with back-link `a[href*="#ftnt_ref"]`.
    fn try_google_docs(&mut self, element: &NodeRef<'a>, state: &mut CollectState<'a>) {
        let mut gdoc_pairs: Vec<(i64, NodeRef<'a>)> = Vec::new();
        for p in qsa(element, &P_ID_FTNT) {
            if let Some(caps) = FTNT_RE.captures(&dom_id(&p)) {
                if let Some(num) = js_parse_int(&caps[1]) {
                    gdoc_pairs.push((num, p));
                }
            }
        }

        if gdoc_pairs.len() < 2 {
            return;
        }

        gdoc_pairs.sort_by_key(|(num, _)| *num);
        for (num, el) in &gdoc_pairs {
            let original_id = format!("ftnt{num}");
            if state.processed_ids.contains(&original_id) {
                continue;
            }

            let Some(clone) = self.clone_deep(el) else {
                continue;
            };
            if let Some(back) = qs(&clone, &A_HREF_FTNT_REF) {
                back.remove_from_parent();
            }

            let Some(content_div) = self.create("div") else {
                continue;
            };
            content_div.append_child(&clone.id);

            Self::add_footnote(state, &original_id, content_div, Some((*num).max(0) as u64));

            // Remove the paragraph and its wrapper div.
            self.pending_removals.push(*el);
            if let Some(parent) = el.parent() {
                if parent.id != element.id
                    && tag_name(&parent) == "div"
                    && parent.element_children().len() == 1
                {
                    self.pending_removals.push(parent);
                }
            }
        }

        // Remove "Footnotes" heading preceding the first footnote.
        let first_el = gdoc_pairs[0].1;
        let first_parent = first_el.parent();
        let scan_from = match first_parent {
            Some(p) if p.id != element.id && tag_name(&p) == "div" => p,
            _ => first_el,
        };
        if let Some(prev) = scan_from.prev_element_sibling() {
            let heading_text = prev.text();
            if is_heading_tag(&tag_name(&prev))
                && FOOTNOTE_SECTION_RE.is_match(js_trim(&heading_text))
            {
                self.pending_removals.push(prev);
            }
        }
    }

    /// Loose footnotes: trailing numbered paragraphs cross-referenced with inline `<sup>N</sup>`
    /// refs, or a direct-child container whose child `<p>`s are all numbered paragraphs.
    fn try_loose_footnotes(&mut self, element: &NodeRef<'a>, state: &mut CollectState<'a>) {
        let Some((paragraphs, to_remove)) = self.find_loose_footnote_paragraphs(element) else {
            return;
        };

        let to_remove_set: HashSet<_> = to_remove.iter().map(|n| n.id).collect();
        for i in 0..paragraphs.len() {
            let def_para = paragraphs[i].el;
            let next_def = paragraphs.get(i + 1).map(|p| p.el.id);

            let Some(content_div) = self.strip_marker_and_wrap(&def_para) else {
                continue;
            };
            let mut sibling = def_para.next_element_sibling();
            while let Some(sib) = sibling {
                if Some(sib.id) == next_def || !to_remove_set.contains(&sib.id) {
                    break;
                }
                content_div.append_html(sib.html());
                sibling = sib.next_element_sibling();
            }

            Self::add_footnote(state, &paragraphs[i].num.to_string(), content_div, None);
        }

        self.pending_removals.extend(to_remove);
    }

    /// Class-based footnote paragraphs: `<p class="footnote"><sup>N</sup>content...</p>`.
    ///
    /// The "footnote" class is a strong enough signal that we don't require cross-validation
    /// or a minimum count, so even a single footnote is detected.
    fn try_class_footnote(&mut self, element: &NodeRef<'a>, state: &mut CollectState<'a>) {
        let mut footnote_paragraphs: Vec<NumberedParagraph<'a>> = Vec::new();
        for p in qsa(element, &P_FOOTNOTE) {
            if let Some(num) = self.parse_footnote_num(&p) {
                footnote_paragraphs.push(NumberedParagraph { num, el: p });
            }
        }

        for np in &footnote_paragraphs {
            let Some(content) = self.strip_marker_and_wrap(&np.el) else {
                continue;
            };
            Self::add_footnote(state, &np.num.to_string(), content, None);
        }
        self.pending_removals
            .extend(footnote_paragraphs.iter().map(|p| p.el));
    }

    /// Labeled footnote sections: a container whose class/id contains "footnote" and whose first
    /// heading matches [`FOOTNOTE_SECTION_RE`].
    ///
    /// The heading is a strong enough signal that even a single footnote is detected. Handles
    /// CSS module hashes like "PostDetail__UQuRMa__footnotes".
    fn try_labeled_section(&mut self, element: &NodeRef<'a>, state: &mut CollectState<'a>) {
        for container in qsa(element, &DIV_SECTION_ASIDE) {
            let class_attr = class_name(&container);
            let id = dom_id(&container);
            if !class_attr.to_lowercase().contains("footnote")
                && !id.to_lowercase().contains("footnote")
            {
                continue;
            }

            let Some(heading) = qs(&container, &HEADINGS) else {
                continue;
            };
            if !FOOTNOTE_SECTION_RE.is_match(js_trim(&heading.text())) {
                continue;
            }

            // Definitions are either numbered paragraphs or an ordered list. `||` short-circuits,
            // so the list branch only runs when the paragraph branch found nothing.
            if !self.collect_section_paragraphs(&container, state)
                && !self.collect_section_list(&container, state)
            {
                continue;
            }

            self.pending_removals.push(container);
            break;
        }
    }

    /// Several definitions packed into one block and separated by `<br>`, each segment opening
    /// with a named anchor.
    ///
    /// ```text
    /// <p><a name="one"><sup>1</sup></a> text… ↩<br><br><a name="two">…</p>
    /// ```
    ///
    /// Anchor names must be targeted by inline numeric links, so ordinary `<br>`-separated prose
    /// is not mistaken for footnotes.
    fn try_br_separated_footnotes(&mut self, element: &NodeRef<'a>, state: &mut CollectState<'a>) {
        let mut linked_fragments: HashSet<String> = HashSet::new();
        for a in qsa(element, &A_HREF_STARTS_HASH) {
            if FOOTNOTE_MARKER_RE.is_match(js_trim(&a.text())) {
                let fragment = get_href_fragment(Some(&a));
                if !fragment.is_empty() {
                    linked_fragments.insert(fragment);
                }
            }
        }
        if linked_fragments.len() < 2 {
            return;
        }

        for block in qsa(element, &P_OR_DIV) {
            if qs(&block, &BR).is_none() {
                continue;
            }

            let mut defs: Vec<(String, Vec<NodeRef<'a>>)> = Vec::new();
            for nodes in split_on_breaks(&block) {
                let Some(anchor) = leading_anchor(&nodes) else {
                    continue;
                };
                let id = anchor
                    .attr("name")
                    .map(|n| n.to_string())
                    .filter(|n| !n.is_empty())
                    .unwrap_or_else(|| dom_id(&anchor))
                    .to_lowercase();
                if id.is_empty() || !linked_fragments.contains(&id) {
                    continue;
                }
                let kept: Vec<NodeRef<'a>> =
                    nodes.into_iter().filter(|n| n.id != anchor.id).collect();
                defs.push((id, kept));
            }

            if defs.len() < 2 {
                continue;
            }

            for (id, nodes) in &defs {
                let Some(content_div) = self.create("div") else {
                    continue;
                };
                for node in nodes {
                    content_div.append_html(node.html());
                }
                self.remove_backrefs(&content_div);
                trim_leading_whitespace(&content_div);
                Self::add_footnote(state, id, content_div, None);
            }

            self.pending_removals.push(block);
            // Drop the divider that set the block off from the article body.
            if let Some(prev) = block.prev_element_sibling() {
                if tag_name(&prev) == "hr" {
                    self.pending_removals.push(prev);
                }
            }
            return;
        }
    }

    /// Section definitions as numbered paragraphs, with any following unnumbered siblings folded
    /// into the same footnote.
    fn collect_section_paragraphs(
        &mut self,
        container: &NodeRef<'a>,
        state: &mut CollectState<'a>,
    ) -> bool {
        let mut paragraphs: Vec<NumberedParagraph<'a>> = Vec::new();
        for p in qsa(container, &P) {
            if let Some(num) = self.parse_footnote_num(&p) {
                paragraphs.push(NumberedParagraph { num, el: p });
            }
        }

        if paragraphs.is_empty() {
            return false;
        }

        let numbered_set: HashSet<_> = paragraphs.iter().map(|p| p.el.id).collect();
        for np in &paragraphs {
            let Some(content_div) = self.strip_marker_and_wrap(&np.el) else {
                continue;
            };

            // Collect subsequent siblings until the next numbered paragraph.
            let mut sibling = np.el.next_element_sibling();
            while let Some(sib) = sibling {
                if numbered_set.contains(&sib.id) {
                    break;
                }
                if !js_trim(&sib.text()).is_empty() {
                    content_div.append_html(sib.html());
                }
                self.pending_removals.push(sib);
                sibling = sib.next_element_sibling();
            }

            Self::add_footnote(state, &np.num.to_string(), content_div, None);
            self.pending_removals.push(np.el);
        }

        true
    }

    /// Section definitions as an ordered list, e.g.
    /// `<h4>Footnotes</h4><ol><li id="footnote-1">…</li></ol>`.
    ///
    /// Items are numbered by position; the item id is kept so href-based inline refs still match.
    fn collect_section_list(
        &mut self,
        container: &NodeRef<'a>,
        state: &mut CollectState<'a>,
    ) -> bool {
        let Some(list) = qs(container, &OL) else {
            return false;
        };

        let items: Vec<NodeRef<'a>> = list
            .children()
            .into_iter()
            .filter(|el| tag_name(el) == "li")
            .collect();
        if items.is_empty() {
            return false;
        }

        for (index, li) in items.iter().enumerate() {
            let raw = dom_id(li).to_lowercase();
            let id = if raw.is_empty() {
                (index + 1).to_string()
            } else {
                raw
            };
            let Some(clone) = self.clone_deep(li) else {
                continue;
            };
            Self::add_footnote(state, &id, clone, None);
        }

        true
    }

    // -- shared helpers -------------------------------------------------------------------------

    /// Clone `el`, drop its leading marker element and wrap the result in a `<div>`.
    ///
    /// The *first element child* is removed unconditionally -- not only a `<sup>`. Every caller
    /// has already run the element through [`Self::parse_footnote_num`], so that child is always
    /// the marker.
    fn strip_marker_and_wrap(&self, el: &NodeRef<'a>) -> Option<NodeRef<'a>> {
        let content_div = self.create("div")?;
        let clone = self.clone_deep(el)?;
        if let Some(marker) = clone.element_children().first().copied() {
            if is_bold_wrapped_sup(&marker) {
                if let Some(inner) = marker.element_children().first().copied() {
                    inner.remove_from_parent();
                }
                trim_leading_whitespace(&marker);
            } else {
                marker.remove_from_parent();
                trim_leading_whitespace(&clone);
            }
        }
        content_div.append_child(&clone.id);
        Some(content_div)
    }

    /// The footnote number an element leads with, or `None`.
    ///
    /// The marker must be the very first child node (no preceding text) and must be a `<sup>`,
    /// a `<strong>`, or a `<sup>` wrapped in `<b>`/`<strong>`; its text must be exactly the
    /// decimal form of a number >= 1.
    fn parse_footnote_num(&self, el: &NodeRef<'a>) -> Option<i64> {
        let first_child = el.first_child()?;
        let first_element = el.element_children().first().copied()?;
        if first_element.id != first_child.id {
            return None;
        }

        let mut first = first_element;
        let mut tag = tag_name(&first);
        if is_bold_wrapped_sup(&first) {
            first = first.element_children().first().copied()?;
            tag = "sup".to_string();
        }
        if tag != "sup" && tag != "strong" {
            return None;
        }
        let num_text = js_trim(&first.text()).to_string();
        let num = js_parse_int(&num_text)?;
        if num >= 1 && num.to_string() == num_text {
            Some(num)
        } else {
            None
        }
    }

    /// True when at least two of the candidate numbers also appear as bare `<sup>N</sup>` markers
    /// outside the candidate paragraphs.
    fn cross_validate(&self, element: &NodeRef<'a>, paragraphs: &[NumberedParagraph<'a>]) -> bool {
        let numbered_nums: HashSet<i64> = paragraphs.iter().map(|p| p.num).collect();
        let mut matched_nums: HashSet<i64> = HashSet::new();
        for sup in qsa(element, &SUP) {
            if paragraphs.iter().any(|fnp| contains(&fnp.el, &sup)) {
                continue;
            }
            if qs(&sup, &ANY_A).is_some() {
                continue; // already standardized or linked
            }
            let text = js_trim(&sup.text()).to_string();
            if let Some(n) = js_parse_int(&text) {
                if n >= 1 && n.to_string() == text && numbered_nums.contains(&n) {
                    matched_nums.insert(n);
                }
            }
        }
        matched_nums.len() >= 2
    }

    /// The numbered definition paragraphs of a loose footnote block, plus everything that should
    /// be removed with them.
    fn find_loose_footnote_paragraphs(
        &self,
        element: &NodeRef<'a>,
    ) -> Option<(Vec<NumberedParagraph<'a>>, Vec<NodeRef<'a>>)> {
        // Use parent of last <p> as scan container for nested layouts (e.g. Next.js).
        let all_ps = qsa(element, &P);
        let container = match all_ps.last() {
            Some(last) => last.parent().unwrap_or(*element),
            None => *element,
        };
        let children = container.element_children();

        // Strategy 1: forward-scan after the last <hr>.
        for i in (0..children.len()).rev() {
            if tag_name(&children[i]) != "hr" {
                continue;
            }

            let mut paragraphs: Vec<NumberedParagraph<'a>> = Vec::new();
            for child in children.iter().skip(i + 1) {
                if let Some(num) = self.parse_footnote_num(child) {
                    paragraphs.push(NumberedParagraph { num, el: *child });
                }
            }

            if paragraphs.len() >= 2 && self.cross_validate(element, &paragraphs) {
                return Some((paragraphs, children[i..].to_vec()));
            }
            break; // only check the last <hr>
        }

        // Strategy 2: backward-scan for trailing numbered paragraphs.
        let mut trailing_numbered: Vec<NumberedParagraph<'a>> = Vec::new();
        let mut first_footnote_idx: isize = -1;
        for i in (0..children.len()).rev() {
            let child = children[i];
            let tag = tag_name(&child);

            if tag == "p" {
                if let Some(num) = self.parse_footnote_num(&child) {
                    trailing_numbered.insert(0, NumberedParagraph { num, el: child });
                    first_footnote_idx = i as isize;
                    continue;
                }
                break; // non-numbered paragraph -- stop
            }

            if tag == "ul" || tag == "ol" || tag == "blockquote" {
                continue;
            }
            break; // any other element (heading, div, ...) -- stop
        }

        if trailing_numbered.len() >= 2 && self.cross_validate(element, &trailing_numbered) {
            let mut to_remove: Vec<NodeRef<'a>> = children[first_footnote_idx as usize..].to_vec();

            if let Some(prev) = trailing_numbered[0].el.prev_element_sibling() {
                let prev_tag = tag_name(&prev);
                let heading_text = prev.text();
                if is_heading_tag(&prev_tag) && FOOTNOTE_SECTION_RE.is_match(js_trim(&heading_text))
                {
                    to_remove.insert(0, prev);
                }
            }

            return Some((trailing_numbered, to_remove));
        }

        // Strategy 3: catches footnotes followed by non-footnote trailing content, or footnotes
        // in a different container than the last <p>.
        let half_para_idx = all_ps.len() / 2;
        let mut scattered: Vec<NumberedParagraph<'a>> = Vec::new();
        for p in all_ps.iter().skip(half_para_idx) {
            if let Some(num) = self.parse_footnote_num(p) {
                scattered.push(NumberedParagraph { num, el: *p });
            }
        }

        if scattered.len() >= 2 && self.cross_validate(element, &scattered) {
            let to_remove = scattered.iter().map(|p| p.el).collect();
            return Some((scattered, to_remove));
        }

        None
    }

    /// True for an `<a>` that is a return-to-article backlink.
    fn is_backref_link(&self, el: &NodeRef<'a>) -> bool {
        if tag_name(el) != "a" {
            return false;
        }
        // Note the order: trim first, *then* drop the variation selectors, so "↩\u{fe0f}" with
        // surrounding spaces still reduces to a bare arrow.
        let text = js_trim(&el.text()).replace(['\u{fe0e}', '\u{fe0f}'], "");
        if BACKREF_SYMBOLS_RE.is_match(&text) || el.has_class("footnote-backref") {
            return true;
        }
        // MediaWiki multi-ref backrefs: <a href="#cite_ref-...">3.0</a>
        el.attr("href").is_some_and(|h| h.starts_with("#cite_ref-"))
    }

    /// Strip backlinks, and the residue they leave behind, from a footnote body.
    fn remove_backrefs(&self, el: &NodeRef<'a>) {
        for a in qsa(el, &ANY_A) {
            if !self.is_backref_link(&a) {
                continue;
            }
            // Remove the wrapping <sup> if it only contained this link. An anchor already taken
            // out with its <sup> has no parent by now and falls through to a no-op removal,
            // exactly as upstream's stale NodeList entries do.
            match a.parent() {
                Some(p) if tag_name(&p) == "sup" && p.element_children().len() == 1 => {
                    p.remove_from_parent()
                }
                _ => a.remove_from_parent(),
            }
        }
        // Trim leading backref text nodes (e.g. bare "^" before numbered multi-ref links).
        while let Some(first) = el.first_child() {
            if !first.is_text() {
                break;
            }
            let text = first.text().to_string();
            if !text.is_empty() && BACKREF_RESIDUE_RE.is_match(&text) && text.contains('^') {
                first.remove_from_parent();
            } else {
                break;
            }
        }
        // Trim whitespace left where the backref was. Punctuation is kept -- a lone "." before
        // the backref ends the footnote's last sentence, it isn't residue.
        while let Some(last) = el.last_child() {
            if !last.is_text() {
                break;
            }
            if BLANK_RE.is_match(&last.text()) {
                last.remove_from_parent();
            } else {
                break;
            }
        }
    }

    /// The lowercased id (or `name`) of the first anchor inside `el` that carries either.
    fn get_child_anchor_id(&self, el: &NodeRef<'a>) -> String {
        let Some(anchor) = qs(el, &A_ID_OR_NAME) else {
            return String::new();
        };
        let id = dom_id(&anchor);
        if !id.is_empty() {
            return id.to_lowercase();
        }
        anchor
            .attr("name")
            .map(|n| n.to_lowercase())
            .unwrap_or_default()
    }

    /// Extract the footnote id and content element from a generic `<li>`/`<div role=listitem>`.
    ///
    /// Handles Science `.citations`, Arxiv `bib.bib*`, `fn:*`, `fn*`, Nature `data-counter`,
    /// MediaWiki `cite_note`.
    fn extract_list_item_id_and_content(&self, li: &NodeRef<'a>) -> (String, Option<NodeRef<'a>>) {
        if let Some(citations_div) = qs(li, &CITATIONS) {
            let cid = dom_id(&citations_div).to_lowercase();
            if cid.starts_with('r') {
                return (cid, qs(&citations_div, &CITATION_CONTENT));
            }
        }

        let raw_id = dom_id(li).to_lowercase();
        // Order matters: `fn:` must precede `fn`, else `fn:3` would strip to `:3`.
        for prefix in ["bib.bib", "fn:", "fn"] {
            if let Some(rest) = raw_id.strip_prefix(prefix) {
                return (rest.to_string(), Some(*li));
            }
        }
        if li.has_attr("data-counter") {
            let id = li
                .attr("data-counter")
                .map(|v| v.to_string())
                .unwrap_or_default();
            let id = id.strip_suffix('.').unwrap_or(&id).to_lowercase();
            return (id, Some(*li));
        }
        let last = raw_id.rsplit('/').next().unwrap_or("").to_string();
        let id = CITE_NOTE_RE
            .captures(&last)
            .map(|c| c[1].to_string())
            .unwrap_or(raw_id);
        (id, Some(*li))
    }

    /// Elements inside `container` that carry (or contain an anchor carrying) one of the
    /// candidate fragment ids, first occurrence per id, in document order.
    fn find_matching_footnote_elements(
        &self,
        container: &NodeRef<'a>,
        fragment_set: &HashSet<String>,
    ) -> Vec<(NodeRef<'a>, String)> {
        let mut results = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();
        for el in qsa(container, &LI_P_DIV) {
            let el_id = dom_id(&el);
            let mut id = String::new();
            if !el_id.is_empty() {
                let lowered = el_id.to_lowercase();
                if fragment_set.contains(&lowered) {
                    id = lowered;
                }
            } else {
                let anchor_id = self.get_child_anchor_id(&el);
                if !anchor_id.is_empty() && fragment_set.contains(&anchor_id) {
                    id = anchor_id;
                }
            }
            if !id.is_empty() && !seen.contains(&id) {
                seen.insert(id.clone());
                results.push((el, id));
            }
        }
        results
    }

    /// Swap `container` for `footnote_ref`, keeping any direct text it held.
    fn replace_container_preserving_text(
        &self,
        container: &NodeRef<'a>,
        footnote_ref: &NodeRef<'a>,
    ) {
        let mut direct_text = String::new();
        let mut has_child_elements = false;
        for node in container.children() {
            if node.is_text() {
                direct_text.push_str(&node.text());
            } else if node.is_element() {
                has_child_elements = true;
            }
        }
        let direct_text = js_trim(&direct_text).to_string();

        if !direct_text.is_empty() && has_child_elements {
            match self.create_text(&direct_text) {
                Some(text_node) => replace_with_nodes(container, &[text_node, *footnote_ref]),
                None => replace_with_node(container, footnote_ref),
            }
        } else {
            replace_with_node(container, footnote_ref);
        }
    }

    /// Walk out of nested `<span>`/`<sup>` wrappers around an inline reference.
    fn find_outer_footnote_container(&self, el: &NodeRef<'a>) -> NodeRef<'a> {
        let mut current = *el;
        let mut parent = el.parent();

        while let Some(p) = parent {
            let tag = tag_name(&p);
            if tag != "span" && tag != "sup" {
                break;
            }

            // Don't walk into spans that contain substantial non-footnote content.
            if tag == "span" {
                let mut has_non_footnote_content = false;
                for child in p.children() {
                    if child.id == current.id {
                        continue;
                    }
                    if child.is_text() && !js_trim(&child.text()).is_empty() {
                        has_non_footnote_content = true;
                        break;
                    }
                    if child.is_element() && tag_name(&child) != "sup" {
                        has_non_footnote_content = true;
                        break;
                    }
                }
                if has_non_footnote_content {
                    break;
                }
            }
            current = p;
            parent = p.parent();
        }

        current
    }

    // -- sidenote collectors ---------------------------------------------------------------------

    /// Tufte-style and inline sidenotes embedded in text.
    fn collect_inline_sidenotes(&mut self, element: &NodeRef<'a>) -> Footnotes<'a> {
        let mut footnotes: Footnotes<'a> = BTreeMap::new();
        let containers = qsa(element, &SIDENOTE_CONTAINERS);

        if containers.is_empty() {
            // Org Mode CSS sidenotes: label.footref + input.footref-toggle + span.sidenote
            let footrefs = qsa(element, &LABEL_FOOTREF);
            if !footrefs.is_empty() {
                let mut footnote_count: u64 = 1;
                for label in footrefs {
                    // Find the sidenote that follows this label (possibly with input in between).
                    // `tagName === 'INPUT'` upstream is uppercase; `dom_query` node names are
                    // lowercase, and comparing to "INPUT" here would silently match nothing.
                    let mut sibling = label.next_element_sibling();
                    if sibling
                        .is_some_and(|s| tag_name(&s) == "input" && s.has_class("footref-toggle"))
                    {
                        sibling = sibling.and_then(|s| s.next_element_sibling());
                    }
                    let Some(sidenote) = sibling else { continue };
                    if tag_name(&sidenote) != "span" || !sidenote.has_class("sidenote") {
                        continue;
                    }

                    let Some(content) = self.clone_deep(&sidenote) else {
                        continue;
                    };
                    // Remove the leading sup number from the sidenote content.
                    if let Some(leading_sup) = qs(&content, &SUP) {
                        if content
                            .first_child()
                            .is_some_and(|f| f.id == leading_sup.id)
                        {
                            leading_sup.remove_from_parent();
                        }
                    }

                    footnotes.insert(
                        footnote_count,
                        FootnoteData {
                            content,
                            original_id: footnote_count.to_string(),
                            refs: vec![format!("fnref:{footnote_count}")],
                        },
                    );

                    // Replace label + input + sidenote with a footnote reference.
                    let Some(reference) = self.create_footnote_reference(
                        &footnote_count.to_string(),
                        &format!("fnref:{footnote_count}"),
                    ) else {
                        continue;
                    };
                    if let Some(input_el) = label.next_element_sibling() {
                        if tag_name(&input_el) == "input" && input_el.has_class("footref-toggle") {
                            input_el.remove_from_parent();
                        }
                    }
                    sidenote.remove_from_parent();
                    replace_with_node(&label, &reference);

                    footnote_count += 1;
                }

                // Remove the footer that duplicates these sidenotes (Org Mode footdef list).
                for footer in qsa(element, &FOOTER) {
                    if qs(&footer, &FOOTDEF).is_some() {
                        footer.remove_from_parent();
                    }
                }

                return footnotes;
            }

            // Remove standalone sidenotes that duplicate the formal footnote list.
            for sidenote in qsa(element, &SPAN_SIDENOTE) {
                sidenote.remove_from_parent();
            }
            return footnotes;
        }

        let mut footnote_count: u64 = 1;
        for container in containers {
            let Some(content) = qs(&container, &SIDENOTE_CONTENT) else {
                continue;
            };
            let Some(clone) = self.clone_deep(&content) else {
                continue;
            };

            footnotes.insert(
                footnote_count,
                FootnoteData {
                    content: clone,
                    original_id: footnote_count.to_string(),
                    refs: vec![format!("fnref:{footnote_count}")],
                },
            );

            if let Some(reference) = self.create_footnote_reference(
                &footnote_count.to_string(),
                &format!("fnref:{footnote_count}"),
            ) {
                replace_with_node(&container, &reference);
            }

            footnote_count += 1;
        }

        footnotes
    }

    /// Sidenotes rendered in a separate column/container.
    fn collect_sidenotes_column(&mut self, element: &NodeRef<'a>) -> Footnotes<'a> {
        let mut footnotes: Footnotes<'a> = BTreeMap::new();

        let mut columns = qsa(element, &SIDENOTES_COLUMN);

        // Sidenote columns are often siblings of an ancestor
        // (e.g. <div class="wrapper"><article>…</article><aside class="sidenotes-column">)
        if columns.is_empty() {
            // Upstream uses `:scope > .sidenotes-column`, which this selector engine does not
            // support; filtering the element children by the same class is the same predicate.
            let mut ancestor = element.parent();
            for _ in 0..3 {
                let Some(a) = ancestor else { break };
                if !columns.is_empty() {
                    break;
                }
                columns = a
                    .element_children()
                    .into_iter()
                    .filter(|c| matches(c, &SIDENOTES_COLUMN))
                    .collect();
                ancestor = a.parent();
            }
        }
        if columns.is_empty() {
            return footnotes;
        }

        let mut footnote_count: u64 = 1;
        for column in columns {
            for sidenote in qsa(&column, &SIDENOTE_WITH_ID) {
                let id = dom_id(&sidenote);
                if id.is_empty() {
                    continue;
                }

                let num = qs(&sidenote, &SIDENOTE_ID_SPAN)
                    .map(|s| NON_DIGIT_RE.replace_all(&s.text(), "").to_string())
                    .unwrap_or_default();
                let footnote_number = if num.is_empty() {
                    footnote_count
                } else {
                    js_parse_int(&num).unwrap_or(0).max(0) as u64
                };

                let Some(content_div) = self.create("div") else {
                    continue;
                };
                for node in sidenote.children() {
                    if node.is_element()
                        && (node.has_class("sidenote__id")
                            || node.has_class("sidenote__label")
                            || node.has_class("sn-backref"))
                    {
                        continue;
                    }
                    content_div.append_html(node.html());
                }

                self.remove_backrefs(&content_div);

                footnotes.insert(
                    footnote_number,
                    FootnoteData {
                        content: content_div,
                        original_id: id.to_lowercase(),
                        refs: Vec::new(),
                    },
                );
                footnote_count += 1;
            }

            column.remove_from_parent();
        }

        footnotes
    }

    /// Footnotes in asides with numbered ordered lists.
    fn collect_aside_footnotes(&mut self, element: &NodeRef<'a>) -> Footnotes<'a> {
        let mut footnotes: Footnotes<'a> = BTreeMap::new();

        let ols = qsa(element, &ASIDE_OL_START);
        if ols.is_empty() {
            return footnotes;
        }

        for ol in ols {
            let Some(aside) = ol.parent() else { continue };
            let start = ol.attr("start").map(|s| s.to_string()).unwrap_or_default();
            let Some(footnote_number) = js_parse_int(&start) else {
                continue;
            };
            if footnote_number < 1 {
                continue;
            }

            let items = qsa(&ol, &LI);
            if items.is_empty() {
                continue;
            }

            let Some(content_div) = self.create("div") else {
                continue;
            };
            if items.len() == 1 {
                let Some(clone) = self.clone_deep(&items[0]) else {
                    continue;
                };
                transfer_content(&clone, &content_div);
            } else {
                for li in &items {
                    let Some(p) = self.create("p") else { continue };
                    let Some(clone) = self.clone_deep(li) else {
                        continue;
                    };
                    transfer_content(&clone, &p);
                    content_div.append_child(&p.id);
                }
            }

            footnotes.insert(
                footnote_number as u64,
                FootnoteData {
                    content: content_div,
                    original_id: footnote_number.to_string(),
                    refs: Vec::new(),
                },
            );

            aside.remove_from_parent();
        }

        footnotes
    }

    /// Hidden aside footnotes linked by `data-definition`.
    ///
    /// Pattern: `<span data-definition="id"><a href="#">*</a></span>` plus
    /// `<aside style="display:none" id="id">content</aside>`.
    fn collect_hidden_aside_footnotes(&mut self, element: &NodeRef<'a>) -> Footnotes<'a> {
        let mut footnotes: Footnotes<'a> = BTreeMap::new();

        let refs = qsa(element, &SPAN_DATA_DEFINITION);
        if refs.is_empty() {
            return footnotes;
        }

        let mut aside_map: HashMap<String, NodeRef<'a>> = HashMap::new();
        for aside in qsa(element, &ASIDE_WITH_ID) {
            aside_map.insert(dom_id(&aside), aside);
        }

        let mut footnote_count: u64 = 1;

        for reference in refs {
            let def_id = reference
                .attr("data-definition")
                .map(|v| v.to_string())
                .unwrap_or_default();
            if def_id.is_empty() {
                continue;
            }

            let Some(aside) = aside_map.get(&def_id).copied() else {
                continue;
            };

            let Some(content_div) = self.create("div") else {
                continue;
            };
            // Two refs sharing one definition leave the second with an empty body: the aside was
            // already emptied and detached by the first. Upstream behaves the same way.
            transfer_content(&aside, &content_div);
            aside.remove_from_parent();

            let footnote_number = footnote_count.to_string();
            let ref_id = format!("fnref:{footnote_number}");
            footnotes.insert(
                footnote_count,
                FootnoteData {
                    content: content_div,
                    original_id: def_id.to_lowercase(),
                    refs: vec![ref_id.clone()],
                },
            );

            if let Some(node) = self.create_footnote_reference(&footnote_number, &ref_id) {
                replace_with_node(&reference, &node);
            }
            footnote_count += 1;
        }

        footnotes
    }

    // -- the main pass ---------------------------------------------------------------------------

    /// True for an element that sits inside already-standardized footnote markup, or inside
    /// something queued for removal.
    fn is_inside_footnotes(&self, el: &NodeRef<'a>) -> bool {
        if closest_m(el, &ID_STARTS_FNREF_COLON).is_some() {
            return true;
        }
        if closest_m(el, &FOOTNOTES_CONTAINER).is_some() {
            return true;
        }
        self.pending_removals.iter().any(|g| contains(g, el))
    }

    /// Attach a reference to `key`'s footnote and swap the marker element for it.
    fn assign_ref(&self, footnotes: &mut Footnotes<'a>, key: u64, el: &NodeRef<'a>) {
        let number = key.to_string();
        let Some(data) = footnotes.get_mut(&key) else {
            return;
        };
        let ref_id = make_ref_id(&number, data.refs.len());
        data.refs.push(ref_id.clone());
        let container = self.find_outer_footnote_container(el);
        if let Some(reference) = self.create_footnote_reference(&number, &ref_id) {
            self.replace_container_preserving_text(&container, &reference);
        }
    }

    /// The port of the class's own `standardizeFootnotes` (lines 1217-1382).
    fn run(&mut self, element: &NodeRef<'a>) {
        let sidenotes = self.collect_inline_sidenotes(element);
        let mut footnotes = self.collect_hidden_aside_footnotes(element);
        let collected = self.collect_footnotes(element);
        merge_footnotes(&mut footnotes, collected);
        let column = self.collect_sidenotes_column(element);
        merge_footnotes(&mut footnotes, column);
        let asides = self.collect_aside_footnotes(element);
        merge_footnotes(&mut footnotes, asides);

        let footnote_inline_references = qsa_list(element, &FOOTNOTE_INLINE_REFS);
        // Insertion-ordered, like the JS Map it stands in for; keyed by container identity.
        let mut sup_groups: Vec<(NodeRef<'a>, Vec<(u64, String)>)> = Vec::new();

        // Built by walking the collection in ascending key order, so on a duplicate originalId
        // the highest-numbered footnote wins -- the same as JS Map.set overwriting.
        let mut footnotes_by_original_id: HashMap<String, u64> = HashMap::new();
        for (num, data) in footnotes.iter() {
            footnotes_by_original_id.insert(data.original_id.to_lowercase(), *num);
        }

        for el in footnote_inline_references {
            if el.parent().is_none() {
                continue;
            }
            if js_trim(&el.text()).is_empty() {
                continue;
            }

            // Arxiv -- multi-citation groups (e.g. [35, 2, 5]) are handled specially because
            // one element can expand into several refs.
            if matches(&el, &CITE_LTX_CITE) {
                let mut refs: Vec<NodeRef<'a>> = Vec::new();
                for link in qsa(&el, &ANY_A) {
                    let href = link.attr("href").map(|h| h.to_string()).unwrap_or_default();
                    if href.is_empty() {
                        continue;
                    }
                    let last = href.rsplit('/').next().unwrap_or("");
                    let Some(caps) = BIB_BIB_RE.captures(last) else {
                        continue;
                    };
                    let Some(key) = footnotes_by_original_id
                        .get(&caps[1].to_lowercase())
                        .copied()
                    else {
                        continue;
                    };
                    let number = key.to_string();
                    let Some(data) = footnotes.get_mut(&key) else {
                        continue;
                    };
                    let ref_id = make_ref_id(&number, data.refs.len());
                    data.refs.push(ref_id.clone());
                    if let Some(node) = self.create_footnote_reference(&number, &ref_id) {
                        refs.push(node);
                    }
                }
                if !refs.is_empty() {
                    let container = self.find_outer_footnote_container(&el);
                    let mut fragment: Vec<NodeRef<'a>> = Vec::new();
                    for (i, reference) in refs.iter().enumerate() {
                        if i > 0 {
                            if let Some(space) = self.create_text(" ") {
                                fragment.push(space);
                            }
                        }
                        fragment.push(*reference);
                    }
                    replace_with_nodes(&container, &fragment);
                }
                continue;
            }

            let mut footnote_id = String::new();
            for (matcher, extract) in INLINE_REF_EXTRACTORS.iter() {
                if el.is_match(matcher) {
                    footnote_id = (*extract)(&el);
                    break;
                }
            }
            if footnote_id.is_empty() {
                // Fallback: use the href fragment when no selector matched.
                if let Some(href) = el.attr("href") {
                    if !href.is_empty() {
                        footnote_id = href.strip_prefix('#').unwrap_or(&href).to_lowercase();
                    }
                }
            }

            if footnote_id.is_empty() {
                continue;
            }
            let Some(key) = footnotes_by_original_id
                .get(&footnote_id.to_lowercase())
                .copied()
            else {
                continue;
            };

            let container = self.find_outer_footnote_container(&el);
            let is_sup = tag_name(&container) == "sup";

            // Dedupe: when an outer sup and its inner anchor both match the same footnote,
            // keep only the first reference.
            let group_idx = sup_groups.iter().position(|(c, _)| c.id == container.id);
            if is_sup {
                if let Some(idx) = group_idx {
                    if sup_groups[idx].1.iter().any(|(n, _)| *n == key) {
                        continue;
                    }
                }
            }

            let number = key.to_string();
            let Some(data) = footnotes.get_mut(&key) else {
                continue;
            };
            let ref_id = make_ref_id(&number, data.refs.len());
            data.refs.push(ref_id.clone());

            if is_sup {
                match group_idx {
                    Some(idx) => sup_groups[idx].1.push((key, ref_id)),
                    None => sup_groups.push((container, vec![(key, ref_id)])),
                }
            } else if let Some(reference) = self.create_footnote_reference(&number, &ref_id) {
                self.replace_container_preserving_text(&container, &reference);
            }
        }

        // Fallback: match remaining unmatched footnotes.
        let unmatched: Vec<u64> = footnotes
            .iter()
            .filter(|(_, d)| d.refs.is_empty())
            .map(|(k, _)| *k)
            .collect();

        if !unmatched.is_empty() {
            let mut footnote_id_map: HashMap<String, u64> = HashMap::new();
            let mut footnote_num_map: HashMap<String, u64> = HashMap::new();
            for key in &unmatched {
                // Note: keyed by the raw originalId, *not* lowercased -- unlike the map above.
                footnote_id_map.insert(footnotes[key].original_id.clone(), *key);
                footnote_num_map.insert(key.to_string(), *key);
            }

            // Pass 1: Match by fragment link.
            for link in qsa(element, &A_HREF_HASH) {
                if link.parent().is_none() || self.is_inside_footnotes(&link) {
                    continue;
                }
                let fragment = get_href_fragment(Some(&link));
                if fragment.is_empty() {
                    continue;
                }
                let Some(key) = footnote_id_map.get(&fragment).copied() else {
                    continue;
                };
                if !FOOTNOTE_MARKER_RE.is_match(js_trim(&link.text())) {
                    continue;
                }
                self.assign_ref(&mut footnotes, key, &link);
            }

            // Pass 2: Match sup/span elements with numeric text.
            let has_unmatched = footnotes.values().any(|d| d.refs.is_empty());
            if has_unmatched {
                for el in qsa(element, &SUP_OR_SPAN_FOOTNOTE_REF) {
                    if el.parent().is_none()
                        || dom_id(&el).starts_with("fnref:")
                        || closest_m(&el, &FOOTNOTES_CONTAINER).is_some()
                    {
                        continue;
                    }
                    let text = js_trim(&el.text()).to_string();
                    let Some(caps) = FOOTNOTE_MARKER_RE.captures(&text) else {
                        continue;
                    };
                    let marker = caps[1].to_string();
                    let Some(key) = footnote_num_map
                        .get(&marker)
                        .or_else(|| footnote_id_map.get(&marker))
                        .copied()
                    else {
                        continue;
                    };
                    if footnotes.get(&key).is_none_or(|d| !d.refs.is_empty()) {
                        continue;
                    }
                    self.assign_ref(&mut footnotes, key, &el);
                }
            }
        }

        for (container, refs) in &sup_groups {
            let mut fragment: Vec<NodeRef<'a>> = Vec::new();
            for (key, ref_id) in refs {
                if let Some(node) = self.create_footnote_reference(&key.to_string(), ref_id) {
                    fragment.push(node);
                }
            }
            replace_with_nodes(container, &fragment);
        }

        let Some(new_list) = self.create_html(r#"<div id="footnotes"></div>"#) else {
            return;
        };
        let Some(ordered_list) = self.create("ol") else {
            return;
        };

        // `{...sidenotes, ...footnotes}`: the union, with `footnotes` winning a key collision,
        // walked in ascending numeric order.
        let mut all_footnotes = sidenotes;
        for (num, data) in footnotes {
            all_footnotes.insert(num, data);
        }

        for (number, data) in &all_footnotes {
            if let Some(item) = self.create_footnote_item(*number as i64, &data.content, &data.refs)
            {
                ordered_list.append_child(&item.id);
            }
        }

        // Only now are the source lists removed: the items above may have *moved* live nodes out
        // of them (the Substack branch keeps an uncloned content element), so removing earlier
        // would take the footnote bodies with them.
        for list in qsa_list(element, &FOOTNOTE_LISTS) {
            list.remove_from_parent();
        }
        for el in &self.pending_removals {
            if el.parent().is_some() {
                el.remove_from_parent();
            }
        }

        remove_orphaned_dividers(element);

        if !ordered_list.element_children().is_empty() {
            new_list.append_child(&ordered_list.id);
            element.append_child(&new_list.id);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Free helpers that upstream keeps as private methods
// ---------------------------------------------------------------------------------------------

/// Drop leading whitespace from `parent`'s first child when that child is a text node.
fn trim_leading_whitespace(parent: &NodeRef<'_>) {
    if let Some(first) = parent.first_child() {
        if first.is_text() {
            let text = first.text();
            let trimmed = LEADING_WS_RE.replace(&text, "");
            first.set_text(&*trimmed);
        }
    }
}

/// True for `<b>`/`<strong>` whose only leading child is a `<sup>`.
fn is_bold_wrapped_sup(el: &NodeRef<'_>) -> bool {
    let tag = tag_name(el);
    if tag != "b" && tag != "strong" {
        return false;
    }
    // `el.firstChild === el.firstElementChild` -- the first child node must itself be the
    // element, so a leading text node disqualifies the wrapper.
    let (Some(first_child), Some(first_element)) =
        (el.first_child(), el.element_children().first().copied())
    else {
        return false;
    };
    first_child.id == first_element.id && tag_name(&first_element) == "sup"
}

/// Child nodes grouped into runs delimited by `<br>`.
///
/// Consecutive breaks yield no empty runs, so `<br><br>` reads as a single separator.
fn split_on_breaks<'a>(block: &NodeRef<'a>) -> Vec<Vec<NodeRef<'a>>> {
    let mut segments: Vec<Vec<NodeRef<'a>>> = Vec::new();
    let mut current: Vec<NodeRef<'a>> = Vec::new();
    for node in block.children() {
        if node.is_element() && tag_name(&node) == "br" {
            if !current.is_empty() {
                segments.push(std::mem::take(&mut current));
            }
        } else {
            current.push(node);
        }
    }
    if !current.is_empty() {
        segments.push(current);
    }
    segments
}

/// The anchor a segment opens with, ignoring leading whitespace.
///
/// `None` if the segment starts with text or any other element. Comments are neither, and are
/// skipped -- upstream's `if (!isElement(node)) continue` does the same.
fn leading_anchor<'a>(nodes: &[NodeRef<'a>]) -> Option<NodeRef<'a>> {
    for node in nodes {
        if node.is_text() {
            if !js_trim(&node.text()).is_empty() {
                return None;
            }
            continue;
        }
        if !node.is_element() {
            continue;
        }
        if tag_name(node) != "a" {
            return None;
        }
        let has_name = node.has_attr("name");
        let has_id = !dom_id(node).is_empty();
        return if has_name || has_id {
            Some(*node)
        } else {
            None
        };
    }
    None
}

// ---------------------------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------------------------

/// Rewrite every footnote dialect in `element` into defuddle's standard shape.
///
/// Inline markers become `<sup id="fnref:N"><a href="#fn:N">N</a></sup>` and the definitions are
/// re-emitted as a single trailing `<div id="footnotes"><ol>…</ol></div>`, with a `↩` backlink
/// per reference. The original definition lists, the containers the heuristics attributed to
/// them, and any dividers orphaned by their removal are deleted.
///
/// Upstream bails when `element.ownerDocument` is falsy; every `dom_query` node belongs to a
/// tree, so the equivalent guard here is the scratch host failing to materialise.
///
/// Args:
///     element: the content root. Mutated in place.
pub fn standardize_footnotes(element: &NodeRef<'_>) {
    let Some(mut handler) = FootnoteHandler::new(element) else {
        return;
    };
    handler.run(element);
}

/// Move footnote sections that live outside the content element into it.
///
/// Port of `Defuddle.adoptExternalFootnotes` (`defuddle.ts:1365-1381`). Sites routinely park the
/// "Footnotes" block in a sibling wrapper of the article it belongs to, where content selection
/// never reaches it; without this the definitions are simply lost, and the inline `<sup>` markers
/// they belong to are left dangling. Must run before [`standardize_footnotes`], which is what
/// then recognises the adopted section like any in-tree one.
///
/// Both the class/id substring and the heading text have to look like footnotes, so a stray
/// `<div class="footnote-cta">` elsewhere on the page is not dragged in.
///
/// Args:
///     main_content: the content root. Adopted sections are appended to it.
///     doc: the document `main_content` belongs to; searched from `<body>` down.
pub fn adopt_external_footnotes<'a>(main_content: &NodeRef<'a>, doc: &'a dom_query::Document) {
    let Some(body) = doc.body() else {
        return;
    };
    if main_content.id == body.id {
        return;
    }

    // `qsa` snapshots, as `querySelectorAll` does, so moving a match does not disturb the walk.
    // The containment test stays live, which is what skips a nested section already dragged in
    // as part of an earlier one.
    for el in qsa(&body, &DIV_SECTION_ASIDE) {
        let class_attr = class_name(&el);
        let id = dom_id(&el);
        if !class_attr.to_lowercase().contains("footnote")
            && !id.to_lowercase().contains("footnote")
        {
            continue;
        }

        if contains(main_content, &el) || contains(&el, main_content) {
            continue;
        }

        let Some(heading) = qs(&el, &HEADINGS) else {
            continue;
        };
        if !FOOTNOTE_SECTION_RE.is_match(js_trim(&heading.text())) {
            continue;
        }

        main_content.append_child(&el.id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dom::unsupported;
    use dom_query::Document;

    /// Run the pass over `#c` and return the serialized document.
    fn run(html: &str) -> String {
        let doc = Document::from(html);
        let root = doc.select("#c").nodes()[0];
        standardize_footnotes(&root);
        doc.html().to_string()
    }

    #[test]
    fn every_ported_selector_compiles() {
        // A selector this engine cannot parse is a silent porting gap: the branch it guards
        // simply never fires, and the output looks like a footnote dialect we never supported.
        let mut all: Vec<&str> = INLINE_REF_SELECTORS.to_vec();
        all.extend([
            "div.footnotes-footer",
            "div.footnote-footer",
            "div.footnote-definition",
            "div.footnote-definitions",
            "sup.footnote-definition-label",
            "sup[id]",
            ".footnote-body",
            "ol.easy-footnotes-wrapper",
            "li.easy-footnote-single",
            r#"span[id^="easy-footnote-bottom-"]"#,
            "a.easy-footnote-to-top",
            "span.easy-footnote-margin-adjust",
            "div.footnotes-segment",
            "h5.footnote-body-heading",
            "a[id]",
            r#"div.footnote[data-component-name="FootnoteToDOM"]"#,
            "a.footnote-number",
            ".footnote-content",
            r#"li, div[role="listitem"]"#,
            r#"p[data-type="footnote"][id]"#,
            r##"a[href*="#"]"##,
            r##"a[href^="#"]"##,
            "div, section, aside, footer, ol, ul",
            "li, p, div",
            "a[id], a[name]",
            "a[name]",
            r##"a[href*="#_ftnref"]"##,
            r#"a[href*="_ftnref"]"#,
            r#"p[id^="ftnt"]"#,
            r##"a[href*="#ftnt_ref"]"##,
            "p.footnote",
            "div, section, aside",
            "h1, h2, h3, h4, h5, h6",
            "p:last-of-type",
            "cite.ltx_cite",
            "span.footnote-container, span.sidenote-container, span.inline-footnote",
            "label.footref",
            "span.footnote, span.sidenote, span.footnoteContent",
            ".footdef",
            "span.sidenote",
            ".sidenotes-column",
            ".sidenote[id]",
            ".sidenote__id",
            "aside > ol[start]",
            "span[data-definition]",
            "aside[id]",
            "sup, span.footnote-ref",
            r#"[id^="fnref:"]"#,
            r#"a[id^="footnoteref-"]"#,
        ]);
        assert!(unsupported(all).is_empty());
    }

    #[test]
    fn standardizes_a_markdown_style_footnote_list() {
        let html = run(
            r##"<div id="c"><p>Body<sup id="fnref:1"><a href="#fn:1">1</a></sup> and
                more<sup id="fnref:2"><a href="#fn:2">2</a></sup>.</p>
                <div class="footnotes"><ol><li id="fn:1">First note.</li>
                <li id="fn:2">Second note.</li></ol></div></div>"##,
        );
        assert!(html.contains(r#"<div id="footnotes">"#), "{html}");
        assert!(
            html.contains(r#"<li class="footnote" id="fn:1">"#),
            "{html}"
        );
        assert!(html.contains("First note."), "{html}");
        assert!(html.contains("Second note."), "{html}");
        assert!(
            html.contains(
                r##"<a href="#fnref:1" title="return to article" class="footnote-backref">↩</a>"##
            ),
            "backlink must point at the surviving marker: {html}"
        );
        // The *list* is what the selector table names, so the `<ol>` and its items go and the
        // wrapping `div.footnotes` is left behind empty. Upstream does exactly this.
        assert!(
            !html.contains(r#"<li id="fn:1">"#),
            "the source list must be removed: {html}"
        );
    }

    #[test]
    fn a_repeated_marker_gets_a_numbered_backref() {
        let html = run(
            r##"<div id="c"><p>a<sup id="fnref:1"><a href="#fn:1">1</a></sup>
                b<sup id="x"><a href="#fn:1">1</a></sup></p>
                <div class="footnotes"><ol><li id="fn:1">Note.</li></ol></div></div>"##,
        );
        // Only ONE backref, not two. `fnref:1-K` ids are minted for *repeat references that
        // upstream registers*, and the second <sup> here carries id="x" rather than a fnref id,
        // so it never enters the register. Verified by running this exact markup through
        // upstream defuddle: it emits `#fnref:1` and never `#fnref:1-2`.
        assert!(html.contains("#fnref:1\""), "{html}");
        assert!(
            !html.contains("#fnref:1-2\""),
            "no second backref is registered: {html}"
        );
    }

    #[test]
    fn wikipedia_cite_notes_are_matched_by_the_last_child_anchor() {
        let html = run(r##"<div id="c"><p>Claim<sup class="reference">
                <a href="#cite_note-Smith-4">[4]</a></sup></p>
                <ol class="references"><li id="cite_note-Smith-4">
                <a href="#cite_ref-Smith_4-0">^</a> Smith 2019.</li></ol></div>"##);
        assert!(html.contains("Smith 2019."), "{html}");
        assert!(html.contains(r#"<div id="footnotes">"#), "{html}");
        // The `^` backlink is a backref and must not survive into the footnote body.
        assert!(!html.contains(">^<"), "backref must be stripped: {html}");
    }

    #[test]
    fn a_bare_href_with_no_hash_is_its_own_fragment() {
        // getHrefFragment splits on '#' and pops, so a href without one returns the whole
        // string. A port that read "the text after #, or empty" would drop this O'Reilly case.
        let doc = Document::from(
            r##"<div><a id="a" href="ch02.html">x</a>
                <a id="b" href="ch02.html#Ch02FN3">y</a>
                <a id="c" href="a#b#last">z</a></div>"##,
        );
        let nodes = doc.select("#a, #b, #c");
        let (a, b, c) = (nodes.nodes()[0], nodes.nodes()[1], nodes.nodes()[2]);
        assert_eq!(get_href_fragment(Some(&a)), "ch02.html");
        assert_eq!(get_href_fragment(Some(&b)), "ch02fn3");
        // `split('#').pop()` -- the part after the LAST hash, not the first.
        assert_eq!(get_href_fragment(Some(&c)), "last");
        assert_eq!(get_href_fragment(None), "");
    }

    #[test]
    fn a_marker_padded_with_nel_is_not_a_footnote_number() {
        // U+0085 is whitespace to Rust's trim and not to JavaScript's. parseFootnoteNum compares
        // the trimmed marker against String(n) for exact equality, so a naive `str::trim()` port
        // accepts this paragraph as footnote 1 and upstream does not.
        let html =
            run("<div id=\"c\"><p class=\"footnote\"><sup>1\u{85}</sup>Not a footnote.</p></div>");
        assert!(
            !html.contains(r#"id="footnotes""#),
            "NEL must not be trimmed: {html}"
        );

        // The same markup with an ordinary space *is* one, which pins the test to the trim
        // difference rather than to p.footnote detection being broken outright.
        let ok = run(r#"<div id="c"><p class="footnote"><sup>1 </sup>A footnote.</p></div>"#);
        assert!(ok.contains(r#"id="footnotes""#), "{ok}");
        assert!(ok.contains("A footnote."), "{ok}");
    }

    #[test]
    fn non_ascii_digits_are_not_footnote_markers() {
        // Rust's `\d` is every Unicode decimal digit; JavaScript's is [0-9]. Spelling the ported
        // patterns with `\d` would make an Arabic-Indic "١" a valid marker.
        assert!(FOOTNOTE_MARKER_RE.is_match("[12]"));
        assert!(FOOTNOTE_MARKER_RE.is_match("(3)"));
        assert!(!FOOTNOTE_MARKER_RE.is_match("\u{0661}"));
        assert!(!FOOTNOTE_MARKER_RE.is_match("12345"));
    }

    #[test]
    fn section_heading_regex_tolerates_internal_space_and_case() {
        assert!(FOOTNOTE_SECTION_RE.is_match("Footnotes"));
        assert!(FOOTNOTE_SECTION_RE.is_match("FOOT NOTES"));
        assert!(FOOTNOTE_SECTION_RE.is_match("End note"));
        assert!(FOOTNOTE_SECTION_RE.is_match("references"));
        assert!(!FOOTNOTE_SECTION_RE.is_match("Further reading"));
    }

    #[test]
    fn a_labeled_section_with_a_single_numbered_paragraph_is_detected() {
        // No cross-validation and no minimum count: the heading carries the signal on its own.
        let html = run(r#"<div id="c"><p>Body text.</p>
               <div class="post__footnotes"><h3>Footnotes</h3>
               <p><sup>1</sup> The only note.</p></div></div>"#);
        assert!(html.contains("The only note."), "{html}");
        assert!(html.contains(r#"<div id="footnotes">"#), "{html}");
        assert!(!html.contains("<h3>Footnotes</h3>"), "{html}");
    }

    #[test]
    fn loose_trailing_paragraphs_need_two_cross_validated_markers() {
        let with_markers = run(r#"<div id="c"><p>One<sup>1</sup> and two<sup>2</sup>.</p>
               <p><sup>1</sup> First.</p><p><sup>2</sup> Second.</p></div>"#);
        assert!(with_markers.contains("First."), "{with_markers}");
        assert!(
            with_markers.contains(r#"<div id="footnotes">"#),
            "{with_markers}"
        );

        // One inline marker is not enough: crossValidate wants two distinct numbers.
        let one_marker = run(r#"<div id="c"><p>One<sup>1</sup> only.</p>
               <p><sup>1</sup> First.</p><p><sup>2</sup> Second.</p></div>"#);
        assert!(
            !one_marker.contains(r#"id="footnotes""#),
            "single marker must not validate: {one_marker}"
        );
    }

    #[test]
    fn backrefs_are_stripped_with_their_wrapping_sup() {
        let html = run(
            r##"<div id="c"><p>x<sup id="fnref:1"><a href="#fn:1">1</a></sup></p>
                <div class="footnotes"><ol><li id="fn:1">Note text.
                <sup><a href="#fnref:1" class="footnote-backref">↩</a></sup>
                </li></ol></div></div>"##,
        );
        assert!(html.contains("Note text."), "{html}");
        // Exactly one backref survives: the one this pass writes, not the source's.
        assert_eq!(
            html.matches("footnote-backref").count(),
            1,
            "source backref and its <sup> must go: {html}"
        );
    }

    #[test]
    fn an_empty_document_is_left_alone() {
        let html = run(r#"<div id="c"><p>Nothing to see.</p></div>"#);
        assert!(
            !html.contains("footnotes"),
            "no container when nothing was collected: {html}"
        );
        assert!(html.contains("Nothing to see."));
    }

    #[test]
    fn scratch_host_never_leaks_into_the_document() {
        // Every "detached" node is parsed into a scratch host inside the tree and immediately
        // detached. A port that forgot the detach would leave stray <div>s in the output and,
        // worse, let later querySelectorAll calls see half-built footnote bodies.
        let doc = Document::from(r#"<body><div id="c"><p>Body only.</p></div></body>"#);
        let root = doc.select("#c").nodes()[0];
        let before = doc.select("div").nodes().len();
        standardize_footnotes(&root);
        assert_eq!(doc.select("div").nodes().len(), before);
    }

    #[test]
    fn definitions_are_numbered_by_document_order_not_by_id() {
        // Keys come from `state.count`, so the <ol> follows the order the list was walked in.
        let html = run(
            r##"<div id="c"><p>a<sup id="fnref:b"><a href="#fn:b">1</a></sup>
                b<sup id="fnref:a"><a href="#fn:a">2</a></sup></p>
                <div class="footnotes"><ol><li id="fn:b">Bee.</li>
                <li id="fn:a">Ay.</li></ol></div></div>"##,
        );
        let bee = html.find("Bee.").expect("bee");
        let ay = html.find("Ay.").expect("ay");
        assert!(bee < ay, "list order must follow the source list: {html}");
        assert!(
            html.contains(r#"<li class="footnote" id="fn:1">"#),
            "{html}"
        );
        assert!(
            html.contains(r#"<li class="footnote" id="fn:2">"#),
            "{html}"
        );
    }

    /// Adopt a sibling-wrapper footnote section, then standardize it as if it had been in-tree.
    fn run_adopted(html: &str) -> String {
        let doc = Document::from(html);
        let root = doc.select("#c").nodes()[0];
        adopt_external_footnotes(&root, &doc);
        standardize_footnotes(&root);
        root.html().to_string()
    }

    #[test]
    fn a_footnote_section_outside_the_content_root_is_pulled_in() {
        let html = run_adopted(
            r##"<article id="c"><p>Claim.<sup>1</sup></p></article>
                <div class="page-wrapper"><div class="Post__hash__footnotes">
                <h4>Footnotes</h4><p><sup>1</sup> The evidence.</p></div></div>"##,
        );
        assert!(html.contains("The evidence."), "{html}");
        assert!(html.contains(r#"id="fn:1""#), "{html}");
    }

    #[test]
    fn an_external_section_needs_both_a_footnote_class_and_a_footnote_heading() {
        // Either signal alone is too weak: pages carry "footnote-cta" promos and plain
        // "Notes" asides that are ordinary content.
        let wrong_heading = run_adopted(
            r##"<article id="c"><p>Claim.</p></article>
                <div class="footnotes"><h4>Related reading</h4><p>Elsewhere.</p></div>"##,
        );
        assert!(!wrong_heading.contains("Elsewhere."), "{wrong_heading}");

        let wrong_class = run_adopted(
            r##"<article id="c"><p>Claim.</p></article>
                <div class="promo"><h4>Footnotes</h4><p>Elsewhere.</p></div>"##,
        );
        assert!(!wrong_class.contains("Elsewhere."), "{wrong_class}");
    }

    #[test]
    fn a_section_already_inside_the_content_root_is_not_moved() {
        let doc = Document::from(
            r##"<article id="c"><p>Claim.</p>
                <div class="footnotes"><h4>Footnotes</h4><p><sup>1</sup> In tree.</p></div>
                </article>"##,
        );
        let root = doc.select("#c").nodes()[0];
        let before = root.html().to_string();
        adopt_external_footnotes(&root, &doc);
        assert_eq!(root.html().to_string(), before);
    }

    #[test]
    fn nothing_is_adopted_when_the_content_root_is_body_itself() {
        // Upstream bails outright: every candidate is already a descendant, so the walk would
        // only ever re-append sections to the end of the body and reorder the page.
        let doc = Document::from(
            r##"<body><p>Claim.</p>
                <div class="footnotes"><h4>Footnotes</h4><p><sup>1</sup> Note.</p></div>
                <p>Tail.</p></body>"##,
        );
        let body = doc.body().expect("body");
        let before = body.html().to_string();
        adopt_external_footnotes(&body, &doc);
        assert_eq!(body.html().to_string(), before);
    }
}
