//! Port of `src/removals/content-patterns.ts` -- `removeByContentPattern` (lines 343-1300).
//!
//! One 958-line function: twenty-three independent heuristics run in a fixed order over the
//! main-content element. The order is load-bearing throughout -- several passes read a text
//! snapshot taken partway down, several `break` after their first hit, and several depend on an
//! earlier pass having already deleted the wrapper they would otherwise walk up into. It is
//! therefore transcribed straight through rather than decomposed.
//!
//! Three seams between the browser DOM and `dom_query` recur and are solved once, at the top of
//! this file rather than at every call site:
//!
//! * **Offsets are UTF-16.** Every `contentText.indexOf(...)` here is compared against an
//!   absolute threshold (200, 300, 500) or against `contentText.length`. JavaScript counts UTF-16
//!   code units and Rust counts bytes, so on any page with non-ASCII prose a byte offset would
//!   cross those thresholds at a different point in the document. [`index_of`] and [`utf16_len`]
//!   keep the arithmetic in JavaScript's units.
//! * **Whitespace is JavaScript's.** `String.prototype.trim` strips U+FEFF and does *not* strip
//!   U+0085 (NEL); `str::trim` does the opposite. Trimmed text is compared for equality
//!   (`walkUpToWrapper`), tested for emptiness, and looked up in the content snapshot, so the
//!   difference changes removals. See [`js_trim`].
//! * **`new URL()` has no Rust equivalent here.** The crate has no `url` dependency, and only
//!   `pathname` and `hostname` are ever read. [`Url`] is the subset of RFC 3986 that answers
//!   those two questions; see its docs for what it does not do.
//!
//! The `debug`/`debugRemovals` parameters are dropped: every use is a `debugRemovals.push(...)`
//! guarded by `debug`, which is pure instrumentation and changes no removal.

use dom_query::{Matcher, NodeId, NodeRef, Selection};
use regex::Regex;
use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

use super::helpers::{
    find_content_start, has_following_prose, is_above_content_start, is_breadcrumb_list,
    is_newsletter_element, is_or_contains_heading, preceding_prose_words, remove_hero_header,
    remove_thin_preceding_section, remove_trailing_siblings, remove_trailing_with_cascade,
    trimmed_text_within, walk_up_isolated, walk_up_to_wrapper, AUTHOR_CONTACT_LABEL_PATTERN,
    BOILERPLATE_PATTERNS, BYLINE_STRIP_PATTERNS, BYLINE_UPPERCASE_PATTERN, CONTENT_DATE_PATTERN,
    CONTENT_READ_TIME_PATTERN, CTA_HEADING_PATTERN, EMAIL_PATTERN, METADATA_LABEL_PATTERN,
    METADATA_STRIP_BASE, PHONE_PATTERN, PINNED_LABEL_PATTERN, READ_TIME_STRIP_PATTERNS,
    RELATED_HEADING_PATTERN, RELATED_INTRO_PATTERN, RELATIVE_TIME_PATTERN, SHARE_AUTHOR_LABEL,
    SOCIAL_COUNTER_PATTERN, STARTS_WITH_BY_PATTERN, TIMEZONE_WIDGET_PATTERN,
};
use crate::constants::CONTENT_ELEMENT_SELECTOR;
use crate::dom::{closest_match, compile, count_words, tag_name};

// ---------------------------------------------------------------------------------------------
// Compiled selectors
//
// Every selector below is a literal from upstream, so `compile` cannot fail; `expect` documents
// that rather than hiding a real porting gap behind an `if let`. They are compiled once per
// process because `removeByContentPattern` runs them inside loops over every element.
// ---------------------------------------------------------------------------------------------

fn matcher(selector: &str) -> Matcher {
    compile(selector).expect("literal selector from upstream")
}

const LISTS_TAGS: &[&str] = &["ul", "ol"];
static LISTS: LazyLock<Matcher> = LazyLock::new(|| matcher(&LISTS_TAGS.join(", ")));
const LISTS_AND_DL_TAGS: &[&str] = &["ul", "ol", "dl"];
const UL_TAGS: &[&str] = &["ul"];
static H1: LazyLock<Matcher> = LazyLock::new(|| matcher("h1"));
static H1_H2_H3: LazyLock<Matcher> = LazyLock::new(|| matcher("h1, h2, h3"));
const H2_TO_H6_TAGS: &[&str] = &["h2", "h3", "h4", "h5", "h6"];
static H2_H3_H4: LazyLock<Matcher> = LazyLock::new(|| matcher("h2, h3, h4"));
const P_TAGS: &[&str] = &["p"];
static P: LazyLock<Matcher> = LazyLock::new(|| matcher(&P_TAGS.join(", ")));
static P_AND_HEADINGS: LazyLock<Matcher> = LazyLock::new(|| matcher("p, h1, h2, h3, h4, h5, h6"));
static A_HREF: LazyLock<Matcher> = LazyLock::new(|| matcher("a[href]"));
static MAILTO: LazyLock<Matcher> = LazyLock::new(|| matcher(r#"a[href^="mailto:"]"#));
const DIV_TAGS: &[&str] = &["div"];
static DIV: LazyLock<Matcher> = LazyLock::new(|| matcher(&DIV_TAGS.join(", ")));
static IMG: LazyLock<Matcher> = LazyLock::new(|| matcher("img"));
static IMG_PICTURE: LazyLock<Matcher> = LazyLock::new(|| matcher("img, picture"));
static IMG_PICTURE_VIDEO: LazyLock<Matcher> = LazyLock::new(|| matcher("img, picture, video"));
const AUDIO_VIDEO_TAGS: &[&str] = &["audio", "video"];
static SOURCE: LazyLock<Matcher> = LazyLock::new(|| matcher("source"));
static SVG: LazyLock<Matcher> = LazyLock::new(|| matcher("svg"));
const TIME_TAGS: &[&str] = &["time"];
static FOOTNOTES: LazyLock<Matcher> = LazyLock::new(|| matcher("#footnotes"));
static PRE_OR_CODE: LazyLock<Matcher> = LazyLock::new(|| matcher("pre, code"));
static BLOCK_CHILDREN: LazyLock<Matcher> = LazyLock::new(|| matcher("p, div, section, article"));
const CANDIDATES_TAGS: &[&str] = &["p", "span", "div", "time"];
const BOILERPLATE_HOSTS_TAGS: &[&str] = &["p", "div", "span", "section"];
const DIV_UL_OL_TAGS: &[&str] = &["div", "ul", "ol"];
const DIV_SECTION_ASIDE_TAGS: &[&str] = &["div", "section", "aside"];
const DIV_SECTION_TAGS: &[&str] = &["div", "section"];
static LABEL_HOSTS: LazyLock<Matcher> = LazyLock::new(|| matcher("div, span, p, dt, dd, li"));
const P_SPAN_DIV_TAGS: &[&str] = &["p", "span", "div"];
const A_P_DIV_SPAN_TAGS: &[&str] = &["a", "p", "div", "span"];
static CONTENT_ELEMENT: LazyLock<Matcher> = LazyLock::new(|| matcher(CONTENT_ELEMENT_SELECTOR));
// helpers already compiles this one; re-deriving it here would duplicate the selector text and
// let the two drift apart.
use super::helpers::CONTENT_ELEMENT_NO_IMG;

// ---------------------------------------------------------------------------------------------
// Regexes declared inside the ported function (everything at module scope upstream lives in
// `helpers`). JavaScript's `\s` is spelled out because it is not Rust's: it includes U+FEFF and
// excludes U+0085, and `regex`'s `\s` is the reverse.
// ---------------------------------------------------------------------------------------------

/// JavaScript's `\s` as a regex character class body.
const JS_SPACE: &str = concat!(
    r"\t\n\x{b}\x{c}\r \x{a0}\x{1680}\x{2000}-\x{200a}",
    r"\x{2028}\x{2029}\x{202f}\x{205f}\x{3000}\x{feff}"
);

/// A run of JavaScript whitespace -- upstream's `/\s+/`.
static WS_RUN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(&format!("[{JS_SPACE}]+")).expect("valid class"));

/// Sentence-ending punctuation followed by whitespace -- upstream's `/[.!?]\s/`.
static SENTENCE_BREAK: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(&format!(r"[.!?][{JS_SPACE}]")).expect("valid class"));

/// Any sentence-ending punctuation -- upstream's `/[.!?]/`.
static SENTENCE_PUNCT: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[.!?]").unwrap());

/// Trailing sentence-ending punctuation -- upstream's `/[.!?]$/`.
///
/// `$` is end-of-haystack in both languages without the multiline flag, so this transfers as-is.
static SENTENCE_END: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[.!?]$").unwrap());

/// Separators stripped from a date residual -- upstream's `/[,\s/\-]+/g`.
static DATE_SEPARATORS: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(&format!(r"[,/\-{JS_SPACE}]+")).expect("valid class"));

/// Headings that label a table of contents.
static TOC_LABEL: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(?:table of )?contents$|^on this page$|^in this (?:article|guide|post)$")
        .unwrap()
});

/// Text-to-speech player labels.
///
/// `\b` differs between the two engines -- JavaScript's is ASCII-only, `regex`'s is
/// Unicode-aware -- so a keyword butted directly against an accented letter matches here and not
/// upstream. Left as `\b` because the alternative (`(?-u:\b)`) buys a case that does not occur in
/// the phrase "listen to this article".
static LISTEN_WIDGET: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\blisten\s+to\s+(?:this\s+)?(?:article|story|post|episode|podcast)\b").unwrap()
});

/// A directory index filename.
static INDEX_FILE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^index\.(html?|php)$").unwrap());

// ---------------------------------------------------------------------------------------------
// JavaScript string semantics
// ---------------------------------------------------------------------------------------------

/// JavaScript's `\s` / `String.prototype.trim` whitespace set.
///
/// U+FEFF is whitespace in JavaScript but not Unicode `White_Space`; U+0085 (NEL) is the reverse.
/// Both turn up in scraped markup, and both change whether a trimmed string compares equal to its
/// parent's trimmed string -- which is the entire test in `walkUpToWrapper`.
fn is_js_whitespace(c: char) -> bool {
    matches!(
        c,
        '\t' | '\n' | '\u{b}' | '\u{c}' | '\r' | ' ' | '\u{a0}' | '\u{1680}' | '\u{2000}'
            ..='\u{200a}'
                | '\u{2028}'
                | '\u{2029}'
                | '\u{202f}'
                | '\u{205f}'
                | '\u{3000}'
                | '\u{feff}'
    )
}

/// `String.prototype.trim`: `str::trim` over the JavaScript whitespace set.
fn js_trim(s: &str) -> &str {
    s.trim_matches(is_js_whitespace)
}

/// Length in UTF-16 code units -- JavaScript's `String.prototype.length`.
fn utf16_len(s: &str) -> usize {
    units_in(s.as_bytes())
}

/// The UTF-16 code units of the characters these bytes start: every byte but a continuation byte
/// starts a character, and a four-byte character is a surrogate pair. Over the bytes of whole
/// characters that is their UTF-16 length; it is counted per byte, so any split adds up.
fn units_in(bytes: &[u8]) -> usize {
    bytes
        .iter()
        .map(|&b| usize::from(b & 0xc0 != 0x80) + usize::from(b >= 0xf0))
        .sum()
}

/// `String.prototype.indexOf`: the UTF-16 offset of `needle`, or -1.
#[cfg(test)]
fn index_of(haystack: &str, needle: &str) -> i64 {
    match haystack.find(needle) {
        Some(byte) => utf16_len(&haystack[..byte]) as i64,
        None => -1,
    }
}

/// A snapshot of the content's text that `indexOf` searches over and over, with the UTF-16 length
/// of each 64-byte prefix marked: converting where `find` stops into UTF-16 units then reads at
/// most 63 bytes rather than everything before it.
struct MarkedText {
    text: String,
    /// `marks[i]`: [`units_in`] of `text[..64 * i]`.
    marks: Vec<usize>,
}

impl MarkedText {
    const STRIDE: usize = 64;

    fn new(text: String) -> Self {
        let mut marks = Vec::with_capacity(text.len() / Self::STRIDE + 1);
        let mut units = 0usize;
        marks.push(units);
        for chunk in text.as_bytes().chunks(Self::STRIDE) {
            units += units_in(chunk);
            marks.push(units);
        }
        Self { text, marks }
    }

    /// The UTF-16 units before `byte`, a character boundary.
    fn units_before(&self, byte: usize) -> usize {
        let mark = byte / Self::STRIDE;
        self.marks[mark] + units_in(&self.text.as_bytes()[mark * Self::STRIDE..byte])
    }

    /// `text.length`.
    fn utf16_len(&self) -> usize {
        self.units_before(self.text.len())
    }

    /// `text.indexOf(needle)`: the UTF-16 offset of `needle`'s first occurrence, or -1.
    ///
    /// Found by `memmem`'s SIMD search rather than `str::find`'s scalar Two-Way: the same first match, since
    /// a UTF-8 needle can only match at a character boundary, and 7.8% of a page's Rust time less (2,975
    /// pages, where this search over the content's whole text, once per candidate, was the hottest leaf).
    fn index_of(&self, needle: &str) -> i64 {
        match memchr::memmem::find(self.text.as_bytes(), needle.as_bytes()) {
            Some(byte) => self.units_before(byte) as i64,
            None => -1,
        }
    }
}

/// `String.prototype.substring(0, units)` in UTF-16 code units.
///
/// Deviates in one unreachable-by-design corner: JavaScript will split a surrogate pair and
/// return a lone surrogate, which is not a `str`. This stops at the last whole character instead,
/// so an astral character straddling the cut is dropped rather than halved.
fn utf16_substring(s: &str, units: usize) -> &str {
    let mut seen = 0usize;
    for (byte, ch) in s.char_indices() {
        if seen + ch.len_utf16() > units {
            return &s[..byte];
        }
        seen += ch.len_utf16();
    }
    s
}

/// `hostname.replace(/^www\./, '')`.
fn strip_www(host: &str) -> String {
    host.strip_prefix("www.").unwrap_or(host).to_string()
}

// ---------------------------------------------------------------------------------------------
// DOM conveniences
// ---------------------------------------------------------------------------------------------

/// `element.querySelectorAll(sel)` as a snapshot.
///
/// Collecting is not an optimisation but a requirement: `Selection` holds a borrow of the arena,
/// and every caller here mutates the tree while walking the result.
fn query_all<'a>(root: &NodeRef<'a>, m: &Matcher) -> Vec<NodeRef<'a>> {
    Selection::from(*root).select_matcher(m).nodes().to_vec()
}

/// `query_all(root, tags.join(", "))`: the elements below `root` with these local names, in
/// document order. A type selector matches exactly the elements of its local name, in any
/// namespace, so this need not run the selector engine on every element of the walk.
fn query_tags<'a>(root: &NodeRef<'a>, tags: &[&str]) -> Vec<NodeRef<'a>> {
    query_where(root, |_, local| tags.contains(&local))
}

/// The elements below `root`, in document order, for which `keep(element, local name)` holds.
fn query_where<'a>(
    root: &NodeRef<'a>,
    mut keep: impl FnMut(&NodeRef<'a>, &str) -> bool,
) -> Vec<NodeRef<'a>> {
    let mut found = Vec::new();
    for node in root.descendants_it() {
        let name = node.query_or(None, |tn| tn.as_element().map(|e| e.name.local.clone()));
        if let Some(name) = name {
            if keep(&node, &name) {
                found.push(node);
            }
        }
    }
    found
}

/// `query_all(root, "a[href]")`: an anchor is the only element it can match.
fn query_links<'a>(root: &NodeRef<'a>) -> Vec<NodeRef<'a>> {
    query_where(root, |node, local| local == "a" && node.is_match(&A_HREF))
}

/// `element.querySelector(sel)`.
fn query_first<'a>(root: &NodeRef<'a>, m: &Matcher) -> Option<NodeRef<'a>> {
    Selection::from(*root)
        .select_single_matcher(m)
        .nodes()
        .first()
        .copied()
}

/// `!!element.querySelector(sel)`.
fn has_descendant(root: &NodeRef<'_>, m: &Matcher) -> bool {
    !Selection::from(*root).select_single_matcher(m).is_empty()
}

/// `element.parentElement` -- `parent()` can also yield the document or a fragment root.
fn parent_element<'a>(node: &NodeRef<'a>) -> Option<NodeRef<'a>> {
    node.parent().filter(|p| p.is_element())
}

/// `element.lastElementChild`.
fn last_element_child<'a>(node: &NodeRef<'a>) -> Option<NodeRef<'a>> {
    node.element_children().pop()
}

/// `element.textContent.trim()`, with JavaScript's idea of trimming.
fn trimmed_text(node: &NodeRef<'_>) -> String {
    js_trim(&node.text()).to_string()
}

/// Upstream's `HEADING_TAG_PATTERN.test(el.tagName)`.
///
/// The regex itself (`/^H[1-6]$/`) does not transfer: it is written against `tagName`, which is
/// uppercase in the DOM and lowercase in `dom_query`. Matching the six names directly is the same
/// predicate without re-lowercasing a string per call.
fn is_heading_tag(node: &NodeRef<'_>) -> bool {
    matches!(
        tag_name(node).as_str(),
        "h1" | "h2" | "h3" | "h4" | "h5" | "h6"
    )
}

/// Preorder position of every node under `root`, for document-order comparisons.
///
/// Upstream calls `compareDocumentPosition` inside a loop; there is no such method here, and the
/// answer it needs ("does `b` come after `a`?") is exactly a preorder-index comparison. Note that
/// `DOCUMENT_POSITION_FOLLOWING` is also set when `b` is a *descendant* of `a`, and a descendant
/// likewise has the larger preorder index -- so the two agree on that case too.
fn document_order(root: &NodeRef<'_>) -> HashMap<NodeId, usize> {
    root.descendants()
        .iter()
        .enumerate()
        .map(|(i, n)| (n.id, i))
        .collect()
}

/// True when `a` precedes `b` in document order, i.e. `a.compareDocumentPosition(b) & 4`.
fn precedes(order: &HashMap<NodeId, usize>, a: &NodeRef<'_>, b: &NodeRef<'_>) -> bool {
    match (order.get(&a.id), order.get(&b.id)) {
        (Some(x), Some(y)) => x < y,
        _ => false,
    }
}

// ---------------------------------------------------------------------------------------------
// URL
// ---------------------------------------------------------------------------------------------

/// The three fields of a URL this pass reads: scheme, host, path.
///
/// A deliberate subset of the WHATWG parser, because the crate has no `url` dependency and
/// nothing here looks at query, fragment, port, credentials or percent-encoding. Known gaps,
/// all of them reachable only from markup that would fail the surrounding heuristics anyway:
/// no IDNA, no percent-encoding normalisation, no default-port handling, a leading `//` in a
/// path is collapsed to `/`, and a special-scheme URL written without an authority
/// (`http:foo`) is treated as an opaque path rather than being re-based.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Url {
    scheme: String,
    host: String,
    path: String,
}

impl Url {
    /// `new URL(input)`, or `None` where the constructor would throw.
    fn parse_absolute(input: &str) -> Option<Url> {
        let input = input.trim_matches(|c: char| c <= ' ');
        let (scheme, rest) = split_scheme(input)?;

        let Some(after) = rest.strip_prefix("//") else {
            // Opaque path (`mailto:`, `tel:`, `javascript:`): the DOM exposes it verbatim as
            // `pathname`, with no host and no dot-segment removal.
            let end = rest.find(['?', '#']).unwrap_or(rest.len());
            return Some(Url {
                scheme,
                host: String::new(),
                path: rest[..end].to_string(),
            });
        };

        let authority_end = after.find(['/', '?', '#']).unwrap_or(after.len());
        let authority = &after[..authority_end];
        let tail = &after[authority_end..];
        // Everything before the last '@' is credentials.
        let host_port = authority.rsplit('@').next().unwrap_or(authority);
        let path_end = tail.find(['?', '#']).unwrap_or(tail.len());
        let raw_path = &tail[..path_end];

        Some(Url {
            scheme,
            host: strip_port(host_port).to_ascii_lowercase(),
            path: if raw_path.is_empty() {
                "/".to_string()
            } else {
                remove_dot_segments(raw_path)
            },
        })
    }

    /// `new URL(reference, self)`.
    fn join(&self, reference: &str) -> Option<Url> {
        let reference = reference.trim_matches(|c: char| c <= ' ');

        if let Some(absolute) = Url::parse_absolute(reference) {
            return Some(absolute);
        }
        if let Some(after) = reference.strip_prefix("//") {
            return Url::parse_absolute(&format!("{}://{}", self.scheme, after));
        }

        let cut = reference.find(['?', '#']).unwrap_or(reference.len());
        let relative = &reference[..cut];
        let path = if relative.is_empty() {
            // `new URL('', base)` and `new URL('#x', base)` both keep the base path.
            self.path.clone()
        } else if relative.starts_with('/') {
            remove_dot_segments(relative)
        } else {
            let base_dir = match self.path.rfind('/') {
                Some(i) => &self.path[..=i],
                None => "/",
            };
            remove_dot_segments(&format!("{base_dir}{relative}"))
        };

        Some(Url {
            scheme: self.scheme.clone(),
            host: self.host.clone(),
            path,
        })
    }
}

/// Split `scheme:` off the front, lowercased, if the prefix is a syntactically valid scheme.
fn split_scheme(input: &str) -> Option<(String, &str)> {
    let colon = input.find(':')?;
    let (scheme, rest) = input.split_at(colon);
    let mut chars = scheme.chars();
    if !chars.next()?.is_ascii_alphabetic() {
        return None;
    }
    if !chars.all(|c| c.is_ascii_alphanumeric() || c == '+' || c == '-' || c == '.') {
        return None;
    }
    Some((scheme.to_ascii_lowercase(), &rest[1..]))
}

/// Drop a `:port` suffix, leaving an IPv6 literal's own colons alone.
fn strip_port(host_port: &str) -> &str {
    if let Some(end) = host_port.find(']') {
        return &host_port[..=end];
    }
    match host_port.find(':') {
        Some(i) => &host_port[..i],
        None => host_port,
    }
}

/// RFC 3986 §5.2.4 dot-segment removal over an absolute path.
fn remove_dot_segments(path: &str) -> String {
    let segments: Vec<&str> = path.trim_start_matches('/').split('/').collect();
    let last = segments.len() - 1;
    let mut out: Vec<&str> = Vec::with_capacity(segments.len());
    // "/a/b/.", "/a/b/.." and "/a/b/" all end in a slash; "/a/b" does not.
    let mut trailing_slash = false;

    for (i, segment) in segments.iter().enumerate() {
        match *segment {
            "." => trailing_slash = true,
            ".." => {
                out.pop();
                trailing_slash = true;
            }
            "" if i == last => trailing_slash = true,
            other => {
                out.push(other);
                trailing_slash = false;
            }
        }
    }

    let mut result = String::from("/");
    result.push_str(&out.join("/"));
    if trailing_slash && !result.ends_with('/') {
        result.push('/');
    }
    result
}

// ---------------------------------------------------------------------------------------------
// The pass
// ---------------------------------------------------------------------------------------------

/// Strip metadata, navigation and boilerplate that no selector can name, by its text and shape.
///
/// Twenty-three heuristics run in upstream's order over `main`, mutating it in place: breadcrumb
/// and table-of-contents lists, hero headers, bylines and dates above the article body, related
/// post blocks and card grids, newsletter prompts, author/contact blocks, social counters and
/// trailing tag clouds.
///
/// # Arguments
///
/// * `main` - The main-content element, mutated in place.
/// * `url` - The page URL. An unparseable value disables the two passes that compare link targets
///   against it, exactly as upstream's `try { new URL(url) } catch {}` does.
/// * `title` - The extracted page title; pre-content elements repeating it are removed.
/// * `description` - The extracted page description; likewise.
pub fn remove_by_content_pattern(main: &NodeRef<'_>, url: &str, title: &str, description: &str) {
    remove_by_content_pattern_with(main, url, title, description, FormulaLists::default());
}

/// What [`remove_by_content_pattern_with`] keeps of a list holding formulas, which upstream's metadata-list step (8)
/// removes like any short list near the content's edges.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FormulaLists {
    /// `Divergences::convert_mathml`: step 8 keeps a list whose items hold a formula
    /// (`elements::math::holds_formula`). Upstream reads a list of 2-8 short items with no sentence ending, within
    /// 500 characters of an edge of the content, as blog metadata, and a list of congruences fits: `<li>\(7x\equiv
    /// 8\) (mod \(15\))</li>` four times over, on math.gordon.edu. A list holding nothing but a formula image has no
    /// text, which is found at the content's start, so MediaWiki's `::` indentation around a display formula
    /// (`<dl><dd><dl><dd><img>`) went whole.
    pub keep: bool,
    /// `Divergences::formula_images`: an image counts as a formula when the image step under that switch reads one
    /// (`elements::math::reads_as_formula_image`), not only by upstream's tests.
    pub formula_images: bool,
}

/// [`remove_by_content_pattern`], keeping what `formula_lists` says of lists holding formulas.
pub fn remove_by_content_pattern_with(
    main: &NodeRef<'_>,
    url: &str,
    title: &str,
    description: &str,
    formula_lists: FormulaLists,
) {
    // Structural anchor for "where the prose body starts." Heuristics targeting pre-content use
    // this as the authoritative above/below check, replacing ad-hoc byte-offset thresholds.
    let content_start = find_content_start(main, title);
    let is_pre_content = |el: &NodeRef<'_>| is_above_content_start(el, content_start.as_ref());
    let normalized_title = normalize_text(title);
    let normalized_desc = normalize_text(description);

    // --- 1. Breadcrumb list as the first list in the body ------------------------------------
    if let Some(first_list) = query_first(main, &LISTS) {
        if is_breadcrumb_list(&first_list) {
            let mut target = first_list;
            while let Some(parent) = parent_element(&target) {
                if parent.id == main.id || parent.element_children().len() != 1 {
                    break;
                }
                target = parent;
            }
            target.remove_from_parent();
        }
    }

    // --- 2. Promotional block <a> elements before the first heading ---------------------------
    // Announcement banners ("You're Invited: ...") injected above the article: before the first
    // <h1>, block children, short text.
    if let Some(first_h1) = query_first(main, &H1) {
        let order = document_order(main);
        for link in query_links(main) {
            if link.parent().is_none() {
                continue;
            }
            if !precedes(&order, &link, &first_h1) {
                continue;
            }
            if !has_descendant(&link, &DIV) {
                continue;
            }
            if has_descendant(&link, &IMG_PICTURE_VIDEO) {
                continue;
            }
            let text = trimmed_text(&link);
            if count_words(&text) > 25 {
                continue;
            }
            if SENTENCE_BREAK.is_match(&text) {
                continue;
            }
            link.remove_from_parent();
        }
    }

    // --- 3. Hero header blocks ----------------------------------------------------------------
    remove_hero_header(main, content_start.as_ref());

    // --- 4. "Listen to this article" players --------------------------------------------------
    for media in query_tags(main, AUDIO_VIDEO_TAGS) {
        if media.parent().is_none() {
            continue;
        }
        // `!media.getAttribute('src')` is falsy for `src=""` as well as for a missing attribute.
        let has_src = media.attr("src").is_some_and(|s| !s.is_empty());
        if !has_src && !has_descendant(&media, &SOURCE) {
            continue;
        }

        let mut container = media;
        while let Some(parent) = parent_element(&container) {
            if parent.id == main.id {
                break;
            }
            if count_words(js_trim(&parent.text())) > 25 {
                break;
            }
            container = parent;
        }

        let container_text = trimmed_text(&container);
        let is_listen_widget = LISTEN_WIDGET.is_match(&container_text);
        // Pre-content audio/video in a short container is almost always a TTS widget -- real
        // podcast embeds appear within the article body.
        let is_pre_content_player =
            !is_listen_widget && is_pre_content(&container) && count_words(&container_text) <= 25;

        if is_listen_widget || is_pre_content_player {
            container.remove_from_parent();
        }
    }

    // Snapshot, as upstream: every `contentText` offset below is measured against the document as
    // it stood here, not as it stands after the removals in between.
    let content_text = MarkedText::new(main.text().to_string());
    let content_len = content_text.utf16_len() as i64;
    let parsed_page_url = Url::parse_absolute(url);

    // --- 5. Table of contents -----------------------------------------------------------------
    // Lists of same-page anchor links near the top: navigation that duplicates heading text.
    for list in query_tags(main, LISTS_TAGS) {
        if list.parent().is_none() {
            continue;
        }
        if closest_match(&list, &FOOTNOTES).is_some() {
            continue;
        }

        // Must be near the top of content -- checked before enumerating links.
        let list_text = trimmed_text(&list);
        let list_pos = content_text.index_of(utf16_substring(&list_text, 60));
        if list_pos < 0 || list_pos as f64 > content_len as f64 * 0.3 {
            continue;
        }

        let links = query_all(&list, &A_HREF);
        if links.len() < 3 {
            continue;
        }
        if has_descendant(&list, &CONTENT_ELEMENT) {
            continue;
        }

        let mut anchor_count = 0usize;
        for link in &links {
            let href = link.attr("href").map(|h| h.to_string()).unwrap_or_default();
            if href.starts_with('#') {
                anchor_count += 1;
            } else if let Some(page) = parsed_page_url.as_ref() {
                if href.contains('#') {
                    if let Some(resolved) = page.join(&href) {
                        if resolved.path == page.path && resolved.host == page.host {
                            anchor_count += 1;
                        }
                    }
                }
            }
        }

        if anchor_count < 3 || (anchor_count as f64) / (links.len() as f64) < 0.8 {
            continue;
        }

        let mut target = list;
        while let Some(parent) = parent_element(&target) {
            if parent.id == main.id || parent.element_children().len() != 1 {
                break;
            }
            target = parent;
        }

        // An adjacent preceding heading that only labels the ToC goes with it.
        if let Some(prev_el) = target.prev_element_sibling() {
            if is_heading_tag(&prev_el) && TOC_LABEL.is_match(&trimmed_text(&prev_el)) {
                prev_el.remove_from_parent();
            }
        }

        // Re-read after the label removal, as upstream does: `previousElementSibling` now names
        // whatever stood before the label.
        let prev_sib = target.prev_element_sibling();
        let next_sib = target.next_element_sibling();

        target.remove_from_parent();

        if let Some(prev) = prev_sib {
            if tag_name(&prev) == "hr" {
                prev.remove_from_parent();
            }
        }
        if let Some(next) = next_sib {
            if tag_name(&next) == "hr" {
                next.remove_from_parent();
            }
        }
        break;
    }

    // --- 6. Short metadata elements -----------------------------------------------------------
    // One pass over the candidates for all metadata checks: the shared work (text, word count,
    // `closest`) is computed once per element rather than once per check.
    let mut byline_found = false;
    let mut author_date_found = false;

    for el in query_tags(main, CANDIDATES_TAGS) {
        if el.parent().is_none() {
            continue;
        }
        // Every check below targets short metadata; skip anything clearly too long.
        let Some((text, words)) = trimmed_text_within(&el, 15, true) else {
            continue;
        };
        if words > 15 || words == 0 {
            continue;
        }
        if closest_match(&el, &PRE_OR_CODE).is_some() {
            continue;
        }

        let tag = tag_name(&el);
        let has_date = CONTENT_DATE_PATTERN.is_match(&text);

        // "Current time in" timezone widgets (e.g. NYT live blogs). The label is a child of a
        // container that also holds the timezone entries.
        //
        // Upstream defers this `indexOf` behind a memo because most elements never need it; that
        // is a cost optimisation with no observable effect, and there is exactly one reader.
        // Note the comparison is `<= 300` against a value that is -1 when the text is not found,
        // so a miss passes the test rather than failing it. Ported as written.
        if TIMEZONE_WIDGET_PATTERN.is_match(&text) && content_text.index_of(&text) <= 300 {
            let mut target = el;
            if let Some(parent) = parent_element(&el) {
                if parent.id != main.id {
                    target = parent;
                }
            }
            target.remove_from_parent();
            continue;
        }

        // Standalone "Pinned" labels (live-blog pinned post markers).
        if words == 1 && PINNED_LABEL_PATTERN.is_match(&text) {
            el.remove_from_parent();
            continue;
        }

        // Pre-content elements duplicating the page title or description -- non-heading title
        // elements on sites with non-semantic markup. Both are already extracted as metadata.
        for normalized in [&normalized_title, &normalized_desc] {
            if !normalized.is_empty()
                && words >= 3
                && is_pre_content(&el)
                && normalize_text(&text) == *normalized
            {
                el.remove_from_parent();
                break;
            }
        }
        if el.parent().is_none() {
            continue;
        }

        // Article metadata header blocks (DIV/P) near the top: Tailwind blog layouts with
        // non-semantic date+category divs, news eyebrows with relative timestamps.
        if (tag == "div" || tag == "p")
            && (1..=10).contains(&words)
            && (has_date || RELATIVE_TIME_PATTERN.is_match(&text))
            && !METADATA_LABEL_PATTERN.is_match(&text)
            && !SENTENCE_PUNCT.is_match(&text)
            && is_pre_content(&el)
        {
            let has_prose_block = query_all(&el, &P_AND_HEADINGS)
                .iter()
                .any(|b| count_words(&b.text()) > 8);
            if !has_prose_block {
                el.remove_from_parent();
                continue;
            }
        }

        // Category/topic badge blocks: small containers holding only an image link and a
        // category name link.
        if tag == "div"
            && (1..=5).contains(&words)
            && !SENTENCE_PUNCT.is_match(&text)
            && is_pre_content(&el)
            && has_descendant(&el, &IMG)
        {
            let links = query_all(&el, &A_HREF);
            if !links.is_empty() {
                let link_text_len: usize =
                    links.iter().map(|l| utf16_len(js_trim(&l.text()))).sum();
                // `text.length || 1` -- guard against a zero-length denominator.
                let denominator = utf16_len(&text).max(1);
                if link_text_len as f64 / denominator as f64 >= 0.8 {
                    el.remove_from_parent();
                    continue;
                }
            }
        }

        // Standalone "By [Name]" bylines near the start.
        if !byline_found
            && STARTS_WITH_BY_PATTERN.is_match(&text)
            && words >= 2
            && !SENTENCE_END.is_match(&text)
            && is_pre_content(&el)
        {
            walk_up_to_wrapper(&el, &text, main).remove_from_parent();
            byline_found = true;
            continue;
        }

        // Read-time metadata ("8 min read", "Mar 4th 2026 | 3 min read"). With a date: any
        // position, no block children. Without: short text near the start. The shape test stays
        // inside the `&&` so the subtree scan is skipped for the elements that do not match.
        if CONTENT_READ_TIME_PATTERN.is_match(&text)
            && (if has_date {
                !has_descendant(&el, &BLOCK_CHILDREN)
            } else {
                words <= 5 && is_pre_content(&el)
            })
        {
            let mut cleaned = text.clone();
            for pattern in READ_TIME_STRIP_PATTERNS.iter() {
                cleaned = pattern.replace_all(&cleaned, "").into_owned();
            }
            if js_trim(&cleaned).is_empty() {
                let target = if has_date {
                    el
                } else {
                    walk_up_to_wrapper(&el, &text, main)
                };
                target.remove_from_parent();
                continue;
            }
        }

        // Author + date bylines (name and date, either order) near the start.
        if !author_date_found
            && (2..=10).contains(&words)
            && has_date
            && !METADATA_LABEL_PATTERN.is_match(&text)
            && is_pre_content(&el)
        {
            let mut residual = text.clone();
            for pattern in BYLINE_STRIP_PATTERNS.iter() {
                residual = pattern.replace_all(&residual, "").into_owned();
            }
            let residual = js_trim(&residual);
            if !residual.is_empty() {
                let name_words: Vec<&str> =
                    WS_RUN.split(residual).filter(|w| !w.is_empty()).collect();
                if (1..=4).contains(&name_words.len())
                    && name_words
                        .iter()
                        .all(|w| BYLINE_UPPERCASE_PATTERN.is_match(w))
                {
                    walk_up_to_wrapper(&el, &text, main).remove_from_parent();
                    author_date_found = true;
                    continue;
                }
            }
        }

        // Standalone date elements near the start.
        if has_date && words <= 5 && is_pre_content(&el) {
            let mut residual = text.clone();
            for pattern in METADATA_STRIP_BASE.iter() {
                residual = pattern.replace_all(&residual, "").into_owned();
            }
            let residual = DATE_SEPARATORS.replace_all(&residual, "").into_owned();
            if js_trim(&residual).is_empty() {
                walk_up_to_wrapper(&el, &text, main).remove_from_parent();
                continue;
            }
        }
    }

    // --- 7. Boundary <time> elements ----------------------------------------------------------
    // A <time> in its own paragraph at the start or end of content is a publish date; a <time>
    // inline within prose is content and must survive (upstream issue #136).
    for time in query_tags(main, TIME_TAGS) {
        if time.parent().is_none() {
            continue;
        }

        // Walk up through inline formatting wrappers only, stopping at block elements so a
        // container with other content is never taken.
        let mut target = time;
        let mut target_text = trimmed_text(&target);
        while let Some(parent) = parent_element(&target) {
            if parent.id == main.id {
                break;
            }
            let parent_tag = tag_name(&parent);
            let parent_text = trimmed_text(&parent);
            // A <p> that wraps nothing but this time is included, then the walk stops.
            if parent_tag == "p" && parent_text == target_text {
                target = parent;
                break;
            }
            if matches!(
                parent_tag.as_str(),
                "i" | "em" | "span" | "b" | "strong" | "small"
            ) && parent_text == target_text
            {
                target = parent;
                target_text = parent_text;
                continue;
            }
            break;
        }

        let text = trimmed_text(&target);
        if count_words(&text) > 10 {
            continue;
        }
        let pos = content_text.index_of(&text);
        let dist_from_end = content_len - (pos + utf16_len(&text) as i64);
        if pos > 200 && dist_from_end > 200 {
            continue;
        }
        target.remove_from_parent();
    }

    // --- 8. Blog metadata lists near the content boundaries -----------------------------------
    // Short <ul>/<ol>/<dl> where every item is a brief label+value pair with no prose. <dl> is
    // included because Next.js/Tailwind templates use it for author blocks.
    for list in query_tags(main, LISTS_AND_DL_TAGS) {
        if list.parent().is_none() {
            continue;
        }
        if closest_match(&list, &FOOTNOTES).is_some() {
            continue;
        }

        let is_dl = tag_name(&list) == "dl";
        let wanted = if is_dl { "dd" } else { "li" };
        let items: Vec<NodeRef<'_>> = list
            .element_children()
            .into_iter()
            .filter(|el| tag_name(el) == wanted)
            .collect();
        // Description lists may hold a single author block; ul/ol need two items so single-item
        // content lists survive.
        let min_items = if is_dl { 1 } else { 2 };
        if items.len() < min_items || items.len() > 8 {
            continue;
        }
        if formula_lists.keep
            && items.iter().any(|item| {
                crate::elements::math::holds_formula(item, formula_lists.formula_images)
            })
        {
            continue;
        }

        let list_text = trimmed_text(&list);
        let list_pos = content_text.index_of(&list_text);
        let dist_from_end = content_len - (list_pos + utf16_len(&list_text) as i64);
        if list_pos > 500 && dist_from_end > 500 {
            continue;
        }

        // A list introduced by a heading, or by a paragraph ending in ":", is content.
        if let Some(prev_sibling) = list.prev_element_sibling() {
            if is_or_contains_heading(&prev_sibling) {
                continue;
            }
            if trimmed_text(&prev_sibling).ends_with(':') {
                continue;
            }
        }

        let mut is_metadata = true;
        for item in &items {
            let item_text = trimmed_text(item);
            if count_words(&item_text) > 8 {
                is_metadata = false;
                break;
            }
            // Prose has sentence-ending punctuation; metadata does not.
            if SENTENCE_END.is_match(&item_text) {
                is_metadata = false;
                break;
            }
        }
        if !is_metadata {
            continue;
        }
        if count_words(&list_text) > 30 {
            continue;
        }

        walk_up_to_wrapper(&list, &list_text, main).remove_from_parent();
    }

    // --- 9. Section breadcrumbs and back-navigation links -------------------------------------
    // Short elements holding a link to a parent path, and bare <a> back links ("<- back").
    // Two parent-link shapes count: a direct path prefix of the current URL, and an
    // index.html/index.php in a parent directory.
    let url_path = parsed_page_url
        .as_ref()
        .map(|u| u.path.clone())
        .unwrap_or_default();
    let page_host = parsed_page_url
        .as_ref()
        .map(|u| strip_www(&u.host))
        .unwrap_or_default();

    if !url_path.is_empty() {
        let base = parsed_page_url.as_ref().expect("url_path implies a parse");
        // `div, span, p, a[href]`: the tags by name, and an anchor only with an `href`.
        let short_elements = query_where(main, |node, local| {
            matches!(local, "div" | "span" | "p") || (local == "a" && node.is_match(&A_HREF))
        });
        let first_heading = query_first(main, &H1_H2_H3);
        let order = document_order(main);
        // The most words a short element holds.
        const SHORT_WORDS: usize = 10;
        // Each anchor's parent's trimmed text, read once per parent: reading it per anchor would be
        // quadratic in a container's anchor count. An anchor's text has at most `SHORT_WORDS` words,
        // so a parent's equals it only within that many: a longer one is read no further and kept
        // as `None`. Removing an element, the only change this loop makes to the tree, drops these
        // reads when it held text (below). A parent whose text is all whitespace keeps only
        // whitespace whatever is taken from it, so it is set apart in `blank_parents` for good.
        let mut parent_texts: HashMap<NodeId, Option<String>> = HashMap::new();
        let mut blank_parents: HashSet<NodeId> = HashSet::new();

        for el in short_elements {
            if el.parent().is_none() {
                continue;
            }
            let Some((text, _)) = trimmed_text_within(&el, SHORT_WORDS, true) else {
                continue;
            };
            // Must be leaf-ish: no block children.
            if has_descendant(&el, &BLOCK_CHILDREN) {
                continue;
            }

            let is_anchor = el.is_match(&A_HREF);
            // A bare <a> embedded in flowing prose is an inline link, not a breadcrumb --
            // unless it sits before the first heading, where it is page-header navigation.
            if is_anchor {
                if let Some(parent) = parent_element(&el).filter(|p| p.id != main.id) {
                    let differs = if blank_parents.contains(&parent.id) {
                        !text.is_empty()
                    } else {
                        let read = parent_texts.entry(parent.id).or_insert_with(|| {
                            trimmed_text_within(&parent, SHORT_WORDS, true).map(|(t, _)| t)
                        });
                        if read.as_deref() == Some("") {
                            blank_parents.insert(parent.id);
                        }
                        read.as_deref() != Some(text.as_str())
                    };
                    if differs {
                        if closest_match(&el, &P).is_some() {
                            continue;
                        }
                        let Some(heading) = first_heading else {
                            continue;
                        };
                        if !precedes(&order, &el, &heading) {
                            continue;
                        }
                    }
                }
            }

            let link = if is_anchor {
                Some(el)
            } else {
                query_first(&el, &A_HREF)
            };
            let Some(link) = link else {
                continue;
            };

            let href = link.attr("href").map(|h| h.to_string()).unwrap_or_default();
            // `catch {}` upstream: an unresolvable href simply skips the element.
            let Some(resolved) = base.join(&href) else {
                continue;
            };
            let link_path = resolved.path;
            // `linkPath.replace(/\/[^/]*$/, '/')` -- the directory holding the link target.
            let link_dir = match link_path.rfind('/') {
                Some(i) => &link_path[..=i],
                None => link_path.as_str(),
            };
            let last_segment = link_path.rsplit('/').next().unwrap_or("");
            let is_parent_index =
                INDEX_FILE.is_match(last_segment) && url_path.starts_with(link_dir);

            if link_path != "/"
                && link_path != url_path
                && (url_path.starts_with(&link_path) || is_parent_index)
            {
                // An element changes its ancestors' text by the text it holds, so one holding none
                // changes no read.
                let held_text = !el.text().is_empty();
                el.remove_from_parent();
                if held_text {
                    parent_texts = HashMap::new();
                }
            }
        }
    }

    // --- 10. Trailing external link lists -----------------------------------------------------
    // A heading plus a list of purely off-site links as the last content block (affiliate picks,
    // product roundups). Only removed when nothing meaningful follows.
    if !page_host.is_empty() {
        let base = parsed_page_url.as_ref().expect("page_host implies a parse");
        for heading in query_tags(main, H2_TO_H6_TAGS) {
            if heading.parent().is_none() {
                continue;
            }
            let Some(list) = heading.next_element_sibling() else {
                continue;
            };
            let list_tag = tag_name(&list);
            if list_tag != "ul" && list_tag != "ol" {
                continue;
            }
            let items: Vec<NodeRef<'_>> = list
                .element_children()
                .into_iter()
                .filter(|el| tag_name(el) == "li")
                .collect();
            if items.len() < 2 {
                continue;
            }

            // The list must be the last meaningful block: walk up to mainContent checking each
            // level's following siblings for text.
            let mut trailing_content = false;
            let mut check_el = Some(list);
            while let Some(current) = check_el {
                if current.id == main.id {
                    break;
                }
                let mut sibling = current.next_element_sibling();
                while let Some(s) = sibling {
                    if !trimmed_text(&s).is_empty() {
                        trailing_content = true;
                        break;
                    }
                    sibling = s.next_element_sibling();
                }
                if trailing_content {
                    break;
                }
                check_el = parent_element(&current);
            }
            if trailing_content {
                continue;
            }

            // Every item must be primarily a link pointing off-site.
            let mut all_external_links = true;
            for item in &items {
                let links = query_all(item, &A_HREF);
                if links.is_empty() {
                    all_external_links = false;
                    break;
                }
                let item_text = trimmed_text(item);
                let mut link_text_len = 0usize;
                for link in &links {
                    link_text_len += utf16_len(js_trim(&link.text()));
                    let href = link.attr("href").map(|h| h.to_string()).unwrap_or_default();
                    if let Some(resolved) = base.join(&href) {
                        if strip_www(&resolved.host) == page_host {
                            all_external_links = false;
                            break;
                        }
                    }
                }
                if !all_external_links {
                    break;
                }
                if (link_text_len as f64) < utf16_len(&item_text) as f64 * 0.6 {
                    all_external_links = false;
                    break;
                }
            }
            if !all_external_links {
                continue;
            }

            list.remove_from_parent();
            heading.remove_from_parent();
        }
    }

    // --- 11. Trailing "related posts" block ---------------------------------------------------
    // A container at the end whose children are all short, link-dense paragraphs with no prose.
    let mut last_child = last_element_child(main);
    while let Some(child) = last_child {
        let tag = tag_name(&child);
        if tag == "hr" || tag == "br" {
            last_child = child.prev_element_sibling();
        } else {
            break;
        }
    }
    if let Some(last_child) = last_child {
        if matches!(tag_name(&last_child).as_str(), "section" | "div" | "aside") {
            let mut paras: Vec<NodeRef<'_>> = Vec::new();
            let mut has_non_para = false;
            for child in last_child.element_children() {
                if trimmed_text(&child).is_empty() {
                    continue;
                }
                let tag = tag_name(&child);
                if tag == "p" {
                    paras.push(child);
                } else if tag != "br" {
                    has_non_para = true;
                    break;
                }
            }

            if paras.len() >= 2 && !has_non_para {
                let all_link_dense = paras.iter().all(|p| {
                    let text = WS_RUN.replace_all(js_trim(&p.text()), " ").into_owned();
                    let links = query_all(p, &A_HREF);
                    if links.is_empty() {
                        return false;
                    }
                    let link_texts: Vec<String> = links
                        .iter()
                        .map(|l| js_trim(&l.text()).to_string())
                        .collect();
                    let link_text_len: usize = link_texts.iter().map(|t| utf16_len(t)).sum();
                    if link_text_len as f64 / utf16_len(&text).max(1) as f64 <= 0.6 {
                        return false;
                    }
                    // `text.split(linkText).join('')` -- delete every occurrence. The
                    // intermediate binding is only to release the borrow before reassigning.
                    let mut non_link_text = text;
                    for link_text in &link_texts {
                        let stripped: String = non_link_text.split(link_text.as_str()).collect();
                        non_link_text = stripped;
                    }
                    !SENTENCE_PUNCT.is_match(&non_link_text)
                });
                if all_link_dense {
                    last_child.remove_from_parent();
                }
            }
        }
    }

    // --- 12. Trailing thin sections -----------------------------------------------------------
    // The last few direct children that contain a heading but very little prose: CTAs, newsletter
    // prompts and promos that earlier steps have partially stripped.
    let total_words = count_words(&main.text()) as i64;
    if total_words > 300 {
        let mut trailing_els: Vec<NodeRef<'_>> = Vec::new();
        let mut trailing_words: i64 = 0;
        let mut child = last_element_child(main);

        while let Some(current) = child {
            // The standardized footnotes container is appended at the end by standardizeFootnotes.
            if current.attr("id").is_some_and(|id| &*id == "footnotes") {
                child = current.prev_element_sibling();
                continue;
            }
            // An <hr> is a content boundary -- include it and stop.
            if tag_name(&current) == "hr" {
                trailing_els.push(current);
                break;
            }
            // SVG path data inflates word counts and is not prose.
            //
            // Signed arithmetic is not a stylistic choice: the subtraction genuinely goes
            // negative when two SVGs sit inside one text run (`a<svg>b</svg><svg>c</svg>d` is one
            // word containing two SVG words), and JavaScript happily carries the -1 into the
            // running total. In `usize` that is a panic.
            let svg_words: i64 = query_all(&current, &SVG)
                .iter()
                .map(|svg| count_words(&svg.text()) as i64)
                .sum();
            let words = count_words(js_trim(&current.text())) as i64 - svg_words;
            if words > 25 {
                break;
            }
            trailing_words += words;
            trailing_els.push(current);
            child = current.prev_element_sibling();
        }

        // Needs a heading, under 15% of the content, no content indicators, and fewer than two
        // prose paragraphs -- two paragraphs mean a real conclusion, not a CTA block.
        if !trailing_els.is_empty() && (trailing_words as f64) < total_words as f64 * 0.15 {
            let has_heading = trailing_els.iter().any(is_or_contains_heading);
            let has_content = trailing_els
                .iter()
                .any(|el| has_descendant(el, &CONTENT_ELEMENT));
            let prose_paragraphs = trailing_els
                .iter()
                .filter(|el| tag_name(el) == "p" && count_words(&el.text()) > 5)
                .count();

            if has_heading && !has_content && prose_paragraphs < 2 {
                for el in &trailing_els {
                    el.remove_from_parent();
                }
            }
        }
    }

    // --- 13. Boilerplate sentences and trailing non-content -----------------------------------
    let full_text = MarkedText::new(main.text().to_string());
    for el in query_tags(main, BOILERPLATE_HOSTS_TAGS) {
        if el.parent().is_none() {
            continue;
        }
        if closest_match(&el, &PRE_OR_CODE).is_some() {
            continue;
        }
        let Some((text, words)) = trimmed_text_within(&el, 50, true) else {
            continue;
        };
        if !(1..=50).contains(&words) {
            continue;
        }

        for pattern in BOILERPLATE_PATTERNS.iter() {
            if !pattern.is_match(&text) {
                continue;
            }

            // Walk up to an ancestor that has following siblings to truncate, stopping short of
            // mainContent's direct child: with a single wrapper div that would remove everything.
            let mut target = el;
            while let Some(parent) = parent_element(&target) {
                if parent.id == main.id {
                    break;
                }
                if target.next_element_sibling().is_some() {
                    break;
                }
                target = parent;
            }

            // Only truncate when substantial content precedes the boilerplate.
            let target_text = target.text().to_string();
            if full_text.index_of(&target_text) < 200 {
                // The walk reached a high-level wrapper, so truncating from there is unsafe. A
                // trailing orphan with no following siblings can still go on its own.
                if target.id != el.id && el.next_element_sibling().is_none() {
                    el.remove_from_parent();
                }
                // Upstream's `continue` here is inside the pattern loop, not the element loop:
                // the remaining boilerplate patterns are still tried against this element.
                continue;
            }

            remove_trailing_with_cascade(&target, main);
            break;
        }
    }

    // --- 14. "Related posts" / "Read next" / "About the Author" sections, by heading text ------
    for heading in query_tags(main, H2_TO_H6_TAGS) {
        if heading.parent().is_none() {
            continue;
        }
        let heading_text = trimmed_text(&heading);
        let is_cta = CTA_HEADING_PATTERN.is_match(&heading_text);
        if !is_cta && !RELATED_HEADING_PATTERN.is_match(&heading_text) {
            continue;
        }
        // Must appear after substantial content.
        if content_text.index_of(&heading_text) < 500 {
            continue;
        }

        let target = walk_up_isolated(&heading, main);

        // A mid-article injection (a "Related Stories" card block between paragraphs): remove
        // just that block, because truncating from here would discard the rest of the article.
        // The headingless card-grid rule below reads the same signal and declines to remove
        // anything -- a matched heading is far stronger evidence of clutter than structure alone.
        if has_following_prose(&target, 25) {
            if target.id == heading.id {
                continue;
            }
            target.remove_from_parent();
            continue;
        }

        if target.id == heading.id {
            // A direct child: only CTA headings are safe to remove, never real content.
            if !is_cta {
                continue;
            }
            remove_trailing_siblings(&heading, true);
        } else {
            remove_thin_preceding_section(&target);
            remove_trailing_with_cascade(&target, main);
        }
        break;
    }

    // --- 15. Orphaned "For more on ..." intro paragraphs --------------------------------------
    for el in query_tags(main, P_TAGS) {
        if el.parent().is_none() {
            continue;
        }
        let text = trimmed_text(&el);
        if !RELATED_INTRO_PATTERN.is_match(&text) {
            continue;
        }
        if count_words(&text) > 20 {
            continue;
        }
        if has_descendant(&el, &CONTENT_ELEMENT) {
            continue;
        }
        el.remove_from_parent();
    }

    // --- 16. Related post card grids with no detectable heading -------------------------------
    // The heading may have been removed by removeLowScoring before this step runs, so the grid is
    // matched on structure: children that are predominantly image-bearing cards.
    let content_word_count = count_words(&content_text.text);
    for el in query_tags(main, DIV_UL_OL_TAGS) {
        if el.parent().is_none() {
            continue;
        }
        let children = el.element_children();
        if children.len() < 2 {
            continue;
        }
        // Two cards need two images, so one subtree scan rejects nav and footer lists before
        // paying for the per-child scans below.
        if query_all(&el, &IMG_PICTURE).len() < 2 {
            continue;
        }

        // A qualifying card has an image and either a heading or a link -- headings may already
        // have been stripped by earlier selector removal.
        let card_count = children
            .iter()
            .filter(|c| {
                has_descendant(c, &IMG_PICTURE)
                    && (has_descendant(c, &H2_H3_H4) || has_descendant(c, &A_HREF))
            })
            .count();
        if card_count < 2 || (card_count as f64) < children.len() as f64 * 0.7 {
            continue;
        }

        // Must appear after substantial content, not be a top-of-page listing. Cards whose titles
        // were stripped have no text to locate, so those fall back to document order and must
        // every one link elsewhere -- which separates related-post grids from caption-less
        // article galleries.
        let first_child_text = trimmed_text(&children[0]);
        let first_text = utf16_substring(&first_child_text, 30);
        let follows_content = if utf16_len(first_text) >= 5 {
            content_text.index_of(first_text) >= 500
        } else {
            children.iter().all(|c| has_descendant(c, &A_HREF))
                && preceding_prose_words(&el, main) >= 100
        };
        if !follows_content {
            continue;
        }

        // Skip grids whose text is a large share of the content (e.g. numbered takeaways).
        let grid_words = count_words(&el.text());
        if content_word_count > 0 && grid_words as f64 / content_word_count as f64 > 0.3 {
            continue;
        }

        let target = walk_up_isolated(&el, main);
        if target.id == el.id {
            continue;
        }

        // The target must be essentially the grid itself (plus a heading). If it wraps
        // substantial prose, the grid is an illustrative image row inside a real section (e.g.
        // Wikipedia multi-image thumbnails) and removing it would take everything after.
        let target_words = count_words(&target.text());
        if target_words > grid_words * 2 + 15 {
            continue;
        }
        // Related cards trail the article; prose after the grid means it is mid-article.
        if has_following_prose(&target, 25) {
            continue;
        }

        remove_thin_preceding_section(&target);
        remove_trailing_siblings(&target, true);
        break;
    }

    // --- 17. Newsletter signup sections -------------------------------------------------------
    // Signup forms whose class names are hashed (Chakra UI and friends), after the <form> itself
    // has gone to selector removal.
    for el in query_tags(main, DIV_SECTION_ASIDE_TAGS) {
        if el.parent().is_none() {
            continue;
        }
        if closest_match(&el, &PRE_OR_CODE).is_some() {
            continue;
        }
        if !is_newsletter_element(&el, 60) {
            continue;
        }

        // Walk up while the parent holds no significantly greater content -- i.e. the newsletter
        // is its only or near-only child.
        let el_words = count_words(js_trim(&el.text()));
        let mut target = el;
        while let Some(parent) = parent_element(&target) {
            if parent.id == main.id {
                break;
            }
            if count_words(js_trim(&parent.text())) > el_words * 2 + 15 {
                break;
            }
            target = parent;
        }

        target.remove_from_parent();
        break;
    }

    // --- 18. Newsletter signup lists ----------------------------------------------------------
    for el in query_tags(main, UL_TAGS) {
        if el.parent().is_none() {
            continue;
        }
        if !is_newsletter_element(&el, 30) {
            continue;
        }
        el.remove_from_parent();
        break;
    }

    // --- 19. Author/contact blocks near the end -----------------------------------------------
    // "Written by" or "Contact" alongside names, emails and phone numbers -- news and university
    // sites.
    for el in query_tags(main, DIV_SECTION_TAGS) {
        if el.parent().is_none() {
            continue;
        }
        let Some((text, words)) = trimmed_text_within(&el, 40, true) else {
            continue;
        };
        if !(2..=40).contains(&words) {
            continue;
        }

        let pos = content_text.index_of(utf16_substring(&text, 60));
        if pos < 0 {
            continue;
        }
        let dist_from_end = content_len - (pos + utf16_len(&text) as i64);
        if dist_from_end > 300 {
            continue;
        }

        let has_label = query_all(&el, &LABEL_HOSTS)
            .iter()
            .any(|child| AUTHOR_CONTACT_LABEL_PATTERN.is_match(&trimmed_text(child)));
        if !has_label {
            continue;
        }

        let has_contact_info = EMAIL_PATTERN.is_match(&text)
            || PHONE_PATTERN.is_match(&text)
            || has_descendant(&el, &MAILTO);
        if !has_contact_info {
            continue;
        }

        walk_up_isolated(&el, main).remove_from_parent();
        break;
    }

    // --- 20. Author/share metadata widgets ----------------------------------------------------
    // Short containers labelled "Author", "Share", "Written by" -- Tailwind/Next.js templates.
    // Images are excluded from the content check because author avatars are common.
    for el in query_tags(main, P_SPAN_DIV_TAGS) {
        if el.parent().is_none() {
            continue;
        }
        if !SHARE_AUTHOR_LABEL.is_match(&trimmed_text(&el)) {
            continue;
        }

        let mut container = el;
        while let Some(parent) = parent_element(&container) {
            if parent.id == main.id {
                break;
            }
            if count_words(js_trim(&parent.text())) > 15 {
                break;
            }
            container = parent;
        }

        if CONTENT_ELEMENT_NO_IMG
            .as_ref()
            .is_some_and(|m| has_descendant(&container, m))
        {
            continue;
        }
        container.remove_from_parent();
    }

    // --- 21. Social engagement counters -------------------------------------------------------
    // Block elements near the end of content, and bare <a> elements (no href) anywhere.
    for el in query_tags(main, A_P_DIV_SPAN_TAGS) {
        if el.parent().is_none() {
            continue;
        }
        let text = trimmed_text(&el);
        if !SOCIAL_COUNTER_PATTERN.is_match(&text) {
            continue;
        }
        let is_anchor = tag_name(&el) == "a";
        // `el.getAttribute('href')` is falsy for `href=""`, so an empty href is not a real link.
        if is_anchor && el.attr("href").is_some_and(|h| !h.is_empty()) {
            continue;
        }
        if !is_anchor {
            let pos = content_text.index_of(&text);
            let dist_from_end = content_len - (pos + utf16_len(&text) as i64);
            if dist_from_end > 200 {
                continue;
            }
        }
        walk_up_to_wrapper(&el, &text, main).remove_from_parent();
    }

    // --- 22. Trailing tag/category link blocks ------------------------------------------------
    // Short link-only blocks near the end: tag clouds appended after the article body.
    for el in query_tags(main, DIV_TAGS) {
        if el.parent().is_none() {
            continue;
        }
        let Some((text, words)) = trimmed_text_within(&el, 10, true) else {
            continue;
        };
        if !(1..=10).contains(&words) {
            continue;
        }
        if SENTENCE_PUNCT.is_match(&text) {
            continue;
        }
        if has_descendant(&el, &CONTENT_ELEMENT) {
            continue;
        }

        let pos = content_text.index_of(&text);
        if pos < 0 {
            continue;
        }
        let dist_from_end = content_len - (pos + utf16_len(&text) as i64);
        if dist_from_end > 300 {
            continue;
        }

        let links = query_all(&el, &A_HREF);
        if links.is_empty() {
            continue;
        }
        let link_text_len: usize = links.iter().map(|l| utf16_len(js_trim(&l.text()))).sum();
        if (link_text_len as f64) / (utf16_len(&text).max(1) as f64) < 0.8 {
            continue;
        }

        el.remove_from_parent();
    }
}

/// `normalizeText` from `utils.ts`: fold smart punctuation, collapse whitespace, lowercase.
///
/// Duplicated from `standardize/headings.rs`, which carries the same note: `utils.ts` has no
/// module of its own yet. Hoist both into the shared module when it lands rather than leaving
/// three copies to drift.
fn normalize_text(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut in_whitespace = false;

    for ch in text.chars() {
        if is_js_whitespace(ch) {
            if !in_whitespace {
                out.push(' ');
                in_whitespace = true;
            }
            continue;
        }
        in_whitespace = false;

        match ch {
            '\u{2018}'..='\u{201b}' => out.push('\''),
            '\u{2012}'..='\u{2015}' => out.push('-'),
            '\u{201c}'..='\u{201f}' => out.push('"'),
            '\u{2026}' => out.push_str("..."),
            _ => out.push(ch),
        }
    }

    js_trim(&out).to_lowercase()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The streamed word limit (`helpers::trimmed_words_exceed`) trims with helpers' `js_trim`
    /// and stands in for counting this file's `trimmed_text`: the two trims are one function.
    /// A tag-list walk selects what the selector of those tags does: on every fixture, from the
    /// document and from content roots, with foreign elements of the same names and tags only an
    /// edit makes among them.
    #[test]
    fn tag_queries_select_what_their_selectors_do() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/fixtures/defuddle");
        let mut paths: Vec<_> = std::fs::read_dir(dir)
            .expect("the upstream fixtures")
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "html"))
            .collect();
        paths.sort();
        let mut pages: Vec<String> = vec![
            r#"<body><svg><a href="x"><text>t</text></a><p>svg p</p></svg><math><mi>x</mi></math><x-div>c</x-div><div id=api><a>no href</a><a href="">empty</a></div></body>"#.to_string(),
        ];
        pages.extend(
            paths
                .iter()
                .map(|p| std::fs::read_to_string(p).unwrap_or_default()),
        );
        let lists: &[&[&str]] = &[
            LISTS_TAGS,
            LISTS_AND_DL_TAGS,
            UL_TAGS,
            H2_TO_H6_TAGS,
            P_TAGS,
            DIV_TAGS,
            AUDIO_VIDEO_TAGS,
            TIME_TAGS,
            CANDIDATES_TAGS,
            BOILERPLATE_HOSTS_TAGS,
            DIV_UL_OL_TAGS,
            DIV_SECTION_ASIDE_TAGS,
            DIV_SECTION_TAGS,
            P_SPAN_DIV_TAGS,
            A_P_DIV_SPAN_TAGS,
        ];
        let ids = |nodes: &[NodeRef<'_>]| nodes.iter().map(|n| n.id).collect::<Vec<_>>();
        let mut found = 0usize;
        for (n, html) in pages.iter().enumerate() {
            let doc = Document::from(html.as_str());
            if n == 0 {
                let host = doc.select("#api").nodes()[0];
                for tag in ["DIV", "P", "Span"] {
                    host.append_child(&doc.tree.new_element(tag).id);
                }
            }
            for root in [doc.root()]
                .into_iter()
                .chain(doc.select("body, main, article").nodes().iter().copied())
            {
                for tags in lists {
                    let m = matcher(&tags.join(", "));
                    let got = query_tags(&root, tags);
                    assert_eq!(ids(&got), ids(&query_all(&root, &m)), "{tags:?}");
                    found += got.len();
                }
                assert_eq!(ids(&query_links(&root)), ids(&query_all(&root, &A_HREF)));
                let short = query_where(&root, |node, local| {
                    matches!(local, "div" | "span" | "p")
                        || (local == "a" && node.is_match(&A_HREF))
                });
                assert_eq!(
                    ids(&short),
                    ids(&query_all(&root, &matcher("div, span, p, a[href]")))
                );
            }
        }
        assert!(found > 50_000, "{found}");
    }

    #[test]
    fn both_trims_strip_the_same_characters() {
        for c in (0..=0x10ffff).filter_map(char::from_u32) {
            let s = format!("{c}x{c}");
            assert_eq!(
                js_trim(&s),
                super::super::helpers::js_trim(&s),
                "{:x}",
                c as u32
            );
        }
    }
    use dom_query::Document;

    /// ~60 words of filler so word-count and offset thresholds behave like a real article.
    fn prose(repeats: usize) -> String {
        "the quick brown fox jumps over the lazy dog while nine ravens watch from a low wall and \
         consider the merits of a longer sentence than this one "
            .repeat(repeats)
    }

    /// `MarkedText` answers `indexOf` and `length` as reading the whole prefix does, on text with
    /// two-, three- and four-byte characters at and across every 64-byte mark. Needles run to 300 bytes -- past a
    /// 60-unit prefix's 180, though production also searches with whole element texts -- on texts up to ~24 KB,
    /// so memmem's searches for short and long needles are both read.
    #[test]
    fn marked_text_answers_as_reading_the_prefix() {
        let pieces = [
            "a",
            "b",
            " ",
            ",",
            "\u{e9}",
            "\u{3042}",
            "\u{1f517}",
            "ab\u{e9}",
            "\u{ffff}",
        ];
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut rand = move |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % n as u64) as usize
        };
        for round in 0..300 {
            let length = if round % 5 == 0 { 6000 } else { 400 };
            let text: String = (0..rand(length))
                .map(|_| pieces[rand(pieces.len())])
                .collect();
            let marked = MarkedText::new(text.clone());
            assert_eq!(marked.utf16_len(), text.encode_utf16().count());
            // every boundary of a short text; a sample of a long one, whose prefixes are quadratic to read
            let step = if text.len() > 2000 { 97 } else { 1 };
            for (byte, _) in text.char_indices().step_by(step).chain([(text.len(), ' ')]) {
                assert_eq!(
                    marked.units_before(byte),
                    text[..byte].encode_utf16().count()
                );
            }
            let span = if round % 2 == 0 { 300 } else { 12 };
            for _ in 0..20 {
                let from = rand(text.len() + 1);
                let Some(start) = (from..=text.len()).find(|&b| text.is_char_boundary(b)) else {
                    continue;
                };
                let end = (start + rand(span)).min(text.len());
                let Some(end) = (end..=text.len()).find(|&b| text.is_char_boundary(b)) else {
                    continue;
                };
                let needle = &text[start..end];
                assert_eq!(marked.index_of(needle), index_of(&text, needle));
                let absent = format!("{needle}zz");
                assert_eq!(marked.index_of(&absent), index_of(&text, &absent));
                assert_eq!(marked.index_of("zz"), -1);
            }
        }
    }

    #[test]
    fn index_of_reports_utf16_offsets_not_byte_offsets() {
        // The trap a naive port falls into: `str::find` returns 3 here (é is two bytes), while
        // JavaScript's indexOf returns 2. Every threshold in this module is calibrated against
        // the JavaScript number.
        assert_eq!(index_of("héllo", "llo"), 2);
        assert_eq!(index_of("héllo", "nope"), -1);
        assert_eq!(index_of("abc", ""), 0);
        assert_eq!(utf16_len("héllo"), 5);
        // An astral character is two UTF-16 units and one `char`.
        assert_eq!(utf16_len("🔗"), 2);
        assert_eq!(index_of("a🔗b", "b"), 3);
    }

    #[test]
    fn js_trim_keeps_next_line_and_strips_the_byte_order_mark() {
        // `str::trim()` gets both of these backwards.
        assert_eq!(js_trim("\u{85}x\u{85}"), "\u{85}x\u{85}");
        assert_eq!(js_trim("\u{feff}x\u{feff}"), "x");
        assert_eq!(js_trim("\u{a0} x \n"), "x");
    }

    #[test]
    fn utf16_substring_never_splits_an_astral_character() {
        assert_eq!(utf16_substring("abcdef", 3), "abc");
        assert_eq!(utf16_substring("ab", 30), "ab");
        // JavaScript would return "a" plus a lone high surrogate; a `str` cannot hold one.
        assert_eq!(utf16_substring("a🔗b", 2), "a");
    }

    #[test]
    fn url_resolution_covers_the_shapes_the_breadcrumb_rules_read() {
        let base = Url::parse_absolute("https://WWW.Example.com:8443/articles/hensels").unwrap();
        assert_eq!(base.host, "www.example.com");
        assert_eq!(base.path, "/articles/hensels");

        assert_eq!(base.join("../index.html").unwrap().path, "/index.html");
        assert_eq!(base.join("/blog/").unwrap().path, "/blog/");
        assert_eq!(base.join("#section").unwrap().path, "/articles/hensels");
        assert_eq!(base.join("").unwrap().path, "/articles/hensels");
        assert_eq!(
            base.join("https://other.test/x").unwrap().host,
            "other.test"
        );
        // An opaque scheme keeps its path verbatim and reports no host.
        let mailto = Url::parse_absolute("mailto:a@b.test").unwrap();
        assert_eq!(
            (mailto.host.as_str(), mailto.path.as_str()),
            ("", "a@b.test")
        );
        // A bare path is not a URL.
        assert!(Url::parse_absolute("/articles/hensels").is_none());
    }

    #[test]
    fn removes_a_table_of_contents_with_its_label_and_framing_rules() {
        let html = format!(
            r##"<body><div id="main">
                <h2>Contents</h2>
                <ul><li><a href="#one">One</a></li><li><a href="#two">Two</a></li>
                    <li><a href="#three">Three</a></li></ul>
                <hr>
                <p>{}</p>
            </div></body>"##,
            prose(1)
        );
        let doc = Document::from(html.as_str());
        let main = doc.select("#main").nodes()[0];

        remove_by_content_pattern(
            &main,
            "https://example.test/post",
            "A Title",
            "A description",
        );

        let out = doc.html();
        assert!(!out.contains("<ul"), "the anchor list must go: {out}");
        assert!(!out.contains("Contents"), "its label must go too: {out}");
        assert!(!out.contains("<hr"), "the framing rule must go: {out}");
        assert!(out.contains("quick brown fox"), "prose must survive: {out}");
    }

    #[test]
    fn social_counters_go_but_a_real_link_stays() {
        // The <a> carries an href, so it is a navigation link rather than a counter widget; the
        // bare <span> counter at the end of the content is removed.
        let html = format!(
            r#"<body><div id="main"><p>{}</p>
                <a href="/likes">9 Likes</a><span>3 Comments</span></div></body>"#,
            prose(1)
        );
        let doc = Document::from(html.as_str());
        let main = doc.select("#main").nodes()[0];

        // An empty URL makes `new URL(url)` throw upstream, which disables the two link-target
        // passes -- exactly what this case wants to isolate.
        remove_by_content_pattern(&main, "", "A Title", "A description");

        let out = doc.html();
        assert!(out.contains("9 Likes"), "href'd anchor must stay: {out}");
        assert!(!out.contains("3 Comments"), "counter must go: {out}");
    }

    /// `remove_by_content_pattern` on prose followed by `body`, on a page at `/guides/post` with no
    /// heading, so the back-link pass keeps an anchor whose container holds more than its text.
    fn after_back_link_pass(body: &str) -> String {
        let html = format!(
            r#"<body><div id="main"><p>{}</p>{body}</div></body>"#,
            prose(1)
        );
        let doc = Document::from(html.as_str());
        let main = doc.select("#main").nodes()[0];
        remove_by_content_pattern(
            &main,
            "https://example.test/guides/post",
            "A Title",
            "A description",
        );
        let out = doc.html().to_string();
        assert!(out.contains("quick brown fox"), "prose must survive: {out}");
        out
    }

    /// The back-link pass reads an anchor's container as the tree stands, not as it stood when an
    /// earlier anchor read it. Each icon link is a back link only once the links beside it have
    /// gone: until then its container holds their text, not just its own empty text. In the last
    /// three `<nav>`s a first link reads the `<nav>` before anything goes, and what goes is a link
    /// one level down (so the stale read is a grandparent's), a `<span>` breadcrumb rather than an
    /// anchor, and two `<span>` breadcrumbs that bring the `<nav>` from twelve words, a read kept as
    /// `None`, to none.
    #[test]
    fn a_back_links_container_is_read_again_after_a_removal() {
        let out = after_back_link_pass(concat!(
            r#"<nav><a href="/guides/">Up</a><a href="/guides/" class="icon1"></a></nav>"#,
            r#"<nav><a href="/elsewhere/"></a><em><a href="/guides/">Back</a></em>"#,
            r#"<a href="/guides/" class="icon2"></a></nav>"#,
            r#"<nav><a href="/elsewhere/"></a><span>Home <a href="/guides/">Top</a></span>"#,
            r#"<a href="/guides/" class="icon3"></a></nav>"#,
            r#"<nav><a href="/elsewhere/"></a><span><a href="/guides/">one two three four five six</a></span>"#,
            r#" <span><a href="/guides/">seven eight nine ten eleven twelve</a></span><a href="/guides/" class="icon4"></a></nav>"#,
        ));
        for gone in [">Up<", ">Back<", "Home", ">one two", ">seven"] {
            assert!(!out.contains(gone), "{gone} must go: {out}");
        }
        for icon in ["icon1", "icon2", "icon3", "icon4"] {
            assert!(!out.contains(icon), "{icon} must go after them: {out}");
        }
    }

    /// An anchor below an element other than the content root is a back link only when that
    /// element's text, read to `SHORT_WORDS` words, equals its own: a link or an icon link beside
    /// other text stays, a link of exactly `SHORT_WORDS` words alone in its `<nav>` goes and one of
    /// eleven is no short element, and a link directly under the content root goes without the
    /// comparison.
    #[test]
    fn an_anchor_is_a_back_link_alone_in_its_container_or_under_main() {
        let out = after_back_link_pass(concat!(
            r#"<nav><a href="/guides/">Guides</a> | <a href="/elsewhere/">Elsewhere</a>"#,
            r#"<a href="/guides/" class="icon5"></a></nav>"#,
            r#"<nav><a href="/guides/">one two three four five six seven eight nine ten</a></nav>"#,
            r#"<nav><a href="/guides/">one two three four five six seven eight nine ten eleven</a></nav>"#,
            r#"<a href="/guides/" class="bare">Up</a>"#,
        ));
        assert!(out.contains(">Guides<"), "an inline link must stay: {out}");
        assert!(
            out.contains("icon5"),
            "an icon link beside other text must stay: {out}"
        );
        assert!(
            !out.contains("nine ten<"),
            "a ten-word back link must go: {out}"
        );
        assert!(
            out.contains("ten eleven"),
            "an eleven-word link must stay: {out}"
        );
        assert!(
            !out.contains("bare"),
            "a back link under main must go: {out}"
        );
    }

    #[test]
    fn trailing_word_counts_survive_going_negative() {
        // Two SVGs inside one unbroken text run: "a<svg>b</svg><svg>c</svg>d" is one word by
        // countWords, and the SVG subtraction is two -- so the trailing total is -1. JavaScript
        // carries that; a port that reaches for `usize` panics here in debug and silently keeps
        // the whole trailing block in release.
        let html = format!(
            r#"<body><div id="main"><p>{}</p>
                <h3>Read next</h3>
                <div>a<svg>b</svg><svg>c</svg>d</div>
            </div></body>"#,
            // The trailing-thin-section rule only arms above 300 words of content.
            prose(12)
        );
        let doc = Document::from(html.as_str());
        let main = doc.select("#main").nodes()[0];

        remove_by_content_pattern(&main, "", "A Title", "A description");

        let out = doc.html();
        assert!(
            !out.contains("Read next"),
            "thin trailing section goes: {out}"
        );
        assert!(!out.contains("<svg"), "and everything under it: {out}");
        assert!(out.contains("quick brown fox"), "the article stays: {out}");
    }

    /// Under `FormulaLists::keep` step 8 keeps a short list near the content's edge whose items hold a formula: a list
    /// of congruences written in raw TeX, MediaWiki's `::` indentation around a display formula drawn by mimeTeX (the
    /// inner `<dl>`, whose text is empty and so found at the content's start), a list of WP-KaTeX formulas (a form
    /// only `convert_mathml` reads), and, with `formula_images`, MediaWiki's indentation around a QuickLaTeX image;
    /// upstream reads each as blog metadata. A short list of labels still goes.
    #[test]
    fn a_list_of_formulas_is_kept_when_asked() {
        let html = format!(
            r#"<body><div id="main">
                <ul id="congruences"><li>\(7x\equiv 8\) (mod \(15\))</li><li>\(4x\equiv 3\) (mod \(9\))</li></ul>
                <p>{}</p>
                <p>The distance is defined as follows:</p>
                <dl id="outer"><dd><dl id="inner"><dd><img src="../mimetex/?\rho_A(x,y) = \sqrt{{x}}" alt="\rho_A(x,y) = \sqrt{{x}}"></dd></dl></dd></dl>
                <p>{}</p>
                <dl id="quicklatex"><dd><img src="/wp-content/ql-cache/quicklatex.com-1f2e_l3.png" alt="F_B = m g"></dd></dl>
                <ul id="labels"><li>Posted in Algebra</li><li>Tagged primes</li></ul>
                <ul id="wpkatex"><li><span class="katex-eq" data-katex-display="false">a^2+b^2=c^2</span></li>
                    <li><span class="katex-eq" data-katex-display="false">e^{{i\pi}}+1=0</span></li></ul>
            </div></body>"#,
            prose(4),
            prose(4)
        );
        let run = |formula_lists: FormulaLists| {
            let doc = Document::from(html.as_str());
            let main = doc.select("#main").nodes()[0];
            remove_by_content_pattern_with(&main, "", "A Title", "A description", formula_lists);
            doc.html().to_string()
        };
        let upstream = run(FormulaLists::default());
        for gone in ["congruences", "inner", "quicklatex", "labels", "wpkatex"] {
            assert!(
                !upstream.contains(gone),
                "the control removes {gone}: {upstream}"
            );
        }
        let kept = run(FormulaLists {
            keep: true,
            formula_images: false,
        });
        for (id, stays) in [
            ("congruences", true),
            ("inner", true),
            ("quicklatex", false),
            ("labels", false),
            ("wpkatex", true),
        ] {
            assert_eq!(kept.contains(id), stays, "{id}: {kept}");
        }
        let with_images = run(FormulaLists {
            keep: true,
            formula_images: true,
        });
        assert!(with_images.contains("quicklatex"), "{with_images}");
        assert!(!with_images.contains("labels"), "{with_images}");
    }
}
