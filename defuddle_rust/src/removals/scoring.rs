//! Port of `src/removals/scoring.ts` -- `ContentScorer` and its module statics (lines 1-576):
//! `scoreElement`, `findBestElement`, `scoreAndRemove`, `isLikelyContent`,
//! `scoreNonContentBlock`, `isCardGrid`.
//!
//! Upstream is a class whose methods are all `static`; the two instance fields the constructor
//! stores (`doc`, `debug`) are never read by anything. It transcribes to free functions, and
//! `scoreAndRemove` keeps the name its call site uses in `defuddle.ts` (`removeLowScoring`).
//!
//! Three measurement details are load-bearing and easy to lose in a port:
//!
//! * **Scores are floating point.** `scoreElement` subtracts `imageDensity * 3` and ends with
//!   `score *= 1 - linkDensity`, so the result is fractional. Its callers then threshold on
//!   `score > 0` (`findContentByScoring`) and `bestScore > 50` (`findBestElement`), which an
//!   integer port would decide differently for every element scoring between 0 and 1 -- so
//!   [`score_element`] returns `f64`, not the `i64` that `core::Candidate::score` currently
//!   holds. `scoreNonContentBlock` only ever adds and subtracts whole numbers and is `i64`.
//! * **JavaScript regex and string semantics.** `\d`, `\w` and `\b` are ASCII-only in JavaScript
//!   and Unicode-aware in the regex crate; `String.length` counts UTF-16 code units, not bytes or
//!   codepoints; and `String.trim()` strips U+FEFF but not U+0085 -- exactly the opposite of
//!   Rust's `str::trim` on those two characters. Each is written in its JavaScript form below
//!   (`[0-9]`, `[0-9A-Za-z_]`, `(?-u:\b)`, [`utf16_len`], [`js_trim`]). Only `\s` is left
//!   Unicode-aware, which is what JavaScript does too, and which matters: `By&nbsp;Author` has to
//!   keep reading as an author attribution. The one surviving difference is `(?i)`, which folds
//!   Unicode here and ASCII in JavaScript, so `ſhare` matches `share` in this port and not
//!   upstream -- not worth spelling every month name out as a character class to avoid.
//! * **Text is concatenated without separators.** `textContent` runs adjacent elements together,
//!   so three `<h2>one two</h2>` cells count as four words, not six. Upstream's own comment on
//!   `datePattern` says as much, and [`is_card_grid`] can therefore subtract more heading words
//!   than the element has words in total -- see the note there.
//!
//! Debug plumbing (`debugRemovals`, the `logDebug` timing line) is not ported; this crate has no
//! debug channel, so [`remove_low_scoring`] returns the number of elements removed instead, as
//! `removals::hidden` does.

#[cfg(test)]
use dom_query::NodeId;
use dom_query::{Matcher, NodeRef, Selection};
use regex::Regex;
use std::borrow::Cow;
use std::sync::LazyLock;

use crate::constants::{BLOCK_ELEMENTS, FOOTNOTE_INLINE_REFERENCES, FOOTNOTE_LIST_SELECTORS};
use crate::dom::{
    class_name, closest_match, compile, contains, count_words, join_selectors, split_list,
    tag_name, IndexedTable, FOOTNOTE_INLINE_REFS, FOOTNOTE_LISTS,
};
use crate::tree_index::TreeIndex;

/// Class/id fragments that mark an element as content outright.
static CONTENT_INDICATORS: &[&str] = &[
    "admonition",
    "article",
    "content",
    "entry",
    "image",
    "img",
    "font",
    "figure",
    "figcaption",
    "pre",
    "main",
    "post",
    "story",
    "table",
];

/// Text content to test against.
static NAVIGATION_INDICATORS: &[&str] = &[
    "advertisement",
    "all rights reserved",
    "banner",
    "cookie",
    "comments",
    "copyright",
    "follow me",
    "follow us",
    "footer",
    "header",
    "homepage",
    "login",
    "menu",
    "more articles",
    "more like this",
    "most read",
    "nav",
    "navigation",
    "newsletter",
    "popular",
    "privacy",
    "recommended",
    "register",
    "related",
    "responses",
    "share",
    "sidebar",
    "sign in",
    "sign up",
    "signup",
    "social",
    "sponsored",
    "subscribe",
    "terms",
    "trending",
];

/// Classes that indicate non-content. These elements are not removed outright; they lower the
/// score.
static NON_CONTENT_PATTERNS: &[&str] = &[
    "advert",
    "ad-",
    "ads",
    "banner",
    "cookie",
    "copyright",
    "footer",
    "header",
    "homepage",
    "menu",
    "nav",
    "newsletter",
    "popular",
    "privacy",
    "recommended",
    "related",
    "rights",
    "share",
    "sidebar",
    "social",
    "sponsored",
    "subscribe",
    "terms",
    "trending",
    "widget",
];

/// Social media profile URL pattern -- used to detect author bios.
///
/// Upstream's two negative lookaheads are applied in code by [`is_social_profile`]; this is the
/// lookahead-free candidate finder. `(?i-u)` gives JavaScript's ASCII-only `\b` and `/i`.
static SOCIAL_PROFILE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r"(?i-u)\b(?:linkedin\.com/(?:in|company)/",
        r"|twitter\.com/[0-9A-Za-z_]",
        r"|x\.com/[0-9A-Za-z_]",
        r"|facebook\.com/[0-9A-Za-z_]",
        r"|instagram\.com/[0-9A-Za-z_]",
        r"|threads\.net/[0-9A-Za-z_]",
        r"|mastodon\.[0-9A-Za-z_])",
    ))
    .unwrap()
});

/// Date pattern for detecting standalone bylines -- no leading `\b` because textContent can
/// concatenate adjacent elements without whitespace.
static DATE_PATTERN: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r"(?i)(?:(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+[0-9]{1,2}",
        r"|[0-9]{1,2}(?:st|nd|rd|th)?\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*)",
    ))
    .unwrap()
});

/// Author attribution pattern -- case-sensitive "By" + capitalized name.
static BYLINE_PATTERN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?-u:\b)By\s+[A-Z]").unwrap());

/// Pre-compiled navigation indicator regexes for [`score_non_content_block`].
static NAVIGATION_INDICATOR_REGEXES: LazyLock<Vec<Regex>> = LazyLock::new(|| {
    NAVIGATION_INDICATORS
        .iter()
        .map(|indicator| {
            // Upstream: `new RegExp('\\b' + indicator.replace(/\s+/g, '\\s+') + '\\b')`. Every
            // indicator is ASCII letters and single spaces, so there is nothing to escape and
            // the whitespace rewrite is a plain space replacement. The regexes are
            // case-sensitive upstream too -- the text they are tested against is lowercased
            // first.
            let body = indicator.replace(' ', r"\s+");
            Regex::new(&format!(r"(?-u:\b){body}(?-u:\b)")).unwrap()
        })
        .collect()
});

/// Single combined regex for heading text matching in [`is_likely_content`].
///
/// Note what this one lacks: word boundaries. "Renavigate" matches, and so does "shares".
static NAVIGATION_HEADING_PATTERN: LazyLock<Regex> = LazyLock::new(|| {
    let body = NAVIGATION_INDICATORS
        .iter()
        .map(|i| i.replace(' ', r"\s+"))
        .collect::<Vec<_>>()
        .join("|");
    Regex::new(&format!("(?i){body}")).unwrap()
});

/// Table of contents heading labels -- excluded from heading wrapper protection.
static TOC_HEADING_PATTERN: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(?:table of )?contents$|^on this page$|^in this (?:article|guide|post)$")
        .unwrap()
});

/// Date pattern for content scoring (extended with year).
static CONTENT_DATE_PATTERN: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r"(?i)(?-u:\b)(?:(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*",
        r"\s+[0-9]{1,2},?\s+[0-9]{4}",
        r"|[0-9]{1,2}(?:st|nd|rd|th)?\s+",
        r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*,?\s+[0-9]{4})(?-u:\b)",
    ))
    .unwrap()
});

/// Author attribution pattern for content scoring.
static CONTENT_AUTHOR_PATTERN: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(?-u:\b)(?:by|written by|author:)\s+[A-Za-z\s]+(?-u:\b)").unwrap()
});

/// Compile a selector that is a literal in this module. A failure here is a porting bug in this
/// file, not something a document can provoke.
fn fixed(selector: &str) -> Matcher {
    compile(selector)
        .unwrap_or_else(|| panic!("scoring.rs: invalid built-in selector {selector:?}"))
}

static P: LazyLock<Matcher> = LazyLock::new(|| fixed("p"));
static A: LazyLock<Matcher> = LazyLock::new(|| fixed("a"));
static IMG: LazyLock<Matcher> = LazyLock::new(|| fixed("img"));
static LI: LazyLock<Matcher> = LazyLock::new(|| fixed("li"));
static UL: LazyLock<Matcher> = LazyLock::new(|| fixed("ul"));
static OL: LazyLock<Matcher> = LazyLock::new(|| fixed("ol"));
static TD: LazyLock<Matcher> = LazyLock::new(|| fixed("td"));
static TABLE: LazyLock<Matcher> = LazyLock::new(|| fixed("table"));
static PRE: LazyLock<Matcher> = LazyLock::new(|| fixed("pre"));
static TABLE_CELL: LazyLock<Matcher> = LazyLock::new(|| fixed("td, th"));
static EXTRACTOR_OUTPUT: LazyLock<Matcher> = LazyLock::new(|| fixed("[data-defuddle]"));
static HEADINGS: LazyLock<Matcher> = LazyLock::new(|| fixed("h1, h2, h3, h4, h5, h6"));
static CARD_HEADINGS: LazyLock<Matcher> = LazyLock::new(|| fixed("h2, h3, h4"));
static CONTENT_STRUCTURE: LazyLock<Matcher> =
    LazyLock::new(|| fixed("pre, table, figure, picture"));
static BLOCK: LazyLock<Matcher> = LazyLock::new(|| fixed(&BLOCK_ELEMENTS.join(",")));

/// Characters `String.prototype.trim` strips: WhiteSpace + LineTerminator, per ECMA-262.
///
/// Differs from Rust's `char::is_whitespace` in both directions -- U+FEFF is here and is not
/// Unicode whitespace, U+0085 is Unicode whitespace and is not here.
const JS_WHITESPACE: &[char] = &[
    '\t', '\n', '\u{b}', '\u{c}', '\r', ' ', '\u{a0}', '\u{1680}', '\u{2000}', '\u{2001}',
    '\u{2002}', '\u{2003}', '\u{2004}', '\u{2005}', '\u{2006}', '\u{2007}', '\u{2008}', '\u{2009}',
    '\u{200a}', '\u{2028}', '\u{2029}', '\u{202f}', '\u{205f}', '\u{3000}', '\u{feff}',
];

/// JavaScript's `String.prototype.trim`.
///
/// `str::trim` is not a substitute: upstream compares a heading's trimmed text against its
/// parent's, and a stray U+0085 (which Rust trims and JavaScript does not) flips that comparison
/// and with it whether the element is protected as a heading wrapper.
///
/// # Arguments
///
/// * `s` - The string to trim.
///
/// # Returns
///
/// `s` without leading and trailing JavaScript whitespace.
fn js_trim(s: &str) -> &str {
    s.trim_matches(|c| JS_WHITESPACE.contains(&c))
}

/// JavaScript's `String.prototype.length`: UTF-16 code units.
///
/// Only ever used as a ratio of two lengths, but the two can disagree: an emoji in link text
/// counts 2 here, 1 as a `char`, and 4 as bytes.
fn utf16_len(s: &str) -> usize {
    s.chars().map(char::len_utf16).sum()
}

/// JavaScript's `words || 1`, guarding the density divisions against a wordless element.
fn or_one(n: usize) -> f64 {
    if n == 0 {
        1.0
    } else {
        n as f64
    }
}

/// True for the ASCII `\w` set, which is what JavaScript's `\w` and `\b` use.
fn is_ascii_word(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

/// `element.getAttribute(name) || ''`.
fn attr_or_empty(element: &NodeRef<'_>, name: &str) -> String {
    element
        .attr(name)
        .map(|v| v.to_string())
        .unwrap_or_default()
}

/// `element.id.toLowerCase()`; an element without an id has `''`, not `null`.
fn id_lower(element: &NodeRef<'_>) -> String {
    element
        .id_attr()
        .map(|v| v.to_lowercase())
        .unwrap_or_default()
}

/// JavaScript's `parseInt(s)`: skip leading whitespace, an optional sign, read `0x`/`0X` as hex
/// and otherwise decimal digits, stop at the first character that is not one.
///
/// `None` stands for `NaN`, which reproduces upstream by construction: every comparison against
/// `NaN` is false in JavaScript, and `Option::is_some_and` on `None` is false here. Returning
/// `f64` rather than an integer keeps `width="99999999999999999999"` behaving as it does in
/// JavaScript instead of failing to parse.
fn parse_int(s: &str) -> Option<f64> {
    let trimmed = s.trim_start_matches(|c| JS_WHITESPACE.contains(&c));
    let (negative, rest) = match trimmed.strip_prefix('-') {
        Some(r) => (true, r),
        None => (false, trimmed.strip_prefix('+').unwrap_or(trimmed)),
    };
    let (radix, digits) = match rest.strip_prefix("0x").or_else(|| rest.strip_prefix("0X")) {
        Some(hex) => (16u32, hex),
        None => (10u32, rest),
    };
    let end = digits
        .find(|c: char| !c.is_digit(radix))
        .unwrap_or(digits.len());
    if end == 0 {
        return None;
    }
    let value = if radix == 10 {
        digits[..end].parse::<f64>().ok()?
    } else {
        digits[..end]
            .chars()
            .fold(0.0f64, |acc, c| acc * 16.0 + c.to_digit(16).unwrap() as f64)
    };
    Some(if negative { -value } else { value })
}

/// `element.getElementsByTagName(...)` / `element.querySelectorAll(...)`: matching descendants in
/// document order. Never the element itself, which is what both DOM APIs do.
fn descendants_matching<'a>(element: &NodeRef<'a>, matcher: &Matcher) -> Vec<NodeRef<'a>> {
    Selection::from(*element)
        .select_matcher(matcher)
        .nodes()
        .to_vec()
}

#[cfg(test)]
/// Count of [`descendants_matching`], which is all upstream wants from most of its queries.
fn count_matching(element: &NodeRef<'_>, matcher: &Matcher) -> usize {
    Selection::from(*element)
        .select_matcher(matcher)
        .nodes()
        .len()
}

#[cfg(test)]
/// `element.querySelector(sel) !== null`.
///
/// Upstream stops at the first hit; `select_matcher` collects them all. Same answer, more work --
/// avoiding it would mean holding `select_matcher_iter`'s live tree borrow across the call.
fn has_matching(element: &NodeRef<'_>, matcher: &Matcher) -> bool {
    !Selection::from(*element)
        .select_single_matcher(matcher)
        .is_empty()
}

#[cfg(test)]
/// `element.querySelector(sel)`: the first matching descendant in document order.
fn first_matching<'a>(element: &NodeRef<'a>, matcher: &Matcher) -> Option<NodeRef<'a>> {
    Selection::from(*element)
        .select_single_matcher(matcher)
        .nodes()
        .first()
        .copied()
}

/// Upstream's `socialProfilePattern` with its negative lookaheads unrolled.
///
/// The pattern excludes share-intent URLs (`twitter.com/intent/tweet`) while still matching
/// `twitter.com/intentional`, because `(?!intent\b)` only fires when a non-word character or the
/// end of the string follows `intent`. The regex crate has no lookaround, so the candidate is
/// found by regex and that one condition is checked here.
///
/// Scanning resumes one byte past a *rejected* candidate rather than past its end: a valid
/// candidate can begin inside a rejected one (`twitter.com/intent/x.com/jane`), and `find_iter`,
/// which restarts after each match, would never see it.
///
/// # Arguments
///
/// * `url` - The href to test. Both call sites lowercase it first, as upstream does.
///
/// # Returns
///
/// True when the URL points at a social media profile.
fn is_social_profile(url: &str) -> bool {
    let mut from = 0usize;
    while from <= url.len() {
        let Some(found) = SOCIAL_PROFILE.find_at(url, from) else {
            return false;
        };
        let matched = found.as_str().to_ascii_lowercase();
        let lookahead = if matched.starts_with("twitter.com/") {
            Some(("twitter.com/".len(), "intent"))
        } else if matched.starts_with("x.com/") {
            Some(("x.com/".len(), "intent"))
        } else if matched.starts_with("facebook.com/") {
            Some(("facebook.com/".len(), "share"))
        } else {
            None
        };

        let rejected = lookahead.is_some_and(|(prefix, word)| {
            let rest = url[found.start() + prefix..].to_ascii_lowercase();
            rest.strip_prefix(word)
                .is_some_and(|after| after.chars().next().is_none_or(|c| !is_ascii_word(c)))
        });
        if !rejected {
            return true;
        }

        // Every alternative starts with an ASCII letter, so this is a character boundary.
        from = found.start() + 1;
    }
    false
}

/// A scored candidate, upstream's exported `ContentScore` interface.
#[derive(Debug, Clone, Copy)]
pub struct ContentScore<'a> {
    pub score: f64,
    pub element: NodeRef<'a>,
}

/// Upstream's default `minScore` for [`find_best_element`], and the value its one caller uses.
pub const DEFAULT_MIN_SCORE: f64 = 50.0;

/// Score how strongly an element looks like article content.
///
/// A transcription of `ContentScorer.scoreElement`. Word count, paragraphs, commas, dates,
/// author lines, content-ish class names and footnote markup add; image density and nested
/// tables subtract; and link density scales the whole score down at the end rather than
/// subtracting a fixed penalty, capped at half so a link-heavy but legitimate page (a blog index)
/// is not written off.
///
/// # Arguments
///
/// * `element` - The element to score. Its entire subtree is measured.
///
/// # Returns
///
/// The score, which is fractional and may be negative.
pub fn score_element(element: &NodeRef<'_>) -> f64 {
    score_measured(element, &Measures::walk(element))
}

/// What [`score_element`] reads off an element's subtree.
#[derive(Debug, Clone, PartialEq)]
struct Measures<'t> {
    /// `textContent`.
    text: Cow<'t, str>,
    /// `countWords(text)`.
    words: usize,
    /// The commas in `text`.
    commas: usize,
    /// `text.length`, in UTF-16 code units.
    text_utf16: usize,
    /// The `p`, `img` and `table` elements below the element.
    paragraphs: usize,
    images: usize,
    nested_tables: usize,
    /// Whether an element below matches each footnote table.
    has_inline_footnote: bool,
    has_footnote_list: bool,
    /// The summed `textContent.length` of the `a` elements below.
    link_text_length: usize,
}

impl Measures<'static> {
    /// Each measure read by its own walk of the subtree, as upstream reads them.
    fn walk(element: &NodeRef<'_>) -> Self {
        let text = element.text().to_string();
        // Paragraphs, images and nested tables from one walk of the subtree rather than three.
        let found = crate::dom::select_each(element, &[&*P, &*IMG, &*TABLE]);
        Self {
            words: count_words(&text),
            commas: text.matches(',').count(),
            text_utf16: utf16_len(&text),
            paragraphs: found[0].len(),
            images: found[1].len(),
            nested_tables: found[2].len(),
            has_inline_footnote: FOOTNOTE_INLINE_REFS
                .as_ref()
                .is_some_and(|list| list.exists_below(element)),
            has_footnote_list: FOOTNOTE_LISTS
                .as_ref()
                .is_some_and(|list| list.exists_below(element)),
            link_text_length: descendants_matching(element, &A)
                .iter()
                .map(|a| utf16_len(&a.text()))
                .sum(),
            text: Cow::Owned(text),
        }
    }
}

/// [`score_element`] from the measures of `element`'s subtree.
fn score_measured(element: &NodeRef<'_>, m: &Measures<'_>) -> f64 {
    let mut score = 0.0f64;
    let text: &str = &m.text;

    // Text density
    let words = m.words;
    score += words as f64;

    // Paragraph ratio
    score += (m.paragraphs * 10) as f64;

    // Comma counting -- prose text has commas, navigation doesn't
    score += m.commas as f64;

    // Image ratio (penalize high image density)
    let image_density = m.images as f64 / or_one(words);
    score -= image_density * 3.0;

    // Position bonus (center/right elements). Upstream wraps this in a try/catch "in case we
    // can't get style"; `getAttribute` cannot throw on a DOM node and `attr` cannot fail here,
    // so there is nothing to catch. The comparisons are exact substrings, which is stricter than
    // it looks: `float:right` without the space scores nothing.
    let style = attr_or_empty(element, "style");
    let align = attr_or_empty(element, "align");
    let is_right_side =
        style.contains("float: right") || style.contains("text-align: right") || align == "right";
    if is_right_side {
        score += 5.0;
    }

    // Content indicators
    if CONTENT_DATE_PATTERN.is_match(text) {
        score += 10.0;
    }
    if CONTENT_AUTHOR_PATTERN.is_match(text) {
        score += 10.0;
    }

    // Check for common content classes/attributes
    let class_lower = class_name(element).to_lowercase();
    if class_lower.contains("content")
        || class_lower.contains("article")
        || class_lower.contains("post")
    {
        score += 15.0;
    }

    // Check for footnotes/references
    if m.has_inline_footnote {
        score += 10.0;
    }
    if m.has_footnote_list {
        score += 10.0;
    }

    // Check for nested tables (penalize)
    score -= (m.nested_tables * 5) as f64;

    // Additional scoring for table cells
    if tag_name(element) == "td" {
        if let Some(parent_table) = closest_match(element, &TABLE) {
            // Only favor cells in tables that look like old-style content layouts. An absent
            // `width` is `parseInt('0')` upstream and `None` here; both fail `> 400`.
            let table_width = parse_int(&attr_or_empty(&parent_table, "width"));
            let table_align = attr_or_empty(&parent_table, "align");
            let table_class = class_name(&parent_table).to_lowercase();
            let is_table_layout = table_width.is_some_and(|w| w > 400.0)
                || table_align == "center"
                || table_class.contains("content")
                || table_class.contains("article");

            if is_table_layout {
                // Additional checks to ensure this is likely the main content cell
                let all_cells = descendants_matching(&parent_table, &TD);
                let cell_index = all_cells.iter().position(|c| c.id == element.id);
                let is_center_cell =
                    cell_index.is_some_and(|i| i > 0 && i < all_cells.len().saturating_sub(1));
                if is_center_cell {
                    score += 10.0;
                }
            }
        }
    }

    // Link density as a multiplier -- scales the score down proportionally rather than applying
    // a fixed penalty.
    let text_length = match m.text_utf16 {
        0 => 1,
        n => n,
    };
    let link_density = (m.link_text_length as f64 / text_length as f64).min(0.5);
    score *= 1.0 - link_density;

    score
}

/// [`score_element`] for every element below one root, from one walk of it ([`TreeIndex`]).
///
/// Scoring candidates one by one walks each one's subtree six times, and the candidates nest --
/// `body`, `main`, `article`, a `.post` inside it -- so the same nodes are read again for every
/// candidate above them. The index reads each once: the element's text and its counts, and the
/// `p`, `img`, `table` and footnote matches and the link text below it.
///
/// The tree must not change while the index is in use: it describes the tree as it was walked.
pub struct ScoreIndex<'a> {
    tree: TreeIndex<'a>,
}

const P_BIT: u32 = 1;
const IMG_BIT: u32 = 2;
const TABLE_BIT: u32 = 4;
const A_BIT: u32 = 8;
const INLINE_FOOTNOTE_BIT: u32 = 16;
const FOOTNOTE_LIST_BIT: u32 = 32;

const COUNTED_BITS: u32 = P_BIT | IMG_BIT | TABLE_BIT | INLINE_FOOTNOTE_BIT | FOOTNOTE_LIST_BIT;

/// A type selector matches exactly the elements of its local name, in any namespace.
fn tag_bits(local: &str) -> u32 {
    match local {
        "p" => P_BIT,
        "img" => IMG_BIT,
        "table" => TABLE_BIT,
        "a" => A_BIT,
        _ => 0,
    }
}

/// Entry-point selectors and both footnote lists, member by member, in one [`IndexedTable`]: one
/// key lookup per element answers all three while a [`ScoreIndex`] is walked.
pub struct EntryTable {
    table: IndexedTable,
    /// How many members are entry points; the inline-reference list's members follow them.
    entries: usize,
    /// Where the inline-reference list's members end and the footnote list's begin.
    inline_end: usize,
}

impl EntryTable {
    /// The table for `entries`, in their order; `None` when one does not compile. A footnote list
    /// that does not compile whole is left out, as [`FOOTNOTE_INLINE_REFS`] and [`FOOTNOTE_LISTS`] are
    /// `None` for it.
    pub fn new(entries: &[&str]) -> Option<Self> {
        let members = |compiled: bool, table: &[&str]| -> Option<Vec<String>> {
            if !compiled {
                return Some(Vec::new());
            }
            let list = join_selectors(table);
            Some(split_list(&list)?.into_iter().map(str::to_string).collect())
        };
        let inline = members(FOOTNOTE_INLINE_REFS.is_some(), FOOTNOTE_INLINE_REFERENCES)?;
        let lists = members(FOOTNOTE_LISTS.is_some(), FOOTNOTE_LIST_SELECTORS)?;
        let mut all: Vec<&str> = entries.to_vec();
        all.extend(inline.iter().map(String::as_str));
        all.extend(lists.iter().map(String::as_str));
        Some(Self {
            table: IndexedTable::new(&all)?,
            entries: entries.len(),
            inline_end: entries.len() + inline.len(),
        })
    }
}

impl<'a> ScoreIndex<'a> {
    /// Index every element below `root` (not `root` itself), as the tree stands.
    pub fn new(root: &NodeRef<'a>) -> Self {
        let mut inline = FOOTNOTE_INLINE_REFS.as_ref().map(|list| list.tester());
        let mut lists = FOOTNOTE_LISTS.as_ref().map(|list| list.tester());
        let classify = |node: &NodeRef<'a>, local: &str| {
            let mut bits = tag_bits(local);
            if inline.as_mut().is_some_and(|test| test(node)) {
                bits |= INLINE_FOOTNOTE_BIT;
            }
            if lists.as_mut().is_some_and(|test| test(node)) {
                bits |= FOOTNOTE_LIST_BIT;
            }
            bits
        };
        Self {
            tree: TreeIndex::new(root, classify, COUNTED_BITS, A_BIT),
        }
    }

    /// [`Self::new`], and the places of the elements each entry point of `table` matches, in
    /// document order: `select_each` over the entry points, read from the same walk.
    pub fn with_entry_points(root: &NodeRef<'a>, table: &EntryTable) -> (Self, Vec<Vec<usize>>) {
        let mut test = table.table.tester();
        let mut hits = Vec::new();
        let mut found: Vec<Vec<usize>> = vec![Vec::new(); table.entries];
        // `TreeIndex::new` classifies each element once, in place order.
        let mut place = 0usize;
        let classify = |node: &NodeRef<'a>, local: &str| {
            let mut bits = tag_bits(local);
            test(node, &mut hits);
            for &i in &hits {
                if i < table.entries {
                    found[i].push(place);
                } else if i < table.inline_end {
                    bits |= INLINE_FOOTNOTE_BIT;
                } else {
                    bits |= FOOTNOTE_LIST_BIT;
                }
            }
            place += 1;
            bits
        };
        let tree = TreeIndex::new(root, classify, COUNTED_BITS, A_BIT);
        (Self { tree }, found)
    }

    /// The element at place `k`.
    pub fn node(&self, k: usize) -> NodeRef<'a> {
        self.tree.node(k)
    }

    /// [`score_element`] of the element at place `k`.
    pub fn score_at(&self, k: usize) -> f64 {
        score_measured(&self.tree.node(k), &self.measures(k))
    }

    /// `count_words(&element.text())` of the element at place `k`.
    pub fn words_at(&self, k: usize) -> usize {
        self.tree.words(k)
    }

    /// Whether the element at place `a` contains the one at place `b`, itself included.
    pub fn contains_at(&self, a: usize, b: usize) -> bool {
        self.tree.contains(a, b)
    }

    /// The place of `node`, if the walk reached it.
    pub fn place_of(&self, node: &NodeRef<'_>) -> Option<usize> {
        self.tree.place_of(node)
    }

    /// The measures of the element at place `k`.
    fn measures(&self, k: usize) -> Measures<'_> {
        let tree = &self.tree;
        Measures {
            text: Cow::Borrowed(tree.text(k)),
            words: tree.words(k),
            commas: tree.commas(k),
            text_utf16: tree.utf16(k),
            paragraphs: tree.count_below(k, P_BIT),
            images: tree.count_below(k, IMG_BIT),
            nested_tables: tree.count_below(k, TABLE_BIT),
            has_inline_footnote: tree.count_below(k, INLINE_FOOTNOTE_BIT) > 0,
            has_footnote_list: tree.count_below(k, FOOTNOTE_LIST_BIT) > 0,
            link_text_length: tree.utf16_below(k, A_BIT),
        }
    }

    /// [`score_element`], read from the index.
    pub fn score(&self, element: &NodeRef<'_>) -> f64 {
        match self.tree.place_of(element) {
            Some(k) => score_measured(element, &self.measures(k)),
            None => score_element(element),
        }
    }

    /// `count_words(&element.text())`, read from the index.
    pub fn words(&self, element: &NodeRef<'_>) -> usize {
        match self.tree.place_of(element) {
            Some(k) => self.tree.words(k),
            None => count_words(&element.text()),
        }
    }

    /// [`contains`]`(ancestor, node)`, read from the index.
    pub fn contains(&self, ancestor: &NodeRef<'_>, node: &NodeRef<'_>) -> bool {
        match (self.tree.place_of(ancestor), self.tree.place_of(node)) {
            (Some(a), Some(n)) => self.tree.contains(a, n),
            _ => contains(ancestor, node),
        }
    }
}

/// Pick the highest-scoring element, if any clears `min_score`.
///
/// Note the two quirks this keeps: the running best starts at `0`, so an element must score above
/// zero to be recorded at all (a set of uniformly negative candidates yields `None`), and the
/// threshold is applied to the winning score once at the end rather than per candidate.
///
/// # Arguments
///
/// * `elements` - Candidates to score, in the caller's order; ties go to the earliest.
/// * `min_score` - Minimum winning score. Upstream's default is [`DEFAULT_MIN_SCORE`].
///
/// # Returns
///
/// The best element, or `None` if none scored above `min_score`.
pub fn find_best_element<'a>(elements: &[NodeRef<'a>], min_score: f64) -> Option<NodeRef<'a>> {
    let mut best_element: Option<NodeRef<'a>> = None;
    let mut best_score = 0.0f64;

    for element in elements {
        let score = score_element(element);
        if score > best_score {
            best_score = score;
            best_element = Some(*element);
        }
    }

    if best_score > min_score {
        best_element
    } else {
        None
    }
}

/// Score block elements and remove the ones that are likely not content.
///
/// A transcription of `ContentScorer.scoreAndRemove`. Every `BLOCK_ELEMENTS` element under `root`
/// is scored unless it is skipped -- ancestors of the main content, anything inside a `<pre>`,
/// extractor output, anything inside a table cell, and anything [`is_likely_content`] vouches for
/// -- and those scoring below zero are removed together at the end.
///
/// # Arguments
///
/// * `root` - Subtree to scan. Upstream passes the cloned `Document`; pass `doc.root()` for that.
/// * `main_content` - The chosen content element, if known. It and its ancestors are never
///   removed, which is what keeps the pass from disconnecting the element the caller is holding.
///
/// # Returns
///
/// The number of elements removed.
pub fn remove_low_scoring(root: &NodeRef<'_>, main_content: Option<&NodeRef<'_>>) -> usize {
    // Every question below asks about an element's subtree or its ancestors, and nothing changes
    // the tree until the removals at the end: all of it is read from one index of `root`.
    let index = LowScoreIndex::new(root);
    let mut elements_to_remove: Vec<NodeRef<'_>> = Vec::new();

    for &k in index.tree.places(LS_BLOCK) {
        let k = k as usize;
        let element = index.tree.node(k);
        // Upstream re-checks `elementsToRemove.has(element)` here. It can never be true:
        // `querySelectorAll` yields each element once and the map is only written below, in this
        // same loop. Not reproduced, because a `HashSet` maintained solely to answer "no" would
        // read as though descendants of a doomed element were being skipped -- they are not.
        // They are scored and removed in their own right, exactly as upstream.

        // Skip ancestors of mainContent to avoid disconnecting it. `Node.contains` is true for
        // the node itself, so this also skips mainContent. Nothing below `root` contains it.
        if let Some(main) = main_content {
            if main.id != root.id && contains(&element, main) {
                continue;
            }
        }

        // Skip elements inside code blocks -- they are code structure, not page navigation
        if index.here_or_above(k, LS_PRE) {
            continue;
        }

        // Skip elements inside defuddle extractor output
        if index.here_or_above(k, LS_EXTRACTOR) {
            continue;
        }

        // Skip elements inside table cells -- a cell's content is structural, not a standalone
        // navigation block, and removing individual cells leaves the table malformed. The table
        // element itself is still scored as a whole, so genuine navigation tables are still
        // removed. Common-word navigation indicators such as "header" otherwise strip legitimate
        // cells (e.g. cppreference's "Defined in header <cstddef>" declaration rows, #284).
        if index.here_or_above(k, LS_CELL) {
            continue;
        }

        // Skip elements that are likely to be content
        if index.is_likely_content(k) {
            continue;
        }

        if index.score_non_content_block(k) < 0 {
            elements_to_remove.push(element);
        }
    }

    // Remove all collected elements in a single pass, as upstream does. Scoring a subtree while
    // detaching parts of it would otherwise change what later elements measure -- and here it
    // would also mean mutating the tree while its node arena is borrowed for iteration.
    for element in &elements_to_remove {
        element.remove_from_parent();
    }

    elements_to_remove.len()
}

const LS_BLOCK: u32 = 1;
const LS_PRE: u32 = 1 << 1;
const LS_EXTRACTOR: u32 = 1 << 2;
const LS_CELL: u32 = 1 << 3;
const LS_STRUCTURE: u32 = 1 << 4;
const LS_HEADING: u32 = 1 << 5;
const LS_CARD_HEADING: u32 = 1 << 6;
const LS_A: u32 = 1 << 7;
const LS_P: u32 = 1 << 8;
const LS_LI: u32 = 1 << 9;
const LS_UL: u32 = 1 << 10;
const LS_OL: u32 = 1 << 11;
const LS_IMG: u32 = 1 << 12;
const LS_FOOTNOTE_LIST: u32 = 1 << 13;

/// [`remove_low_scoring`]'s questions about every element below its root, from one walk: what
/// [`is_likely_content`] and [`score_non_content_block`] ask of an element's subtree -- its text,
/// the structure, headings, links, paragraphs, lists and images below it -- and the `closest()`
/// tests they and the loop make. Asked of each block element in turn, each reads its subtree or
/// climbs its ancestors, and the blocks nest.
struct LowScoreIndex<'a> {
    tree: TreeIndex<'a>,
    /// The bits the root or an element above it carries: `closest()` reaches them from below.
    above: u32,
}

impl<'a> LowScoreIndex<'a> {
    fn new(root: &NodeRef<'a>) -> Self {
        let mut footnote_lists = FOOTNOTE_LISTS.as_ref().map(|list| list.tester());
        // Each selector is tried only where the element carries the tag or attribute it names,
        // which every element it matches carries.
        let classify = |node: &NodeRef<'a>, local: &str| {
            let mut bits = 0;
            let mut set = |bit: u32, candidate: bool, matcher: &Matcher| {
                if candidate && node.is_match(matcher) {
                    bits |= bit;
                }
            };
            set(LS_BLOCK, BLOCK_ELEMENTS.contains(&local), &BLOCK);
            set(LS_PRE, local == "pre", &PRE);
            set(
                LS_EXTRACTOR,
                node.has_attr("data-defuddle"),
                &EXTRACTOR_OUTPUT,
            );
            set(LS_CELL, matches!(local, "td" | "th"), &TABLE_CELL);
            set(
                LS_STRUCTURE,
                matches!(local, "pre" | "table" | "figure" | "picture"),
                &CONTENT_STRUCTURE,
            );
            set(
                LS_HEADING,
                matches!(local, "h1" | "h2" | "h3" | "h4" | "h5" | "h6"),
                &HEADINGS,
            );
            set(
                LS_CARD_HEADING,
                matches!(local, "h2" | "h3" | "h4"),
                &CARD_HEADINGS,
            );
            set(LS_A, local == "a", &A);
            set(LS_P, local == "p", &P);
            set(LS_LI, local == "li", &LI);
            set(LS_UL, local == "ul", &UL);
            set(LS_OL, local == "ol", &OL);
            set(LS_IMG, local == "img", &IMG);
            if footnote_lists.as_mut().is_some_and(|test| test(node)) {
                bits |= LS_FOOTNOTE_LIST;
            }
            bits
        };
        let listed = LS_BLOCK
            | LS_STRUCTURE
            | LS_HEADING
            | LS_CARD_HEADING
            | LS_A
            | LS_P
            | LS_LI
            | LS_UL
            | LS_OL
            | LS_IMG
            | LS_FOOTNOTE_LIST;
        let tree = TreeIndex::new(root, classify, 0, LS_A).with_lists(listed);
        let mut above = 0;
        for (bit, matcher) in [
            (LS_PRE, &*PRE),
            (LS_EXTRACTOR, &*EXTRACTOR_OUTPUT),
            (LS_CELL, &*TABLE_CELL),
        ] {
            if closest_match(root, matcher).is_some() {
                above |= bit;
            }
        }
        if FOOTNOTE_LISTS
            .as_ref()
            .is_some_and(|list| list.matches_here_or_above(root))
        {
            above |= LS_FOOTNOTE_LIST;
        }
        Self { tree, above }
    }

    /// `closest(selector) !== null` for the element at place `k`.
    fn here_or_above(&self, k: usize, bit: u32) -> bool {
        self.above & bit != 0 || self.tree.here_or_above(k, bit)
    }

    /// How many elements below place `k` carry `bit`.
    fn count(&self, k: usize, bit: u32) -> usize {
        self.tree.places_below(k, bit).len()
    }

    /// [`is_likely_content`] of the element at place `k`.
    fn is_likely_content(&self, k: usize) -> bool {
        let tree = &self.tree;
        let element = tree.node(k);
        // Check if the element has a role that indicates content
        let role = attr_or_empty(&element, "role");
        if matches!(role.as_str(), "article" | "main" | "contentinfo") {
            return true;
        }

        // Check if the element has a class or id that indicates content
        let class_lower = class_name(&element).to_lowercase();
        let id = id_lower(&element);

        for indicator in CONTENT_INDICATORS {
            if class_lower.contains(indicator) || id.contains(indicator) {
                return true;
            }
        }

        // Elements containing code blocks, tables, or figures are likely content
        if self.count(k, LS_STRUCTURE) > 0 {
            return true;
        }

        let text = tree.text(k);
        let words = tree.words(k);

        // Heading wrappers -- elements whose only content is a heading tag (common in page
        // builders like Elementor). These are section headings, not widgets, even if the wrapper
        // class contains "widget". Exclude navigation headings (e.g. "Related articles") and ToC
        // labels.
        if let Some(&heading) = tree.places_below(k, LS_HEADING).first() {
            let heading_text = js_trim(tree.text(heading as usize));
            if !heading_text.is_empty() && heading_text == js_trim(text) {
                let heading_lower = heading_text.to_lowercase();
                if !NAVIGATION_HEADING_PATTERN.is_match(&heading_lower)
                    && !TOC_HEADING_PATTERN.is_match(&heading_lower)
                {
                    return true;
                }
            }
        }

        // Check for headings that signal non-content sections (e.g. "Related articles") even if
        // the element has enough text/paragraphs to otherwise look like content. Skip very large
        // elements (1000+ words) as they are likely page-level wrappers.
        if words < 1000 {
            let has_navigation_heading = tree.places_below(k, LS_HEADING).iter().any(|&h| {
                let lowered = tree.text(h as usize).to_lowercase();
                NAVIGATION_HEADING_PATTERN.is_match(js_trim(&lowered))
            });

            if has_navigation_heading {
                if words < 200 {
                    return false;
                }
                // Larger sections (e.g. card grids) are also non-content if they have high link
                // density
                let link_count = self.count(k, LS_A);
                let link_density = link_count as f64 / or_one(words);
                if link_density > 0.2 {
                    return false;
                }
            }
        }

        // Article card listing detection: blocks with many headings and images but very little
        // prose per heading are likely article card grids (e.g. "related articles", "more
        // stories"), not single-article content.
        if self.is_card_grid(k, words) {
            return false;
        }

        // Small elements containing social media profile links are likely author bios or social
        // widgets, not article content.
        if words < 80 && self.has_social_profile_link(k) {
            return false;
        }

        let paragraphs = self.count(k, LS_P);
        let list_items = self.count(k, LS_LI);
        let content_blocks = paragraphs + list_items;

        // If the element has a significant amount of text and paragraphs/list items, it's likely
        // content
        if words > 50 && content_blocks > 1 {
            return true;
        }

        // Check for elements with significant text content, even if they don't have many
        // paragraphs
        if words > 100 {
            return true;
        }

        // Check for elements with text content and some paragraphs/list items
        if words > 30 && content_blocks > 0 {
            return true;
        }

        // Prose text with sentence-ending punctuation and low link density is likely content even
        // without <p> tags (e.g. transcript segments using divs/spans)
        if words >= 10 && text.contains(['.', '?', '!']) {
            let link_count = self.count(k, LS_A);
            // No `|| 1` guard upstream, and none needed: `words >= 10`.
            let link_density = link_count as f64 / words as f64;
            if link_density < 0.1 {
                return true;
            }
        }

        false
    }

    /// Whether a link below place `k` points at a social media profile.
    fn has_social_profile_link(&self, k: usize) -> bool {
        self.tree.places_below(k, LS_A).iter().any(|&a| {
            let href = attr_or_empty(&self.tree.node(a as usize), "href").to_lowercase();
            is_social_profile(&href)
        })
    }

    /// [`score_non_content_block`] of the element at place `k`.
    fn score_non_content_block(&self, k: usize) -> i64 {
        let tree = &self.tree;
        let element = tree.node(k);
        // Skip footnote list elements and their descendants. Upstream wraps all three tests in
        // one `try`, so a selector the engine rejects skips the whole guard, as the bit never
        // being set does here.
        if self.here_or_above(k, LS_FOOTNOTE_LIST) || self.count(k, LS_FOOTNOTE_LIST) > 0 {
            return 0;
        }

        let mut score = 0i64;

        let text = tree.text(k);
        let words = tree.words(k);

        // Skip very small elements
        if words < 3 {
            return 0;
        }

        // Comma counting -- prose has commas, navigation/boilerplate doesn't. This
        // counterbalances negative signals from navigation indicators.
        score += tree.commas(k) as i64;

        let text_lower = text.to_lowercase();
        let mut indicator_matches = 0i64;
        for regex in NAVIGATION_INDICATOR_REGEXES.iter() {
            if regex.is_match(&text_lower) {
                indicator_matches += 1;
            }
        }
        score -= indicator_matches * 10;

        // Check for high link density (navigation)
        let links = self.count(k, LS_A);
        let link_density = links as f64 / or_one(words);
        if link_density > 0.5 {
            score -= 15;
        }

        // Check for high link text ratio (e.g. card groups, nav sections). Requires multiple
        // links to avoid penalizing content paragraphs that happen to be wrapped in a single link
        if links > 1 && words < 80 {
            let link_text_length = tree.utf16_below(k, LS_A);
            let total_text_length = tree.utf16(k);
            if total_text_length > 0 && link_text_length as f64 / total_text_length as f64 > 0.8 {
                score -= 15;
            }
        }

        // Check for list structure (navigation)
        let lists = self.count(k, LS_UL) + self.count(k, LS_OL);
        if lists > 0 && links > lists * 3 {
            score -= 10;
        }

        // Check for social media profile links (author bios, social widgets).
        if words < 80 && self.has_social_profile_link(k) {
            score -= 15;
        }

        // Penalize very small blocks that look like standalone author bylines with dates, e.g.
        // "By Author Name · March 4, 2026". Requires both an author attribution and a date to
        // avoid false positives.
        if words < 15 && BYLINE_PATTERN.is_match(text) && DATE_PATTERN.is_match(text) {
            score -= 10;
        }

        // Penalize blocks that look like article card grids
        if self.is_card_grid(k, words) {
            score -= 15;
        }

        // Check for specific class patterns that indicate non-content
        let class_lower = class_name(&element).to_lowercase();
        let id = id_lower(&element);

        for pattern in NON_CONTENT_PATTERNS {
            if class_lower.contains(pattern) || id.contains(pattern) {
                score -= 8;
            }
        }

        score
    }

    /// [`is_card_grid`] of the element at place `k`.
    fn is_card_grid(&self, k: usize, words: usize) -> bool {
        if !(3..500).contains(&words) {
            return false;
        }
        let headings = self.tree.places_below(k, LS_CARD_HEADING);
        if headings.len() < 3 {
            return false;
        }
        if self.count(k, LS_IMG) < 2 {
            return false;
        }
        let heading_word_count: usize = headings.iter().map(|&h| self.tree.words(h as usize)).sum();
        let prose_per_heading = (words as f64 - heading_word_count as f64) / headings.len() as f64;
        prose_per_heading < 20.0
    }
}

/// [`remove_low_scoring`] as it was before [`LowScoreIndex`], asking each element directly.
#[cfg(test)]
fn remove_low_scoring_reference(
    root: &NodeRef<'_>,
    main_content: Option<&NodeRef<'_>>,
) -> Vec<NodeId> {
    let block_elements = descendants_matching(root, &BLOCK);
    let mut elements_to_remove = Vec::new();
    for element in &block_elements {
        if let Some(main) = main_content {
            if contains(element, main) {
                continue;
            }
        }
        if closest_match(element, &PRE).is_some()
            || closest_match(element, &EXTRACTOR_OUTPUT).is_some()
            || closest_match(element, &TABLE_CELL).is_some()
        {
            continue;
        }
        if is_likely_content(element) {
            continue;
        }
        if score_non_content_block(element) < 0 {
            elements_to_remove.push(element.id);
        }
    }
    elements_to_remove
}

#[cfg(test)]
/// Whether an element is likely content, judged on structure and attributes.
///
/// Ordering is the whole algorithm: the cheap "this is definitely content" escapes run first,
/// then the "this is definitely a widget" rejections, then the text-volume thresholds. A rule
/// moved past another changes the answer for real pages.
fn is_likely_content(element: &NodeRef<'_>) -> bool {
    // Check if the element has a role that indicates content
    let role = attr_or_empty(element, "role");
    if matches!(role.as_str(), "article" | "main" | "contentinfo") {
        return true;
    }

    // Check if the element has a class or id that indicates content
    let class_lower = class_name(element).to_lowercase();
    let id = id_lower(element);

    for indicator in CONTENT_INDICATORS {
        if class_lower.contains(indicator) || id.contains(indicator) {
            return true;
        }
    }

    // Elements containing code blocks, tables, or figures are likely content
    if has_matching(element, &CONTENT_STRUCTURE) {
        return true;
    }

    let text = element.text();
    let words = count_words(&text);

    // Heading wrappers -- elements whose only content is a heading tag (common in page builders
    // like Elementor). These are section headings, not widgets, even if the wrapper class
    // contains "widget". Exclude navigation headings (e.g. "Related articles") and ToC labels.
    if let Some(heading_child) = first_matching(element, &HEADINGS) {
        let heading_raw = heading_child.text();
        let heading_text = js_trim(&heading_raw);
        if !heading_text.is_empty() && heading_text == js_trim(&text) {
            let heading_lower = heading_text.to_lowercase();
            if !NAVIGATION_HEADING_PATTERN.is_match(&heading_lower)
                && !TOC_HEADING_PATTERN.is_match(&heading_lower)
            {
                return true;
            }
        }
    }

    // Check for headings that signal non-content sections (e.g. "Related articles") even if the
    // element has enough text/paragraphs to otherwise look like content. Skip very large elements
    // (1000+ words) as they are likely page-level wrappers.
    if words < 1000 {
        let headings = descendants_matching(element, &HEADINGS);
        let mut has_navigation_heading = false;
        for heading in &headings {
            let lowered = heading.text().to_lowercase();
            if NAVIGATION_HEADING_PATTERN.is_match(js_trim(&lowered)) {
                has_navigation_heading = true;
                break;
            }
        }

        if has_navigation_heading {
            if words < 200 {
                return false;
            }
            // Larger sections (e.g. card grids) are also non-content if they have high link
            // density
            let link_count = count_matching(element, &A);
            let link_density = link_count as f64 / or_one(words);
            if link_density > 0.2 {
                return false;
            }
        }
    }

    // Article card listing detection: blocks with many headings and images but very little prose
    // per heading are likely article card grids (e.g. "related articles", "more stories"), not
    // single-article content. Also checked in `score_non_content_block` as a score penalty.
    if is_card_grid(element, words) {
        return false;
    }

    // Small elements containing social media profile links are likely author bios or social
    // widgets, not article content.
    if words < 80 {
        for link in descendants_matching(element, &A) {
            let href = attr_or_empty(&link, "href").to_lowercase();
            if is_social_profile(&href) {
                return false;
            }
        }
    }

    let paragraphs = count_matching(element, &P);
    let list_items = count_matching(element, &LI);
    let content_blocks = paragraphs + list_items;

    // If the element has a significant amount of text and paragraphs/list items, it's likely
    // content
    if words > 50 && content_blocks > 1 {
        return true;
    }

    // Check for elements with significant text content, even if they don't have many paragraphs
    if words > 100 {
        return true;
    }

    // Check for elements with text content and some paragraphs/list items
    if words > 30 && content_blocks > 0 {
        return true;
    }

    // Prose text with sentence-ending punctuation and low link density is likely content even
    // without <p> tags (e.g. transcript segments using divs/spans)
    if words >= 10 && text.contains(['.', '?', '!']) {
        let link_count = count_matching(element, &A);
        // No `|| 1` guard upstream, and none needed: `words >= 10`.
        let link_density = link_count as f64 / words as f64;
        if link_density < 0.1 {
            return true;
        }
    }

    false
}

#[cfg(test)]
/// Score a block element on how strongly it looks like *not* content.
///
/// Negative means "likely not content". Every term is a whole number, so unlike
/// [`score_element`] this arithmetic is exact.
fn score_non_content_block(element: &NodeRef<'_>) -> i64 {
    // Skip footnote list elements and their descendants. Upstream wraps all three tests in one
    // `try`, so a selector the engine rejects skips the whole guard; a `None` matcher does the
    // same here. `closest` already covers `matches`, but both are kept, as upstream.
    if let Some(footnote_list) = FOOTNOTE_LISTS.as_ref() {
        if footnote_list.matches_here_or_above(element) || footnote_list.exists_below(element) {
            return 0;
        }
    }

    let mut score = 0i64;

    let text = element.text();
    let words = count_words(&text);

    // Skip very small elements
    if words < 3 {
        return 0;
    }

    // Comma counting -- prose has commas, navigation/boilerplate doesn't. This counterbalances
    // negative signals from navigation indicators.
    let commas = text.matches(',').count();
    score += commas as i64;

    let text_lower = text.to_lowercase();
    let mut indicator_matches = 0i64;
    for regex in NAVIGATION_INDICATOR_REGEXES.iter() {
        if regex.is_match(&text_lower) {
            indicator_matches += 1;
        }
    }
    score -= indicator_matches * 10;

    // Check for high link density (navigation)
    let link_elements = descendants_matching(element, &A);
    let links = link_elements.len();
    let link_density = links as f64 / or_one(words);
    if link_density > 0.5 {
        score -= 15;
    }

    // Check for high link text ratio (e.g. card groups, nav sections). Requires multiple links to
    // avoid penalizing content paragraphs that happen to be wrapped in a single link
    if links > 1 && words < 80 {
        let link_text_length: usize = link_elements.iter().map(|a| utf16_len(&a.text())).sum();
        let total_text_length = utf16_len(&text);
        if total_text_length > 0 && link_text_length as f64 / total_text_length as f64 > 0.8 {
            score -= 15;
        }
    }

    // Check for list structure (navigation)
    let lists = count_matching(element, &UL) + count_matching(element, &OL);
    if lists > 0 && links > lists * 3 {
        score -= 10;
    }

    // Check for social media profile links (author bios, social widgets). Upstream re-queries the
    // links here; nothing has mutated the tree in between, so the collection above is reused.
    if words < 80 {
        for link in &link_elements {
            let href = attr_or_empty(link, "href").to_lowercase();
            if is_social_profile(&href) {
                score -= 15;
                break;
            }
        }
    }

    // Penalize very small blocks that look like standalone author bylines with dates, e.g.
    // "By Author Name · March 4, 2026". Requires both an author attribution and a date to avoid
    // false positives.
    if words < 15 && BYLINE_PATTERN.is_match(&text) && DATE_PATTERN.is_match(&text) {
        score -= 10;
    }

    // Penalize blocks that look like article card grids
    if is_card_grid(element, words) {
        score -= 15;
    }

    // Check for specific class patterns that indicate non-content
    let class_lower = class_name(element).to_lowercase();
    let id = id_lower(element);

    for pattern in NON_CONTENT_PATTERNS {
        if class_lower.contains(pattern) || id.contains(pattern) {
            score -= 8;
        }
    }

    score
}

#[cfg(test)]
/// Detect article card grids: blocks with 3+ headings and 2+ images but very little prose per
/// heading.
///
/// `words - headingWordCount` is signed in JavaScript and genuinely goes negative: `textContent`
/// concatenates without separators, so three `<h2>one two</h2>` cards are six heading words but
/// only four element words ("one", "twoone", "twoone", "two"). The subtraction is therefore done
/// in `f64`; in `usize` it would wrap to an enormous number and turn every such grid into
/// "not a card grid".
fn is_card_grid(element: &NodeRef<'_>, words: usize) -> bool {
    if !(3..500).contains(&words) {
        return false;
    }
    let headings = descendants_matching(element, &CARD_HEADINGS);
    if headings.len() < 3 {
        return false;
    }
    let images = count_matching(element, &IMG);
    if images < 2 {
        return false;
    }
    let heading_word_count: usize = headings.iter().map(|h| count_words(&h.text())).sum();
    let prose_per_heading = (words as f64 - heading_word_count as f64) / headings.len() as f64;
    prose_per_heading < 20.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use dom_query::Document;

    fn node<'a>(doc: &'a Document, selector: &str) -> NodeRef<'a> {
        doc.select(selector).nodes()[0]
    }

    /// Markup at each edge of the index: words joined across text nodes, CJK and control
    /// characters at slice boundaries, astral characters, commas, nested and foreign anchors,
    /// footnotes of both shapes, template contents, and text nodes left empty by an edit.
    const INDEX_EDGES: &[&str] = &[
        "<body><div><span>abc</span><span>def</span> ghi</div><p>x,y, z</p></body>",
        "<body><div>a<b>\u{3042}b</b>c<i>\u{4e00}</i>d</div><div>e\u{1}<u>f</u>\u{1f642}<s>g</s></div></body>",
        "<body><a href=x>one \u{1f642} two</a><a href=y><b>bold</b> link</a><p><a>in p</a>, after</p></body>",
        "<body><svg><a><text>svg link</text></a></svg><math><mi>x</mi></math><table><tr><td>cell, more</td></tr></table></body>",
        "<body><article><p>Text<sup id=\"fnref:1\"><a href=\"#fn:1\">1</a></sup></p><div class=\"footnotes\"><ol><li id=\"fn:1\">note</li></ol></div></article></body>",
        "<body><div><template><p>inert, text</p></template>after<img src=a><img src=b></div><!-- c, d --></body>",
        "<body>lead<div>By Jane Smith on January 5, 2024</div>trail<div>  \t </div><p></p></body>",
    ];

    /// Every element measures, scores and counts its words the same from the index as from its own
    /// walks, on defuddle's fixtures and on markup built for each edge.
    #[test]
    fn the_index_measures_every_element_as_its_walks_do() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/fixtures/defuddle");
        let mut paths: Vec<_> = std::fs::read_dir(dir)
            .expect("the upstream fixtures")
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "html"))
            .collect();
        paths.sort();
        assert!(paths.len() > 100);
        let mut pages: Vec<String> = INDEX_EDGES.iter().map(|s| s.to_string()).collect();
        pages.extend(
            paths
                .iter()
                .map(|p| std::fs::read_to_string(p).unwrap_or_default()),
        );
        let mut elements = 0usize;
        for (n, html) in pages.iter().enumerate() {
            let doc = Document::from(html.as_str());
            if n == 1 {
                // An edit can leave a text node empty, where a parse never does.
                let first = doc.select("div").nodes()[0];
                first.prepend_child(&doc.tree.new_text("").id);
                first.append_child(&doc.tree.new_text("").id);
            }
            let index = ScoreIndex::new(&doc.root());
            let all: Vec<_> = doc
                .root()
                .descendants_it()
                .filter(|e| e.is_element())
                .collect();
            for (i, element) in all.iter().enumerate() {
                let k = index
                    .place_of(element)
                    .expect("the walk reaches every element");
                let walked = Measures::walk(element);
                assert_eq!(index.measures(k), walked, "page {n}, element {i}");
                assert_eq!(
                    index.score(element).to_bits(),
                    score_element(element).to_bits(),
                    "page {n}, element {i}"
                );
                assert_eq!(index.words(element), count_words(&element.text()));
                // Containment against the element's ancestors and a spread of other elements.
                for other in all
                    .iter()
                    .step_by(1 + all.len() / 40)
                    .chain(element.ancestors(None).iter())
                {
                    assert_eq!(index.contains(other, element), contains(other, element));
                    assert_eq!(index.contains(element, other), contains(element, other));
                }
            }
            elements += all.len();
        }
        assert!(elements > 20_000, "{elements}");
    }

    /// Markup for each rule of the low-score pass: footnote lists above and below, code, extractor
    /// output and table cells above, heading wrappers and navigation headings, card grids, social
    /// links, link-dense lists, bylines with dates.
    const LOW_SCORE_EDGES: &[&str] = &[
        r#"<body><div class="footnotes"><ol><li><div>note one, two</div></li></ol></div><div><div class="footnote ol"><ol><li>x</li></ol></div>Some nav text here</div></body>"#,
        r#"<body><pre><div class="nav">menu home login</div></pre><div data-defuddle="x"><div>share subscribe now</div></div><table><tr><td><div>header menu</div></td></tr></table></body>"#,
        r#"<body><div class="widget"><h2>Section title</h2></div><div><h3>Related articles</h3><p>one two three</p><a href=a>x</a></div><div><h2>Table of contents</h2></div></body>"#,
        r#"<body><section><h2>A</h2><img src=a><h3>B</h3><img src=b><h4>C</h4><p>tiny</p></section><aside><a href="https://twitter.com/jane">Jane</a> writes here and there</aside></body>"#,
        r#"<body><nav><ul><li><a href=1>One</a></li><li><a href=2>Two</a></li><li><a href=3>Three</a></li><li><a href=4>Four</a></li></ul></nav><div>By Jane Smith on March 4, 2026</div><header>Copyright all rights reserved, privacy terms</header></body>"#,
        r#"<body><div role="main"><div class="sidebar">popular trending sponsored</div><main><article><p>Real prose, with commas, here. More prose follows.</p></article></main></div></body>"#,
    ];

    /// The low-score pass reads every answer from its index as asking each element gives it: the
    /// two predicates, the score and the `closest()` tests on every element, and the elements
    /// removed, on the fixtures and on markup for each rule, from the document root and from
    /// content roots inside it.
    #[test]
    fn the_low_score_index_answers_as_each_element_does() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/fixtures/defuddle");
        let mut paths: Vec<_> = std::fs::read_dir(dir)
            .expect("the upstream fixtures")
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "html"))
            .collect();
        paths.sort();
        let mut pages: Vec<String> = LOW_SCORE_EDGES.iter().map(|s| s.to_string()).collect();
        pages.extend(
            paths
                .iter()
                .map(|p| std::fs::read_to_string(p).unwrap_or_default()),
        );
        let (mut checked, mut removed) = (0usize, 0usize);
        for html in &pages {
            let doc = Document::from(html.as_str());
            let roots: Vec<NodeRef<'_>> = [doc.root()]
                .into_iter()
                .chain(
                    doc.select("body, main, article, [role=main], td")
                        .nodes()
                        .iter()
                        .copied(),
                )
                .collect();
            for (r, root) in roots.iter().enumerate() {
                let index = LowScoreIndex::new(root);
                for k in 0..index.tree.len() {
                    let el = index.tree.node(k);
                    assert_eq!(index.is_likely_content(k), is_likely_content(&el));
                    assert_eq!(
                        index.score_non_content_block(k),
                        score_non_content_block(&el)
                    );
                    for (bit, m) in [
                        (LS_PRE, &*PRE),
                        (LS_EXTRACTOR, &*EXTRACTOR_OUTPUT),
                        (LS_CELL, &*TABLE_CELL),
                    ] {
                        assert_eq!(index.here_or_above(k, bit), closest_match(&el, m).is_some());
                    }
                    checked += 1;
                }
                // The removals, on two copies of the page: the pass, and the reference's choice.
                let (with_pass, with_reference) =
                    (Document::from(html.as_str()), Document::from(html.as_str()));
                fn pick(d: &Document, r: usize) -> NodeRef<'_> {
                    if r == 0 {
                        d.root()
                    } else {
                        d.select("body, main, article, [role=main], td").nodes()[r - 1]
                    }
                }
                let (a, b) = (pick(&with_pass, r), pick(&with_reference, r));
                let count = remove_low_scoring(&a, Some(&a));
                let doomed = remove_low_scoring_reference(&b, Some(&b));
                assert_eq!(count, doomed.len());
                for id in &doomed {
                    with_reference
                        .tree
                        .get(id)
                        .expect("in the tree")
                        .remove_from_parent();
                }
                assert_eq!(with_pass.html(), with_reference.html());
                removed += count;
            }
        }
        assert!(checked > 30_000 && removed > 50, "{checked} {removed}");
    }

    /// An element the walk did not reach is measured by its own walks.
    #[test]
    fn the_index_falls_back_for_an_element_it_did_not_walk() {
        let doc = Document::from(
            "<body><div id=a><p>one, two</p></div><div id=b><p>three</p></div></body>",
        );
        let index = ScoreIndex::new(&node(&doc, "#a"));
        let b = node(&doc, "#b");
        assert!(index.place_of(&b).is_none());
        assert_eq!(index.score(&b).to_bits(), score_element(&b).to_bits());
        assert_eq!(index.words(&b), 1);
        let body = node(&doc, "body");
        assert!(index.contains(&body, &b));
    }

    #[test]
    fn scores_prose_above_navigation() {
        let doc = Document::from(
            r#"<body>
                <div id="art" class="post-content"><p>The vote, held on Tuesday, ended a long,
                bitter dispute between the two sides, and left the council divided.</p>
                <p>Officials said the result would stand, despite the objections.</p></div>
                <div id="nav"><a href="/a">Home</a><a href="/b">News</a><a href="/c">Sport</a></div>
            </body>"#,
        );
        let article = score_element(&node(&doc, "#art"));
        let nav = score_element(&node(&doc, "#nav"));
        assert!(article > nav + 40.0, "article {article} vs nav {nav}");
    }

    #[test]
    fn score_is_fractional_and_can_go_negative() {
        // A wordless image wrapper: `images / (words || 1) * 3` = 3, nothing to offset it. An
        // integer score would still read -3 here, but the `|| 1` guard is what keeps it finite.
        let doc = Document::from(r#"<body><div id="w"><img src="x.png"></div></body>"#);
        assert_eq!(score_element(&node(&doc, "#w")), -3.0);

        // Two images over four words: density 0.5, so 4 - 1.5 = 2.5. Truncating the score to an
        // integer would lose the half point that decides `score > 0` cases elsewhere.
        let doc = Document::from(
            r#"<body><div id="w">one two three four<img src="a"><img src="b"></div></body>"#,
        );
        assert_eq!(score_element(&node(&doc, "#w")), 2.5);
    }

    #[test]
    fn link_density_caps_the_penalty_at_half() {
        // Every character of the text is inside a link, so the raw density is 1.0 and the capped
        // multiplier is 0.5. Words 3, no other term: 3 * (1 - 0.5).
        let doc =
            Document::from(r#"<body><div id="w"><a href="/x">one two three</a></div></body>"#);
        assert_eq!(score_element(&node(&doc, "#w")), 1.5);
    }

    #[test]
    fn table_cell_bonus_needs_a_wide_table_and_a_middle_cell() {
        let wide = Document::from(
            r#"<body><table width="600"><tr><td>a</td><td id="mid">Hello there world</td>
               <td>b</td></tr></table></body>"#,
        );
        // 3 words + 10 for the centre cell of a layout table.
        assert_eq!(score_element(&node(&wide, "#mid")), 13.0);

        let narrow = Document::from(
            r#"<body><table width="300"><tr><td>a</td><td id="mid">Hello there world</td>
               <td>b</td></tr></table></body>"#,
        );
        assert_eq!(score_element(&node(&narrow, "#mid")), 3.0);

        // `parseInt("600px")` is 600, and a first or last cell never gets the bonus.
        let px = Document::from(
            r#"<body><table width="600px"><tr><td id="first">Hello there world</td>
               <td>b</td></tr></table></body>"#,
        );
        assert_eq!(score_element(&node(&px, "#first")), 3.0);
    }

    #[test]
    fn find_best_element_requires_beating_the_minimum() {
        let doc = Document::from(
            r#"<body><div id="a">one two three</div>
               <div id="b"><p>The meeting, long delayed, opened with a short, sharp exchange
               between the chair and the auditor, who had, until then, said nothing at all about
               the missing ledger entries, the unexplained transfers, or the resignation letter
               that arrived, unsigned, on a Friday.</p></div></body>"#,
        );
        let candidates = vec![node(&doc, "#a"), node(&doc, "#b")];
        let best = find_best_element(&candidates, DEFAULT_MIN_SCORE).expect("a winner");
        assert_eq!(best.id, node(&doc, "#b").id);
        // Nothing clears an unreachable threshold.
        assert!(find_best_element(&candidates, 10_000.0).is_none());
    }

    #[test]
    fn removes_a_navigation_rail_and_keeps_the_article() {
        let doc = Document::from(
            r#"<body>
                <div id="main"><p>The report, published on Monday, runs to two hundred pages.</p>
                </div>
                <div class="sidebar"><h3>Related articles</h3><ul>
                  <li><a href="/a">First story here</a></li>
                  <li><a href="/b">Second story here</a></li>
                </ul></div>
            </body>"#,
        );
        assert_eq!(remove_low_scoring(&doc.root(), None), 1);
        let html = doc.html();
        assert!(html.contains("two hundred pages"), "article must survive");
        assert!(!html.contains("Related articles"), "rail must be gone");
    }

    #[test]
    fn never_removes_the_main_content_or_its_ancestors() {
        let doc = Document::from(
            r#"<body><div class="sidebar"><h3>Related articles</h3>
               <div id="inner"><a href="/a">First story here</a>
               <a href="/b">Second story here</a></div></div></body>"#,
        );
        let inner = node(&doc, "#inner");
        assert_eq!(remove_low_scoring(&doc.root(), Some(&inner)), 0);
        assert!(doc.html().contains("Related articles"));

        // Same document, no main content to protect: the wrapper goes.
        let doc = Document::from(
            r#"<body><div class="sidebar"><h3>Related articles</h3>
               <div id="inner"><a href="/a">First story here</a>
               <a href="/b">Second story here</a></div></div></body>"#,
        );
        assert!(remove_low_scoring(&doc.root(), None) > 0);
    }

    #[test]
    fn skips_blocks_inside_pre_table_cells_and_extractor_output() {
        // The cppreference case from upstream's comment: "Defined in header <cstddef>" scores
        // -18 on its own, and would be stripped out of the declaration table were cells not
        // exempt.
        let doc = Document::from(
            r#"<body>
                <table><tr><td><div class="header-row">Defined in header cstddef here</div></td>
                </tr></table>
                <pre><div class="header-row">Defined in header cstddef here</div></pre>
                <div data-defuddle="x"><div class="header-row">Defined in header cstddef here
                </div></div>
            </body>"#,
        );
        assert_eq!(remove_low_scoring(&doc.root(), None), 0);
        assert_eq!(doc.select(".header-row").nodes().len(), 3);

        // The same block with no protective ancestor is removed.
        let bare = Document::from(
            r#"<body><div class="header-row">Defined in header cstddef here</div></body>"#,
        );
        assert_eq!(remove_low_scoring(&bare.root(), None), 1);
    }

    #[test]
    fn card_grids_survive_more_heading_words_than_element_words() {
        // The naive-port trap. `textContent` concatenates without separators, so the element has
        // four words ("one", "twoone", "twoone", "two") while its headings have six: in `usize`
        // the subtraction wraps and the grid reads as prose-heavy content.
        let doc = Document::from(
            r#"<body><div id="grid"><h2>one two</h2><h2>one two</h2><h2>one two</h2>
               <img src="a"><img src="b"></div></body>"#,
        );
        let grid = node(&doc, "#grid");
        let words = count_words(&grid.text());
        assert_eq!(words, 4, "textContent runs the headings together");
        assert!(is_card_grid(&grid, words));
        assert_eq!(score_non_content_block(&grid), -15);
    }

    #[test]
    fn heading_wrapper_protection_follows_javascript_trim() {
        // U+0085 (NEL) is whitespace to Rust and not to JavaScript. Upstream compares the
        // heading's trimmed text with the wrapper's, so the stray NEL makes them differ and the
        // wrapper loses its heading-wrapper protection -- leaving it to be scored (-16 for
        // "sidebar" and "widget") and removed. A port using `str::trim` keeps it.
        let doc = Document::from(
            "<body><div class=\"sidebar-widget\"><h2>Chapter summary and outline</h2>\u{85}\
             </div></body>",
        );
        assert_eq!(remove_low_scoring(&doc.root(), None), 1);
        assert!(!doc.html().contains("Chapter summary"));

        // Without the NEL the texts match exactly and the wrapper is protected.
        let doc = Document::from(
            r#"<body><div class="sidebar-widget"><h2>Chapter summary and outline</h2></div>
               </body>"#,
        );
        assert_eq!(remove_low_scoring(&doc.root(), None), 0);

        assert_eq!(js_trim("\u{feff} x \u{85}"), "x \u{85}");
        assert_eq!("\u{feff} x \u{85}".trim(), "\u{feff} x");
    }

    #[test]
    fn toc_and_navigation_headings_lose_wrapper_protection() {
        let doc = Document::from(
            r#"<body><div class="widget"><h2>On this page</h2></div>
               <div class="widget2"><h2>Chapter summary and outline</h2></div></body>"#,
        );
        // "On this page" is a ToC label: not protected, and scored (-8 for "widget").
        assert_eq!(remove_low_scoring(&doc.root(), None), 1);
        assert!(doc.html().contains("Chapter summary"));
    }

    #[test]
    fn social_profile_links_exclude_share_intents() {
        assert!(is_social_profile("https://twitter.com/jane"));
        assert!(is_social_profile("https://x.com/jane"));
        assert!(is_social_profile("https://linkedin.com/in/jane"));
        assert!(is_social_profile("https://mastodon.social/@jane"));
        // The lookaheads: share endpoints are not profiles.
        assert!(!is_social_profile(
            "https://twitter.com/intent/tweet?text=hi"
        ));
        assert!(!is_social_profile("https://x.com/intent/post"));
        assert!(!is_social_profile("https://facebook.com/share.php?u=x"));
        // ...but `intent` only counts as a whole word, so this *is* a profile.
        assert!(is_social_profile("https://twitter.com/intentional"));
        // A valid candidate starting inside a rejected one is still found.
        assert!(is_social_profile("https://twitter.com/intent/x.com/jane"));
        assert!(!is_social_profile("https://example.com/news/twitter"));
    }

    #[test]
    fn author_bios_are_not_content() {
        let doc = Document::from(
            r#"<body><div id="bio">Jane Roe covers transport policy.
               <a href="https://twitter.com/janeroe">Follow</a></div></body>"#,
        );
        assert!(!is_likely_content(&node(&doc, "#bio")));

        // The same block linking to a share intent is not a bio, and keeps the prose exemption
        // at the end of `isLikelyContent`: 14 words, sentence punctuation, one link.
        let doc = Document::from(
            r#"<body><div id="bio">Jane Roe covers transport policy for the paper and writes a
               weekly column. <a href="https://twitter.com/intent/tweet">Share</a></div></body>"#,
        );
        assert!(is_likely_content(&node(&doc, "#bio")));
    }

    #[test]
    fn small_elements_and_footnote_lists_score_zero() {
        let doc = Document::from(
            r#"<body><div class="nav-widget">Menu</div>
               <ol class="footnotes"><li>See the register of members, page 4, for details.</li>
               </ol>
               <div class="footnotes-wrap"><ol class="footnotes"><li>Related terms, menu,
               header.</li></ol></div></body>"#,
        );
        // One word: below the three-word floor, so no score at all despite "menu" and the class.
        assert_eq!(score_non_content_block(&node(&doc, ".nav-widget")), 0);
        // Footnote lists and anything containing or inside one are exempt.
        assert_eq!(score_non_content_block(&node(&doc, ".footnotes-wrap")), 0);
    }

    #[test]
    fn byline_penalty_needs_both_an_author_and_a_date() {
        let doc = Document::from(
            r#"<body><div id="a">By Jane Roe, March 4, 2026</div>
               <div id="b">By Jane Roe, transport correspondent</div></body>"#,
        );
        // Two commas (+2) and the byline-with-date penalty (-10). No navigation word appears, so
        // nothing else fires.
        assert_eq!(score_non_content_block(&node(&doc, "#a")), -8);
        // No date: only the comma counts.
        assert_eq!(score_non_content_block(&node(&doc, "#b")), 1);
    }

    #[test]
    fn parse_int_matches_javascript() {
        assert_eq!(parse_int("600"), Some(600.0));
        assert_eq!(parse_int("600px"), Some(600.0));
        assert_eq!(parse_int("  -12 "), Some(-12.0));
        assert_eq!(parse_int("80%"), Some(80.0));
        // `parseInt` without a radix reads an 0x prefix as hex.
        assert_eq!(parse_int("0x10"), Some(16.0));
        // NaN, which never compares true.
        assert_eq!(parse_int(""), None);
        assert_eq!(parse_int("auto"), None);
        assert_eq!(parse_int("0x"), None);
    }

    #[test]
    fn utf16_len_counts_code_units() {
        assert_eq!(utf16_len("abc"), 3);
        // Astral: one char, two UTF-16 units, four bytes.
        assert_eq!(utf16_len("🙂"), 2);
        assert_eq!("🙂".chars().count(), 1);
    }
}
