//! Port of `src/removals/content-patterns.ts` -- everything above `removeByContentPattern`
//! (lines 1-341), plus the whole of `src/content-boundary.ts` (`findContentStart`,
//! `isAboveContentStart`), which is that module's one cross-file import.
//!
//! Only [`remove_eyebrow_label`] is exported upstream and called by the pipeline directly;
//! everything else is machinery for `removeByContentPattern`, so it is `pub(crate)` rather than
//! private, and lives here so the next unit is a transcription of one function rather than two.
//!
//! `debug` / `debugRemovals` are dropped from every signature. Upstream's only use of them is to
//! push a `textPreview` string onto a log this crate does not have; no removal decision reads
//! them, so dropping them changes nothing observable about the DOM.
//!
//! Four JavaScript/Rust seams run through the whole module and are dealt with in one place each:
//!
//! * **`\b` and `\d` are ASCII in JavaScript, Unicode in `regex`** -- see [`js_regex`].
//! * **`String.prototype.trim` is not `str::trim`** -- see [`js_trim`].
//! * **`String.length` counts UTF-16 code units** -- see [`utf16_len`].
//! * **`compareDocumentPosition` does not exist** -- see [`is_above_content_start`].

use dom_query::{Matcher, NodeData, NodeRef, Selection};
use regex::Regex;
use std::borrow::Cow;
use std::sync::LazyLock;

use crate::constants::CONTENT_ELEMENT_SELECTOR;
use crate::dom::{class_name, closest_match, compile, contains, count_words, is_cjk, tag_name};
use crate::tree_index::TreeIndex;

// ---------------------------------------------------------------------------------------------
// JavaScript semantics the patterns and string tests below depend on
// ---------------------------------------------------------------------------------------------

/// Compile a pattern transcribed from JavaScript, keeping `\b` and `\d` ASCII-only.
///
/// JavaScript's `\b` is defined over `[A-Za-z0-9_]` and its `\d` over `[0-9]`; `regex` makes both
/// Unicode-aware by default. The difference is not academic on crawl data:
///
/// * `\b\d+\b` strips the year from `"2026年"` in JavaScript -- `年` is a non-word character, so
///   there is a boundary after `2026`. Under a Unicode `\b`, `年` *is* a word character, there is
///   no boundary, and nothing is stripped, so the "residual is empty" tests that gate date and
///   read-time removal never fire on CJK pages.
/// * `\d{4}[-/]\d{1,2}[-/]\d{1,2}` does not match an Arabic-Indic date such as `٢٠٢٦-٠١-٠٢` in
///   JavaScript, but a Unicode `\d` matches every `Nd` digit, so that date would read as a date
///   here and not upstream.
///
/// The rewrite is textual, which is safe only because no pattern in this module puts `\d` inside
/// a character class (`[\d...]` would become a nested group) or uses `[\b]`, JavaScript's
/// backspace escape. Both hold; check before adding a pattern.
///
/// One JavaScript/Rust difference is deliberately *not* corrected: `\s`. JavaScript's includes
/// U+FEFF and excludes U+0085, Rust's does the opposite, and `\s` does appear inside character
/// classes here, where the same textual trick would produce invalid syntax. The residue is a
/// pattern that treats a stray NEL as a separator where upstream would not.
fn js_regex(pattern: &str) -> Regex {
    let ascii = pattern
        .replace(r"\b", "(?-u:\\b)")
        .replace(r"\d", "(?-u:\\d)");
    Regex::new(&ascii).unwrap()
}

/// JavaScript's whitespace set, as used by `String.prototype.trim` and `\s`.
///
/// U+FEFF counts as whitespace in JavaScript but is not Unicode `White_Space`; U+0085 (NEL) is
/// Unicode `White_Space` but is not JavaScript whitespace. Both appear in scraped markup.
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

/// `String.prototype.trim`: like `str::trim`, but over the JavaScript whitespace set.
///
/// Used for every `textContent?.trim()` in the port. The gap that bites is U+0085: `str::trim`
/// removes it, JavaScript keeps it, so text that is empty to a naive port is a one-word label to
/// upstream -- and one-word labels get removed.
pub(crate) fn js_trim(s: &str) -> &str {
    s.trim_matches(is_js_whitespace)
}

#[cfg(test)]
/// Whether `count_words(&trimmed_text(el)) > limit`, reading no more of the text than that takes.
///
/// The loops that skip every element over a word limit read each one's whole text first, and the
/// elements they skip are the largest on the page. Here the text is streamed in document order
/// with the trim applied as it goes: leading whitespace is skipped, and a word counts once a
/// later character shows it lies inside the trimmed text -- where the trim ends is not known until
/// the text is, but anything before a character the trim keeps is inside it.
pub(crate) fn trimmed_words_exceed(el: &NodeRef<'_>, limit: usize) -> bool {
    trimmed_text_within(el, limit, false).is_none()
}

/// `(trimmed_text(el), count_words(&trimmed_text(el)))` when the count is at most `limit`, read
/// in the same pass that decides it -- or `None`, having read only as much as that took. With
/// `keep` false the text is not kept, and comes back empty.
pub(crate) fn trimmed_text_within(
    el: &NodeRef<'_>,
    limit: usize,
    keep: bool,
) -> Option<(String, usize)> {
    let mut text = String::new();
    let mut started = false;
    let mut in_word = false;
    let (mut count, mut confirmed) = (0usize, 0usize);
    for node in el.descendants_it() {
        let over = node.query_or(false, |tn| {
            let NodeData::Text { contents } = &tn.data else {
                return false;
            };
            if keep {
                text.push_str(contents);
            }
            for ch in contents.chars() {
                let kept = !is_js_whitespace(ch);
                if !started {
                    if !kept {
                        continue;
                    }
                    started = true;
                }
                // `count_words`, one character at a time.
                let c = ch as u32;
                if is_cjk(c) {
                    count += 1;
                    in_word = false;
                } else if c <= 32 {
                    in_word = false;
                } else if !in_word {
                    count += 1;
                    in_word = true;
                }
                if kept {
                    confirmed = count;
                    if confirmed > limit {
                        return true;
                    }
                }
            }
            false
        });
        if over {
            return None;
        }
    }
    let text = if keep {
        js_trim(&text).to_string()
    } else {
        String::new()
    };
    Some((text, confirmed))
}

#[cfg(test)]
fn trimmed_words_exceed_streamed(el: &NodeRef<'_>, limit: usize) -> bool {
    let mut started = false;
    let mut in_word = false;
    let (mut count, mut confirmed) = (0usize, 0usize);
    for node in el.descendants_it() {
        let over = node.query_or(false, |tn| {
            let NodeData::Text { contents } = &tn.data else {
                return false;
            };
            for ch in contents.chars() {
                let kept = !is_js_whitespace(ch);
                if !started {
                    if !kept {
                        continue;
                    }
                    started = true;
                }
                // `count_words`, one character at a time.
                let c = ch as u32;
                if is_cjk(c) {
                    count += 1;
                    in_word = false;
                } else if c <= 32 {
                    in_word = false;
                } else if !in_word {
                    count += 1;
                    in_word = true;
                }
                if kept {
                    confirmed = count;
                    if confirmed > limit {
                        return true;
                    }
                }
            }
            false
        });
        if over {
            return true;
        }
    }
    false
}

/// `String.length`: the number of UTF-16 code units, not characters or bytes.
///
/// Every `text.length` threshold upstream is a UTF-16 count, so an astral character (emoji, rare
/// CJK) counts twice. `chars().count()` would let a 21-emoji label through a `length > 40` guard
/// that upstream fails.
pub(crate) fn utf16_len(s: &str) -> usize {
    s.chars().map(char::len_utf16).sum()
}

/// Canonicalize text for title/heading comparison, porting `normalizeText` from `utils.ts`.
///
/// Folds smart quotes, dashes and ellipses to ASCII, collapses whitespace runs to one space,
/// trims and lowercases. Upstream runs six successive regex replacements; this is one pass, which
/// is equivalent because no rule's output (`' '`, `'`, `-`, `"`, `.`) is any other rule's input.
/// The `\s+` collapse subsumes upstream's separate NBSP rule, NBSP being JavaScript whitespace.
///
/// (`standardize/headings.rs` carries a private copy of this for the same reason -- `utils.ts` is
/// not ported as a module. Hoist both into a shared `utils` when one lands.)
pub(crate) fn normalize_text(text: &str) -> String {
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

// ---------------------------------------------------------------------------------------------
// DOM conveniences: the three query shapes this module uses, over a possibly-uncompilable matcher
// ---------------------------------------------------------------------------------------------

/// `Node.parentElement`: the parent, but only when it is an element.
///
/// `dom_query`'s `parent()` is `parentNode` -- for a child of the document it returns the
/// document node itself, where the browser returns `null`. Every `parentElement` walk in this
/// module terminates on that `null`.
pub(crate) fn parent_element<'a>(node: &NodeRef<'a>) -> Option<NodeRef<'a>> {
    node.parent().filter(|p| p.is_element())
}

/// `el.querySelectorAll(sel)`: descendants only, in document order.
///
/// Takes the `Option` that [`compile`] produces; a selector this engine cannot parse yields no
/// matches, the same convention `removals::selectors` uses.
pub(crate) fn query_selector_all<'a>(
    el: &NodeRef<'a>,
    matcher: &Option<Matcher>,
) -> Vec<NodeRef<'a>> {
    match matcher {
        Some(m) => Selection::from(*el).select_matcher(m).nodes().to_vec(),
        None => Vec::new(),
    }
}

/// `el.querySelector(sel)`: the first descendant match in document order, never `el` itself.
pub(crate) fn query_selector<'a>(
    el: &NodeRef<'a>,
    matcher: &Option<Matcher>,
) -> Option<NodeRef<'a>> {
    query_selector_all(el, matcher).into_iter().next()
}

/// `!!el.querySelector(sel)` -- the form most of the guards below take.
pub(crate) fn contains_match(el: &NodeRef<'_>, matcher: &Option<Matcher>) -> bool {
    !query_selector_all(el, matcher).is_empty()
}

/// `el.textContent?.trim() || ''`, the opening line of nearly every helper here.
pub(crate) fn trimmed_text(el: &NodeRef<'_>) -> String {
    js_trim(&el.text()).to_string()
}

// ---------------------------------------------------------------------------------------------
// Patterns (content-patterns.ts lines 6-36, 50-76)
// ---------------------------------------------------------------------------------------------

pub(crate) static CONTENT_DATE_PATTERN: LazyLock<Regex> = LazyLock::new(|| {
    js_regex(concat!(
        r"(?i)(?:(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2}",
        r"|\d{1,2}(?:st|nd|rd|th)?\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*",
        r"|\d{4}[-/]\d{1,2}[-/]\d{1,2})",
    ))
});

pub(crate) static RELATIVE_TIME_PATTERN: LazyLock<Regex> =
    LazyLock::new(|| js_regex(r"(?i)\b\d+\s+(?:second|minute|hour|day|week|month|year)s?\s+ago\b"));

pub(crate) static CONTENT_READ_TIME_PATTERN: LazyLock<Regex> = LazyLock::new(|| {
    js_regex(concat!(
        r"(?i)\d+\s*min(?:ute)?s?\s+read\b",
        r"|(?:read(?:ing)?\s+time)\s*:?\s*\d+\s*min(?:ute)?s?\b",
    ))
});

/// `/^\p{Lu}/u` -- a capitalized first letter, the test for "this residual word is a name".
pub(crate) static BYLINE_UPPERCASE_PATTERN: LazyLock<Regex> =
    LazyLock::new(|| js_regex(r"^\p{Lu}"));

pub(crate) static STARTS_WITH_BY_PATTERN: LazyLock<Regex> =
    LazyLock::new(|| js_regex(r"(?i)^(?:posted\s+)?by\s+\S"));

pub(crate) static METADATA_LABEL_PATTERN: LazyLock<Regex> =
    LazyLock::new(|| js_regex(r"(?i)^(?:date|published|updated|posted|from|to|subject)\s*:"));

pub(crate) static BOILERPLATE_PATTERNS: LazyLock<Vec<Regex>> = LazyLock::new(|| {
    vec![
        js_regex(concat!(
            r"(?i)^This (?:article|story|piece) ",
            r"(?:appeared|was published|originally appeared) in\b",
        )),
        js_regex(r"(?i)^A version of this (?:article|story) (?:appeared|was published) in\b"),
        js_regex(r"(?i)^Originally (?:published|appeared) (?:in|on|at)\b"),
        js_regex(r"(?i)^Any re-?use permitted\b"),
        js_regex(r"(?i)^©\s*(?:Copyright\s+)?\d{4}"),
        js_regex(r"(?i)^Comments?$"),
        js_regex(r"(?i)^Leave a (?:comment|reply)$"),
        // The one pattern upstream leaves case-sensitive; "loading..." is not matched.
        js_regex(r"^Loading\.{3}$"),
        js_regex(r"(?i)^Affiliate links\b.*\b(?:earn|commission)"),
        js_regex(r"(?i)\bRead our Comment Policy\b"),
        js_regex(r"(?i)^Thank you for (?:being part of|joining) our community\b"),
    ]
});

/// The `{0,40}` / `{0,80}` gaps count UTF-16 code units upstream and characters here, so a gap
/// padded with astral characters measures shorter for us. Left as-is: bounding it in code units
/// would mean hand-rolling the scan, and newsletter copy is not emoji-dense.
static NEWSLETTER_PATTERN: LazyLock<Regex> = LazyLock::new(|| {
    js_regex(concat!(
        r"(?i)\bsubscribe\b[\s\S]{0,40}\bnewsletter\b",
        r"|\bnewsletter\b[\s\S]{0,40}\bsubscribe\b",
        r"|\bsign[- ]up\b[\s\S]{0,80}\b(?:newsletter|email alert)",
        "|\\b(?:don[\u{2019}']?t (?:want to )?miss|never miss)\\b[\\s\\S]{0,80}",
        r"\b(?:latest|best|exclusive|reports?|updates?|source)",
    ))
});

pub(crate) static SOCIAL_COUNTER_PATTERN: LazyLock<Regex> = LazyLock::new(|| {
    js_regex(r"(?i)^\d+\s+(?:Likes?|Comments?|Shares?|Retweets?|Reposts?|Restacks?)$")
});

pub(crate) static TIMEZONE_WIDGET_PATTERN: LazyLock<Regex> =
    LazyLock::new(|| js_regex(r"(?i)^current time in$"));

pub(crate) static PINNED_LABEL_PATTERN: LazyLock<Regex> =
    LazyLock::new(|| js_regex(r"(?i)^pinned$"));

pub(crate) static AUTHOR_CONTACT_LABEL_PATTERN: LazyLock<Regex> =
    LazyLock::new(|| js_regex(r"(?i)^(?:written by|(?:author|contact|reporter|correspondent)s?)$"));

pub(crate) static SHARE_AUTHOR_LABEL: LazyLock<Regex> =
    LazyLock::new(|| js_regex(r"(?i)^(?:share|follow|authors?|written\s+by)$"));

/// `CONTENT_ELEMENT_SELECTOR` minus `img`/`picture` -- author avatars are common in metadata
/// widgets. Upstream's `.replace(/img, picture, /, '')` has no `g` flag, hence `replacen(.., 1)`.
pub(crate) static CONTENT_ELEMENT_NO_IMG: LazyLock<Option<Matcher>> =
    LazyLock::new(|| compile(&CONTENT_ELEMENT_SELECTOR.replacen("img, picture, ", "", 1)));

pub(crate) static CONTENT_ELEMENT: LazyLock<Option<Matcher>> =
    LazyLock::new(|| compile(CONTENT_ELEMENT_SELECTOR));

/// Upstream's `/[\w.-]+@[\w.-]+\.\w+/`, with `\w` spelled out.
///
/// [`js_regex`] cannot rewrite a `\w` that sits inside a character class, and JavaScript's `\w`
/// is `[A-Za-z0-9_]` while Rust's matches any Unicode word character -- which would make this
/// pattern find "emails" in accented text that upstream does not.
pub(crate) static EMAIL_PATTERN: LazyLock<Regex> =
    LazyLock::new(|| js_regex(r"[A-Za-z0-9_.-]+@[A-Za-z0-9_.-]+\.[A-Za-z0-9_]+"));

/// Note the separator class holds U+2011 (non-breaking hyphen) and U+2013 (en dash) as well as
/// the ASCII hyphen; scraped phone numbers use all three.
pub(crate) static PHONE_PATTERN: LazyLock<Regex> = LazyLock::new(|| {
    js_regex(concat!(
        "\\(?\\d{3}\\)?[\\s.\u{2011}\u{2013}\\-]?",
        "\\d{3}[\\s.\u{2011}\u{2013}\\-]?\\d{4}",
    ))
});

static HEADING: LazyLock<Option<Matcher>> = LazyLock::new(|| compile("h1, h2, h3, h4, h5, h6"));

/// Upstream's `/^H[1-6]$/` against `tagName`, which is uppercase in the DOM.
///
/// `crate::dom::tag_name` is lowercase, so the test is spelled over lowercase names; a regex for
/// six fixed strings would be slower and no clearer.
pub(crate) fn is_heading_tag(tag: &str) -> bool {
    matches!(tag, "h1" | "h2" | "h3" | "h4" | "h5" | "h6")
}

/// True when `el` is a heading or contains one.
pub(crate) fn is_or_contains_heading(el: &NodeRef<'_>) -> bool {
    is_heading_tag(&tag_name(el)) || contains_match(el, &HEADING)
}

static CAMEL_CASE_BOUNDARY: LazyLock<Regex> = LazyLock::new(|| js_regex(r"([a-z])([A-Z])"));

/// True when `el` is a newsletter signup block of at most `max_words` words.
///
/// Runs the text through a camelCase splitter first: markup like `<b>Subscribe</b><i>Newsletter`
/// yields `textContent` with no space at the seam, and the pattern is written with `\b`
/// boundaries. Note the word-count gate applies to the *raw* text, so a single run-together word
/// is rejected before the splitter ever sees it -- upstream's order, kept.
pub(crate) fn is_newsletter_element(el: &NodeRef<'_>, max_words: usize) -> bool {
    let Some((text, words)) = trimmed_text_within(el, max_words, true) else {
        return false;
    };
    if words < 2 || words > max_words {
        return false;
    }
    // `querySelector` would do: only whether one exists matters.
    if CONTENT_ELEMENT
        .as_ref()
        .is_some_and(|m| !Selection::from(*el).select_single_matcher(m).is_empty())
    {
        return false;
    }
    let normalized = CAMEL_CASE_BOUNDARY
        .replace_all(&text, "${1} ${2}")
        .replace(['\u{2018}', '\u{2019}'], "'");
    NEWSLETTER_PATTERN.is_match(&normalized)
}

pub(crate) static RELATED_HEADING_PATTERN: LazyLock<Regex> = LazyLock::new(|| {
    js_regex(concat!(
        r"(?i)^(?:related (?:posts?|articles?|content|stories|reads?|reading)",
        r"|you (?:might|may|could) (?:also )?(?:like|enjoy|be interested in)",
        r"|read (?:next|more|also)|further reading|see also",
        r"|more (?:from .*|from|articles?|posts?|like this)",
        r"|more to (?:read|explore)|explore more|about (?:the )?author",
        r"|latest (?:news|events?|posts?|articles?|stories)",
        r"(?:\s*[&+]\s*(?:news|events?|posts?|articles?|stories))?)$",
    ))
});

/// CTA headings that are never real content -- safe to remove even as direct children.
pub(crate) static CTA_HEADING_PATTERN: LazyLock<Regex> = LazyLock::new(|| {
    js_regex(concat!(
        r"(?i)^(?:subscribe|sign up|follow us|share this|stay (?:updated|connected)",
        r"|join (?:us|our)",
        r"|search (?:the |our )?(?:site|blog|archives?|newsroom|website|catalog|store|shop",
        r"|database))$",
    ))
});

pub(crate) static RELATED_INTRO_PATTERN: LazyLock<Regex> =
    LazyLock::new(|| js_regex(r"(?i)^for more (?:on|about)\b"));

/// Shared date/number patterns for stripping metadata text.
pub(crate) static METADATA_STRIP_BASE: LazyLock<Vec<Regex>> = LazyLock::new(|| {
    vec![
        js_regex(concat!(
            r"(?i)\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?",
            r"|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\b",
        )),
        js_regex(concat!(
            r"(?i)\b(?:Mon(?:day)?|Tue(?:s(?:day)?)?|Wed(?:nesday)?|Thu(?:rs(?:day)?)?",
            r"|Fri(?:day)?|Sat(?:urday)?|Sun(?:day)?)\b",
        )),
        js_regex(r"\b\d+(?:st|nd|rd|th)?\b"),
        js_regex(r"\d{4}[-/]\d{1,2}[-/]\d{1,2}"),
    ]
});

/// Read-time: strip everything including whitespace (expect empty residual).
pub(crate) static READ_TIME_STRIP_PATTERNS: LazyLock<Vec<Regex>> = LazyLock::new(|| {
    let mut patterns = clone_patterns(&METADATA_STRIP_BASE);
    patterns.push(js_regex(r"(?i)\bmin(?:ute)?s?\b"));
    patterns.push(js_regex(r"(?i)\bread(?:ing)?\b"));
    patterns.push(js_regex(r"(?i)\btime\b"));
    patterns.push(js_regex(r"(?i)\bestimated\b"));
    patterns.push(js_regex(r"[/|·•—–\-,:.\s]+"));
    patterns
});

/// Byline: preserve spaces so name words can be split.
pub(crate) static BYLINE_STRIP_PATTERNS: LazyLock<Vec<Regex>> = LazyLock::new(|| {
    let mut patterns = clone_patterns(&METADATA_STRIP_BASE);
    patterns.push(js_regex(r"(?i)\bby\b"));
    patterns.push(js_regex(r"[/|·•—–\-,]+"));
    patterns
});

/// Upstream's `[...METADATA_STRIP_BASE, ...]` spread. Runs once per process inside a `LazyLock`,
/// so copying the compiled patterns rather than sharing them costs nothing that matters.
fn clone_patterns(base: &[Regex]) -> Vec<Regex> {
    base.to_vec()
}

/// Apply a strip table in order, as upstream's `patterns.reduce((t, p) => t.replace(p, ''), text)`.
///
/// Every pattern in these tables carries the `g` flag, so each is a `replace_all`.
// Unused for now: written by one agent, re-implemented locally by another during the
// parallel port. Kept rather than deleted because the remaining passes are likely to want it.
#[allow(dead_code)]
pub(crate) fn strip_all(patterns: &[Regex], text: &str) -> String {
    let mut out = text.to_string();
    for pattern in patterns {
        out = pattern.replace_all(&out, "").into_owned();
    }
    out
}

// ---------------------------------------------------------------------------------------------
// content-boundary.ts -- findContentStart / isAboveContentStart
// ---------------------------------------------------------------------------------------------

/// `DATE_PATTERN` in `content-boundary.ts`, byte-identical to `CONTENT_DATE_PATTERN` in
/// `content-patterns.ts`. Kept as two statics so each traces back to the file it came from --
/// upstream duplicates it, and merging them here would hide a future divergence.
static BOUNDARY_DATE_PATTERN: LazyLock<Regex> = LazyLock::new(|| {
    js_regex(concat!(
        r"(?i)(?:(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2}",
        r"|\d{1,2}(?:st|nd|rd|th)?\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*",
        r"|\d{4}[-/]\d{1,2}[-/]\d{1,2})",
    ))
});
static BOUNDARY_BYLINE_PATTERN: LazyLock<Regex> = LazyLock::new(|| js_regex(r"(?i)^by\s+\S"));
static SENTENCE_PUNCT: LazyLock<Regex> = LazyLock::new(|| js_regex(r"[.!?]"));
/// Case-sensitive, as upstream: `isHidden`, `isHidden-md`, `is-hidden`.
static HIDDEN_CLASS_RE: LazyLock<Regex> =
    LazyLock::new(|| js_regex(r"\b(?:isHidden(?:-[A-Za-z0-9_]+)?|is-hidden)\b"));

const CANDIDATE_TAGS: [&str; 6] = ["p", "div", "section", "article", "blockquote", "font"];
/// Leaf-like candidates are preferred over container candidates so a top-level wrapper whose
/// textContent happens to qualify doesn't outvote the real paragraph.
const LEAF_CANDIDATE_TAGS: [&str; 3] = ["p", "blockquote", "font"];

static DIALOG: LazyLock<Option<Matcher>> =
    LazyLock::new(|| compile(r#"[role="dialog"], [role="alertdialog"]"#));
static SKIP_ANCESTOR: LazyLock<Option<Matcher>> = LazyLock::new(|| {
    compile(r#"aside, nav, header, footer, form, [role="dialog"], [role="alertdialog"]"#)
});
static SCRIPT_OR_STYLE: LazyLock<Option<Matcher>> = LazyLock::new(|| compile("script, style"));
static PARAGRAPH: LazyLock<Option<Matcher>> = LazyLock::new(|| compile("p"));
static ANCHOR: LazyLock<Option<Matcher>> = LazyLock::new(|| compile("a"));
static H1_OR_H2: LazyLock<Option<Matcher>> = LazyLock::new(|| compile("h1, h2"));

const PROSE_MIN_WORDS: usize = 7;

#[cfg(test)]
fn find_title_element<'a>(main_content: &NodeRef<'a>, title: &str) -> Option<NodeRef<'a>> {
    let normalized_title = normalize_text(title);
    if normalized_title.is_empty() {
        return None;
    }
    query_selector_all(main_content, &H1_OR_H2)
        .into_iter()
        .find(|h| normalize_text(&h.text()) == normalized_title)
}

#[cfg(test)]
/// Summed length of every descendant anchor's text, in UTF-16 code units.
///
/// Compared against `text.length` upstream, so it must be measured the same way.
fn link_text_length(el: &NodeRef<'_>) -> usize {
    query_selector_all(el, &ANCHOR)
        .iter()
        .map(|a| utf16_len(&a.text()))
        .sum()
}

#[cfg(test)]
fn is_prose_block(el: &NodeRef<'_>) -> bool {
    // Upstream's `!el.tagName` guard: a TreeWalker with SHOW_ELEMENT never yields a non-element,
    // but `isProseBlock` is also called on `children` members, so the check stays.
    if !el.is_element() {
        return false;
    }
    let tag = tag_name(el);
    if !CANDIDATE_TAGS.contains(&tag.as_str()) {
        return false;
    }
    if SKIP_ANCESTOR
        .as_ref()
        .is_some_and(|m| closest_match(el, m).is_some())
    {
        return false;
    }
    if HIDDEN_CLASS_RE.is_match(&class_name(el)) {
        return false;
    }
    // A dialog inside the subtree pollutes the element's textContent with modal copy; a
    // script/style descendant pollutes it with source code.
    if contains_match(el, &DIALOG) {
        return false;
    }
    if contains_match(el, &SCRIPT_OR_STYLE) {
        return false;
    }

    let raw = el.text();
    let text = js_trim(&raw);
    if text.is_empty() {
        return false;
    }
    let words = count_words(text);
    if words < PROSE_MIN_WORDS {
        return false;
    }
    if !SENTENCE_PUNCT.is_match(text) {
        return false;
    }
    // "By Jane Smith, reporter" -- a short text starting with "By" is a byline. Real prose that
    // happens to start with "By" tends to be longer.
    if BOUNDARY_BYLINE_PATTERN.is_match(text) && words < 15 {
        return false;
    }
    if BOUNDARY_DATE_PATTERN.is_match(text) && words < 20 {
        return false;
    }
    if link_text_length(el) as f64 > utf16_len(text) as f64 * 0.7 {
        return false;
    }
    // A DIV whose text comes from spans/labels (cookie banners, button groups) can pass the
    // word-count bar without actually containing article prose.
    if tag == "div" && !contains_match(el, &PARAGRAPH) {
        return false;
    }

    true
}

#[cfg(test)]
/// One forward pass in document order from `start` (exclusive), or from the top when `None`.
///
/// Upstream drives a `TreeWalker` rooted at `main_content` with `currentNode` set to the title
/// element. `descendants()` is the same pre-order sequence, so "everything after `start`" is a
/// slice of it; materializing the list costs one allocation and removes the need for a walker.
fn scan_for_prose_start<'a>(
    main_content: &NodeRef<'a>,
    start: Option<NodeRef<'a>>,
) -> Option<NodeRef<'a>> {
    let elements: Vec<NodeRef<'a>> = main_content
        .descendants()
        .into_iter()
        .filter(|n| n.is_element())
        .collect();
    let begin = match start {
        Some(s) => elements
            .iter()
            .position(|n| n.id == s.id)
            .map_or(0, |i| i + 1),
        None => 0,
    };

    let mut leaf_hit = None;
    let mut container_hit = None;
    for el in &elements[begin.min(elements.len())..] {
        if is_prose_block(el) {
            if LEAF_CANDIDATE_TAGS.contains(&tag_name(el).as_str()) {
                leaf_hit = Some(*el);
                break;
            }
            if container_hit.is_none() {
                container_hit = Some(*el);
            }
        }
    }

    if leaf_hit.is_some() {
        return leaf_hit;
    }
    let container_hit = container_hit?;

    // Drill down through wrapper containers to find the most specific qualifying block. At each
    // level, if exactly one child qualifies, descend into it. Stop when multiple children qualify
    // (the content area has been reached) or none do.
    let mut result = container_hit;
    loop {
        let mut qualifying_child = None;
        let mut multiple = false;
        for child in result.element_children() {
            if is_prose_block(&child) {
                if qualifying_child.is_some() {
                    multiple = true;
                    break;
                }
                qualifying_child = Some(child);
            }
        }
        match qualifying_child {
            Some(child) if !multiple => result = child,
            _ => break,
        }
    }
    Some(result)
}

/// Score-based candidate for "this element is the start of the prose body."
///
/// Anchors on the title (an `h1`/`h2` whose normalized text equals the normalized page title) if
/// present, then walks forward in document order for the first prose-length block -- a DOM-shape
/// proxy for "here is where the article actually begins", replacing ad-hoc byte-offset checks
/// like `contentText.indexOf(text) < 300`.
///
/// Returns `None` when no candidate qualifies; callers should treat that as "no signal" rather
/// than a removal opportunity.
///
/// Every question [`is_prose_block`] asks an element -- its text, the dialogs, scripts, paragraphs
/// and link text below it, a skipped container above it -- is read from one [`TreeIndex`] of
/// `main_content`: asked of each element in turn, each read the element's whole subtree, and the
/// wrappers above the first paragraph each read nearly all of it. Nothing here changes the tree.
pub(crate) fn find_content_start<'a>(
    main_content: &NodeRef<'a>,
    title: &str,
) -> Option<NodeRef<'a>> {
    let index = ProseIndex::new(main_content);
    let title_el = index.title_place(title);
    if let Some(found) = index.scan(title_el) {
        return Some(index.tree.node(found));
    }
    // Upstream recurses as `findContentStart(mainContent, '')`, which re-runs with no anchor --
    // and cannot recurse again, because an empty title finds no title element. Unrolled.
    if title_el.is_some() {
        return index.scan(None).map(|k| index.tree.node(k));
    }
    None
}

const PROSE_P: u32 = 1;
const PROSE_A: u32 = 2;
const PROSE_SCRIPT: u32 = 4;
const PROSE_DIALOG: u32 = 8;
const PROSE_SKIP: u32 = 16;
const PROSE_HEADING: u32 = 32;

/// [`find_content_start`]'s view of `main_content`: each element classified once, in one walk.
struct ProseIndex<'a> {
    tree: TreeIndex<'a>,
    /// Whether `main_content` or an element above it matches `SKIP_ANCESTOR`, which `closest()`
    /// reaches from every element below.
    skipped_from_above: bool,
}

impl<'a> ProseIndex<'a> {
    fn new(main_content: &NodeRef<'a>) -> Self {
        let has = |m: &Option<Matcher>| m.is_some();
        let matches =
            |node: &NodeRef<'_>, m: &Option<Matcher>| m.as_ref().is_some_and(|m| node.is_match(m));
        // Each selector is tried only where the element carries a tag or attribute it names,
        // which every element it matches carries: type selectors match exactly their local name.
        let classify = |node: &NodeRef<'a>, local: &str| {
            let mut bits = 0;
            match local {
                "p" if has(&PARAGRAPH) => bits |= PROSE_P,
                "a" if has(&ANCHOR) => bits |= PROSE_A,
                "script" | "style" if matches(node, &SCRIPT_OR_STYLE) => bits |= PROSE_SCRIPT,
                "h1" | "h2" if matches(node, &H1_OR_H2) => bits |= PROSE_HEADING,
                _ => {}
            }
            let role = node.has_attr("role");
            if role && matches(node, &DIALOG) {
                bits |= PROSE_DIALOG;
            }
            if (role || matches!(local, "aside" | "nav" | "header" | "footer" | "form"))
                && matches(node, &SKIP_ANCESTOR)
            {
                bits |= PROSE_SKIP;
            }
            bits
        };
        Self {
            tree: TreeIndex::new(
                main_content,
                classify,
                PROSE_P | PROSE_SCRIPT | PROSE_DIALOG,
                PROSE_A,
            ),
            skipped_from_above: SKIP_ANCESTOR
                .as_ref()
                .is_some_and(|m| closest_match(main_content, m).is_some()),
        }
    }

    /// [`find_title_element`]'s answer, as a place.
    fn title_place(&self, title: &str) -> Option<usize> {
        let normalized_title = normalize_text(title);
        if normalized_title.is_empty() {
            return None;
        }
        (0..self.tree.len()).find(|&k| {
            self.tree.bits(k) & PROSE_HEADING != 0
                && normalize_text(self.tree.text(k)) == normalized_title
        })
    }

    /// [`tag_name`] of the element at place `k`.
    fn tag(&self, k: usize) -> Cow<'_, str> {
        let name = self.tree.name(k);
        if name
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
        {
            Cow::Borrowed(name)
        } else {
            Cow::Owned(name.to_lowercase())
        }
    }

    /// [`is_prose_block`] of the element at place `k`.
    fn is_prose_block(&self, k: usize) -> bool {
        let tree = &self.tree;
        let tag = self.tag(k);
        if !CANDIDATE_TAGS.contains(&tag.as_ref()) {
            return false;
        }
        if self.skipped_from_above || tree.here_or_above(k, PROSE_SKIP) {
            return false;
        }
        if HIDDEN_CLASS_RE.is_match(&class_name(&tree.node(k))) {
            return false;
        }
        if tree.count_below(k, PROSE_DIALOG) > 0 || tree.count_below(k, PROSE_SCRIPT) > 0 {
            return false;
        }
        let text = js_trim(tree.text(k));
        if text.is_empty() {
            return false;
        }
        let words = count_words(text);
        if words < PROSE_MIN_WORDS {
            return false;
        }
        if !SENTENCE_PUNCT.is_match(text) {
            return false;
        }
        if BOUNDARY_BYLINE_PATTERN.is_match(text) && words < 15 {
            return false;
        }
        if BOUNDARY_DATE_PATTERN.is_match(text) && words < 20 {
            return false;
        }
        if tree.utf16_below(k, PROSE_A) as f64 > utf16_len(text) as f64 * 0.7 {
            return false;
        }
        if tag == "div" && tree.count_below(k, PROSE_P) == 0 {
            return false;
        }
        true
    }

    /// [`scan_for_prose_start`] from the place after `start`, or from the top.
    fn scan(&self, start: Option<usize>) -> Option<usize> {
        let begin = start.map_or(0, |k| k + 1);
        let mut leaf_hit = None;
        let mut container_hit = None;
        for k in begin..self.tree.len() {
            if self.is_prose_block(k) {
                if LEAF_CANDIDATE_TAGS.contains(&self.tag(k).as_ref()) {
                    leaf_hit = Some(k);
                    break;
                }
                if container_hit.is_none() {
                    container_hit = Some(k);
                }
            }
        }
        if leaf_hit.is_some() {
            return leaf_hit;
        }
        let mut result = container_hit?;
        loop {
            let mut qualifying_child = None;
            let mut multiple = false;
            for child in self.tree.children(result) {
                if self.is_prose_block(child) {
                    if qualifying_child.is_some() {
                        multiple = true;
                        break;
                    }
                    qualifying_child = Some(child);
                }
            }
            match qualifying_child {
                Some(child) if !multiple => result = child,
                _ => break,
            }
        }
        Some(result)
    }
}

/// [`find_content_start`] as it was before [`ProseIndex`], asking each element directly.
#[cfg(test)]
pub(crate) fn find_content_start_reference<'a>(
    main_content: &NodeRef<'a>,
    title: &str,
) -> Option<NodeRef<'a>> {
    let title_el = find_title_element(main_content, title);
    if let Some(found) = scan_for_prose_start(main_content, title_el) {
        return Some(found);
    }
    if title_el.is_some() {
        return scan_for_prose_start(main_content, None);
    }
    None
}

/// True when `el` is positioned strictly before `boundary` in document order.
///
/// Safe when `boundary` is `None` (returns false -- treat as "don't know").
///
/// Upstream reads bits out of `compareDocumentPosition`, which `dom_query` has no equivalent for,
/// so this compares ancestor chains instead. The three results that matter are reproduced
/// exactly: a detached node on either side is `DOCUMENT_POSITION_DISCONNECTED` and returns false;
/// a `boundary` *inside* `el` sets `CONTAINED_BY | FOLLOWING`, so `el` counts as above it; and an
/// `el` inside `boundary` sets `CONTAINS | PRECEDING`, so it does not. Both fall out of a plain
/// pre-order comparison, which is what this is.
pub(crate) fn is_above_content_start(el: &NodeRef<'_>, boundary: Option<&NodeRef<'_>>) -> bool {
    let Some(boundary) = boundary else {
        return false;
    };
    if el.id == boundary.id {
        return false;
    }

    let el_chain = self_and_ancestors_root_first(el);
    let boundary_chain = self_and_ancestors_root_first(boundary);
    // Different tree roots: one of the two has been removed from the document.
    if el_chain[0].id != boundary_chain[0].id {
        return false;
    }

    let mut i = 0;
    while i < el_chain.len() && i < boundary_chain.len() && el_chain[i].id == boundary_chain[i].id {
        i += 1;
    }
    if i == el_chain.len() {
        return true; // boundary is a descendant of el
    }
    if i == boundary_chain.len() {
        return false; // el is a descendant of boundary
    }

    // The chains diverge under a common parent; whichever branch comes first in child order is
    // first in document order.
    let common_parent = el_chain[i - 1];
    for child in common_parent.children() {
        if child.id == el_chain[i].id {
            return true;
        }
        if child.id == boundary_chain[i].id {
            return false;
        }
    }
    false
}

/// `[root, ..., parent, node]` -- `ancestors()` is nearest-first and excludes the node itself.
fn self_and_ancestors_root_first<'a>(node: &NodeRef<'a>) -> Vec<NodeRef<'a>> {
    let mut chain = node.ancestors(None);
    chain.reverse();
    chain.push(*node);
    chain
}

// ---------------------------------------------------------------------------------------------
// content-patterns.ts -- the structural helpers (lines 80-305)
// ---------------------------------------------------------------------------------------------

/// Upstream's default for `hasFollowingProse`'s `minWords`; no call site overrides it.
// Unused for now: written by one agent, re-implemented locally by another during the
// parallel port. Kept rather than deleted because the remaining passes are likely to want it.
#[allow(dead_code)]
pub(crate) const FOLLOWING_PROSE_MIN_WORDS: usize = 25;

/// True when a following sibling of `el` contains a paragraph of article prose, meaning `el` is
/// embedded mid-article rather than trailing it.
///
/// Note that the descendant scan runs even for a sibling that is itself a `p`: upstream's early
/// `return true` only fires when that `p` is long enough, and otherwise falls through to
/// `querySelectorAll('p')` on it. Faithful, and only observable for nested paragraphs.
pub(crate) fn has_following_prose(el: &NodeRef<'_>, min_words: usize) -> bool {
    let mut sibling = el.next_element_sibling();
    while let Some(sib) = sibling {
        if tag_name(&sib) == "p" && count_words(&sib.text()) >= min_words {
            return true;
        }
        for p in query_selector_all(&sib, &PARAGRAPH) {
            if count_words(&p.text()) >= min_words {
                return true;
            }
        }
        sibling = sib.next_element_sibling();
    }
    false
}

/// Words of article prose appearing before `el` in document order.
///
/// Used when an element has no text of its own to locate within the content string.
pub(crate) fn preceding_prose_words(el: &NodeRef<'_>, main_content: &NodeRef<'_>) -> usize {
    let mut words = 0;
    let mut node = Some(*el);
    while let Some(current) = node {
        if current.id == main_content.id {
            break;
        }
        let mut sibling = current.prev_element_sibling();
        while let Some(sib) = sibling {
            if tag_name(&sib) == "p" {
                words += count_words(&sib.text());
            } else {
                for p in query_selector_all(&sib, &PARAGRAPH) {
                    words += count_words(&p.text());
                }
            }
            sibling = sib.prev_element_sibling();
        }
        node = parent_element(&current);
    }
    words
}

/// Climb to the outermost ancestor whose entire text is still `text`, stopping below
/// `main_content`.
///
/// `text` is the caller's already-trimmed copy of `el`'s text, and the comparison is
/// [`js_trim`]-based on both sides: a NEL between the wrapper's tags is invisible to
/// `String.prototype.trim`, so upstream stops climbing where `str::trim` would keep going and
/// delete the wrapper instead of the element.
pub(crate) fn walk_up_to_wrapper<'a>(
    el: &NodeRef<'a>,
    text: &str,
    main_content: &NodeRef<'a>,
) -> NodeRef<'a> {
    let mut target = *el;
    while let Some(parent) = parent_element(&target) {
        if parent.id == main_content.id {
            break;
        }
        if trimmed_text(&parent) != text {
            break;
        }
        target = parent;
    }
    target
}

/// Remove every following sibling of `element`, and `element` itself when `remove_self`.
///
/// The footnotes block is stepped over rather than removed -- the footnote pass owns it, and it
/// is routinely the last child of the article.
///
/// The next sibling is read *before* the current one is detached, as upstream does: a removed
/// node's sibling links are cleared, so reading them afterwards would end the loop at the first
/// removal and leave everything past it in place.
pub(crate) fn remove_trailing_siblings(element: &NodeRef<'_>, remove_self: bool) {
    let mut sibling = element.next_element_sibling();
    while let Some(sib) = sibling {
        let next = sib.next_element_sibling();
        if sib.attr("id").is_some_and(|id| &*id == "footnotes") {
            sibling = next;
            continue;
        }
        sib.remove_from_parent();
        sibling = next;
    }
    if remove_self {
        element.remove_from_parent();
    }
}

/// Remove `target` and all following siblings, then cascade upward removing trailing siblings at
/// each ancestor level up to `main_content`.
///
/// The ancestor chain is collected before anything is removed, exactly as upstream -- `target` is
/// detached by the first call, and walking up from it afterwards would find nothing.
pub(crate) fn remove_trailing_with_cascade(target: &NodeRef<'_>, main_content: &NodeRef<'_>) {
    let mut ancestors = Vec::new();
    let mut ancestor = parent_element(target);
    while let Some(a) = ancestor {
        if a.id == main_content.id {
            break;
        }
        ancestors.push(a);
        ancestor = parent_element(&a);
    }

    remove_trailing_siblings(target, true);
    for a in &ancestors {
        remove_trailing_siblings(a, false);
    }
}

/// Walk up from `el` toward `main_content` as long as each level has no preceding siblings with
/// meaningful content (<= 10 words total). Returns the highest such ancestor.
///
/// Used to find the outermost container that is exclusively a trailing/isolated section.
pub(crate) fn walk_up_isolated<'a>(el: &NodeRef<'a>, main_content: &NodeRef<'a>) -> NodeRef<'a> {
    let mut target = *el;
    while let Some(parent) = parent_element(&target) {
        if parent.id == main_content.id {
            break;
        }
        let mut preceding_words = 0;
        let mut sibling = target.prev_element_sibling();
        while let Some(sib) = sibling {
            preceding_words += count_words(&sib.text());
            if preceding_words > 10 {
                break;
            }
            sibling = sib.prev_element_sibling();
        }
        if preceding_words > 10 {
            break;
        }
        target = parent;
    }
    target
}

/// If the element immediately preceding `target` is a thin section (< 50 words, no content
/// elements), remove it.
///
/// These are typically CTA or promo blocks before related-posts sections.
pub(crate) fn remove_thin_preceding_section(target: &NodeRef<'_>) {
    let Some(prev_sib) = target.prev_element_sibling() else {
        return;
    };
    if count_words(&prev_sib.text()) >= 50 {
        return;
    }
    // `querySelector` looks at descendants only, so a thin section that *is* a table or figure
    // still gets removed. Upstream's behaviour, surprising as it reads.
    if contains_match(&prev_sib, &CONTENT_ELEMENT) {
        return;
    }

    // If prevSib is preceded by a heading (or a wrapper containing one), it's the body of a named
    // section, not a CTA block -- leave it alone.
    if let Some(before_prev) = prev_sib.prev_element_sibling() {
        if is_or_contains_heading(&before_prev) {
            return;
        }
    }

    prev_sib.remove_from_parent();
}

static TIME: LazyLock<Option<Matcher>> = LazyLock::new(|| compile("time"));
static HERO_METADATA: LazyLock<Option<Matcher>> =
    LazyLock::new(|| compile("h1, h2, h3, time, [aria-label]"));

/// Remove "hero header" blocks -- wrappers that group a heading, a `<time>`, and typically a hero
/// image/byline at the top of a blog post.
///
/// Individual metadata elements are stripped elsewhere; this exists to delete the empty wrapper
/// and its orphaned hero image so they don't surface as bare children of `main_content`.
///
/// A `<time>` above the content boundary is the entry point; the walk goes up toward the largest
/// ancestor that still has little prose (contains h1 + time but < 30 non-metadata words). At most
/// one block is removed per call -- upstream returns after the first hit.
pub(crate) fn remove_hero_header(main_content: &NodeRef<'_>, content_start: Option<&NodeRef<'_>>) {
    let time_elements = query_selector_all(main_content, &TIME);
    if time_elements.is_empty() {
        return;
    }

    // Ancestors an earlier, unsuccessful walk already passed through. Their verdicts do not depend
    // on which <time> led there, so reaching one means the rest of this walk cannot change the
    // result -- stop and use what was found below it.
    let mut walked: std::collections::HashSet<_> = std::collections::HashSet::new();

    for time in time_elements {
        // Must sit above the content body -- i.e. pre-content metadata.
        if !is_above_content_start(&time, content_start) {
            continue;
        }

        let mut best_block = None;
        let mut current = parent_element(&time);

        while let Some(cur) = current {
            if cur.id == main_content.id {
                break;
            }
            if !walked.insert(cur.id) {
                break;
            }
            let has_heading_and_time =
                contains_match(&cur, &H1_OR_H2) && contains_match(&cur, &TIME);
            if has_heading_and_time {
                let total_words = count_words(&trimmed_text(&cur));

                // Count words in metadata elements (headings, time, tagged lists), keeping only
                // the outermost of any nested pair so nothing is counted twice. Upstream's `Set`
                // plus `contains` check is a Vec here: document order guarantees an ancestor is
                // seen before its descendants, so "dominated by something already kept" is the
                // same test.
                let mut metadata_els: Vec<NodeRef<'_>> = Vec::new();
                for el in query_selector_all(&cur, &HERO_METADATA) {
                    // Kept elements are disjoint subtrees in document order, so anything inside
                    // one of them is inside the most recent one: checking the last is exact.
                    let dominated = metadata_els.last().is_some_and(|kept| contains(kept, &el));
                    if !dominated {
                        metadata_els.push(el);
                    }
                }
                let metadata_words: usize =
                    metadata_els.iter().map(|el| count_words(&el.text())).sum();

                // Signed on purpose. Summing the parts can exceed the whole -- two adjacent
                // elements holding "a" and "b" are two words apart but one word concatenated --
                // so this subtraction goes negative on small headers, and `usize` would panic.
                let prose_words = total_words as i64 - metadata_words as i64;

                if prose_words < 30 {
                    best_block = Some(cur);
                } else {
                    break; // too much prose -- stop walking up
                }
            }

            current = parent_element(&cur);
        }

        if let Some(block) = best_block {
            block.remove_from_parent();
            return;
        }
    }
}

static BREADCRUMB_CONTENT: LazyLock<Option<Matcher>> =
    LazyLock::new(|| compile("img, p, figure, blockquote"));
static LIST_ITEM: LazyLock<Option<Matcher>> = LazyLock::new(|| compile("li"));
static SHALLOW_PATH: LazyLock<Regex> = LazyLock::new(|| js_regex(r"^/[a-zA-Z0-9_-]+/?$"));

/// True when `list` looks like a breadcrumb trail (Home > Posts > Title).
///
/// Some CMSs inject one as the first element of the article body with no semantic class, so it is
/// identified by shape: internal-only links, at least one pointing at the site root or a shallow
/// path, and short label text throughout.
pub(crate) fn is_breadcrumb_list(list: &NodeRef<'_>) -> bool {
    let list_items = query_selector_all(list, &LIST_ITEM);
    if list_items.len() < 2 || list_items.len() > 8 {
        return false;
    }

    let list_links = query_selector_all(list, &ANCHOR);
    if list_links.is_empty() || list_links.len() >= list_items.len() {
        return false;
    }
    if contains_match(list, &BREADCRUMB_CONTENT) {
        return false;
    }

    // Breadcrumb items are short labels (e.g. "Home", "Blog", "Post Title"). Content lists have
    // longer prose items -- reject if any item exceeds 8 words.
    for item in &list_items {
        if count_words(&item.text()) > 8 {
            return false;
        }
    }

    let mut all_internal = true;
    let mut has_breadcrumb_link = false;
    let mut short_link_texts = true;
    for a in &list_links {
        let href = a.attr("href").map(|h| h.to_string()).unwrap_or_default();
        if href.starts_with("http") || href.starts_with("//") {
            all_internal = false;
            break;
        }
        if href == "/" || SHALLOW_PATH.is_match(&href) {
            has_breadcrumb_link = true;
        }
        // `.split(/\s+/).filter(Boolean)` over JavaScript whitespace, not Rust's.
        let words = trimmed_text(a)
            .split(is_js_whitespace)
            .filter(|w| !w.is_empty())
            .count();
        if words > 5 {
            short_link_texts = false;
        }
    }
    all_internal && has_breadcrumb_link && short_link_texts
}

static EYEBROW_BLOCKERS: LazyLock<Option<Matcher>> = LazyLock::new(|| {
    compile(
        "img, picture, video, iframe, figure, table, pre, code, time, [datetime], \
         h1, h2, h3, h4, h5, h6, ul, ol, blockquote",
    )
});
static FIRST_H1: LazyLock<Option<Matcher>> = LazyLock::new(|| compile("h1"));
static FIRST_H2: LazyLock<Option<Matcher>> = LazyLock::new(|| compile("h2"));

/// Remove the "eyebrow" label immediately preceding the first heading in `main_content`.
///
/// Eyebrows are short category/taxonomy labels above the title ("Blog post", "Off-nominal",
/// "Announcements"): presentational, and not part of the extracted content. Runs before selector
/// removal so the `h1` anchor is still present on pages that strip title classes (e.g. Substack).
///
/// Mutates the document in place and returns nothing; at most one element is ever removed.
///
/// Returns whether it removed one.
pub fn remove_eyebrow_label(main_content: &NodeRef<'_>) -> bool {
    let Some(first_heading) =
        query_selector(main_content, &FIRST_H1).or_else(|| query_selector(main_content, &FIRST_H2))
    else {
        return false;
    };

    // Walk up through wrappers where the heading (or its ancestor) is the first child, so we can
    // match eyebrows that appear as siblings of an h1 ancestor rather than of the h1 directly.
    let mut current = first_heading;
    while current.prev_element_sibling().is_none() {
        match parent_element(&current) {
            Some(parent) if parent.id != main_content.id => current = parent,
            _ => break,
        }
    }
    let Some(prev) = current.prev_element_sibling() else {
        return false;
    };

    let text = trimmed_text(&prev);
    let words = count_words(&text);
    if !(1..=6).contains(&words) {
        return false;
    }
    // UTF-16 code units: 21 emoji are 42 "characters" to JavaScript and fail this guard.
    if utf16_len(&text) > 40 {
        return false;
    }
    // Upstream writes this `/[.!?]/` inline here; it is the same pattern content-boundary.ts
    // names SENTENCE_PUNCT, so the one static serves both.
    if SENTENCE_PUNCT.is_match(&text) {
        return false;
    }
    if CONTENT_DATE_PATTERN.is_match(&text) {
        return false;
    }
    if contains_match(&prev, &EYEBROW_BLOCKERS) {
        return false;
    }

    prev.remove_from_parent();
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pages for the prose-start index: defuddle's fixtures, and markup for each question it
    /// answers -- dialogs, scripts and paragraphs below, skipped containers above (`main_content`
    /// inside one, too), a title heading, tags only an edit makes.
    fn prose_pages() -> Vec<String> {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/fixtures/defuddle");
        let mut paths: Vec<_> = std::fs::read_dir(dir)
            .expect("the upstream fixtures")
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "html"))
            .collect();
        paths.sort();
        let prose = "This sentence is long enough to count as prose, and it ends with a stop.";
        let mut pages = vec![
            format!(
                r#"<body><div id=m><h1>My Title</h1><div><div><p>{prose}</p></div><div role="dialog"><p>{prose}</p></div></div></div></body>"#
            ),
            format!(
                r#"<body><nav><div id=m><p>{prose}</p><section>{prose} <span>x</span></section></div></nav></body>"#
            ),
            format!(
                r#"<body><div id=m><header><p>{prose}</p></header><div class="isHidden"><p>{prose}</p></div><div>{prose}<script>var x=1;</script></div><div id=api></div><blockquote>{prose}</blockquote></div></body>"#
            ),
            format!(
                r#"<body><div id=m><h2>My Title</h2><div>{prose} <a href=x>{prose} {prose}</a></div><font>By Jane Smith, reporter. {prose}</font></div></body>"#
            ),
        ];
        pages.extend(
            paths
                .iter()
                .map(|p| std::fs::read_to_string(p).unwrap_or_default()),
        );
        pages
    }

    /// The streamed limit test answers as counting the whole trimmed text does, at every limit
    /// the passes use and around them, on every element of the fixtures and of markup with
    /// whitespace runs at the edges -- each NO-BREAK SPACE run is a word until it is trimmed.
    /// One streamed read gives what the limit test and `trimmed_text` gave in two.
    #[test]
    fn trimmed_text_within_reads_as_the_two_passes_did() {
        let mut checked = 0usize;
        for html in &prose_pages() {
            let doc = Document::from(html.as_str());
            for el in doc.root().descendants_it().filter(|n| n.is_element()) {
                let text = trimmed_text(&el);
                let words = count_words(&text);
                for limit in [0, 1, 10, 40, 60, words.saturating_sub(1), words] {
                    let expected = (words <= limit).then(|| (text.clone(), words));
                    assert_eq!(trimmed_text_within(&el, limit, true), expected);
                    assert_eq!(
                        trimmed_words_exceed(&el, limit),
                        trimmed_words_exceed_streamed(&el, limit)
                    );
                    checked += 1;
                }
            }
        }
        assert!(checked > 100_000, "{checked}");
    }

    #[test]
    fn trimmed_words_exceed_answers_as_counting_the_trimmed_text() {
        let mut pages = prose_pages();
        pages.push(
            "<body><div id=m>\u{a0} \u{a0} \u{a0}<b> one</b> two \u{a0} \u{a0}</div><p>\u{a0}\u{feff}</p><p> \u{3042}\u{3043} x </p><p>\u{85}word\u{85}</p></body>"
                .to_string(),
        );
        let mut checked = 0usize;
        for html in &pages {
            let doc = Document::from(html.as_str());
            for el in doc.root().descendants_it().filter(|n| n.is_element()) {
                let words = count_words(&trimmed_text(&el));
                for limit in [
                    0,
                    1,
                    2,
                    3,
                    10,
                    15,
                    30,
                    40,
                    50,
                    60,
                    words.saturating_sub(1),
                    words,
                    words + 1,
                ] {
                    assert_eq!(trimmed_words_exceed(&el, limit), words > limit);
                    checked += 1;
                }
            }
        }
        assert!(checked > 100_000, "{checked}");
    }

    #[test]
    fn the_prose_index_answers_as_the_element_does() {
        let prose = "This sentence is long enough to count as prose, and it ends with a stop.";
        let mut checked = 0usize;
        for (n, html) in prose_pages().iter().enumerate() {
            let doc = Document::from(html.as_str());
            if n == 2 {
                // Tags only an edit makes: upper case, and a Kelvin sign that lowercases to `k`.
                let host = doc.select("#api").nodes()[0];
                for tag in ["DIV", "P", "Bloc\u{212a}quote"] {
                    let el = doc.tree.new_element(tag);
                    el.append_child(&doc.tree.new_text(prose).id);
                    host.append_child(&el.id);
                }
            }
            let roots: Vec<_> = doc
                .select("#m, body, main, article")
                .nodes()
                .iter()
                .copied()
                .chain([doc.root()])
                .collect();
            for main in roots {
                let index = ProseIndex::new(&main);
                for k in 0..index.tree.len() {
                    let el = index.tree.node(k);
                    assert_eq!(index.tag(k), tag_name(&el));
                    assert_eq!(index.is_prose_block(k), is_prose_block(&el), "page {n}");
                    checked += 1;
                }
                let headings: Vec<String> = doc
                    .select("h1, h2")
                    .nodes()
                    .iter()
                    .map(|h| h.text().to_string())
                    .collect();
                for title in
                    headings
                        .iter()
                        .map(String::as_str)
                        .chain(["", "My Title", "nothing like it"])
                {
                    assert_eq!(
                        find_content_start(&main, title).map(|n| n.id),
                        find_content_start_reference(&main, title).map(|n| n.id),
                        "page {n}, title {title:?}"
                    );
                }
            }
        }
        assert!(checked > 20_000, "{checked}");
    }
    use dom_query::Document;

    fn node<'a>(doc: &'a Document, sel: &str) -> NodeRef<'a> {
        doc.select(sel).nodes()[0]
    }

    #[test]
    fn trailing_siblings_are_removed_but_the_footnotes_block_is_kept() {
        // Two naive-port traps at once: reading `next_element_sibling` *after* detaching the
        // current sibling stops the loop dead (a removed node has no siblings), leaving "c"; and
        // forgetting the `id="footnotes"` skip deletes the footnote list the next pass needs.
        let doc = Document::from(
            r#"<body><div id="m"><p id="a">a</p><p>b</p>
               <div id="footnotes">fn</div><p>c</p></div></body>"#,
        );
        remove_trailing_siblings(&node(&doc, "#a"), false);
        let html = doc.html();
        assert!(html.contains(">a<"), "anchor kept: {html}");
        assert!(html.contains(r#"id="footnotes""#), "footnotes kept: {html}");
        assert!(!html.contains(">b<") && !html.contains(">c<"), "{html}");
    }

    #[test]
    fn remove_self_takes_the_anchor_with_it() {
        let doc = Document::from(r#"<body><div id="m"><p id="a">a</p><p>b</p></div></body>"#);
        remove_trailing_siblings(&node(&doc, "#a"), true);
        assert_eq!(node(&doc, "#m").element_children().len(), 0);
    }

    #[test]
    fn cascade_removes_trailing_siblings_at_every_ancestor_level() {
        let doc = Document::from(
            r#"<body><div id="m"><section id="s"><p id="t">t</p><p>gone</p></section>
               <div id="after">gone</div></div></body>"#,
        );
        let target = node(&doc, "#t");
        remove_trailing_with_cascade(&target, &node(&doc, "#m"));
        let html = doc.html();
        assert!(!html.contains("gone"), "{html}");
        assert!(
            html.contains(r#"id="s""#),
            "the ancestor itself survives: {html}"
        );
    }

    #[test]
    fn hero_header_survives_a_negative_prose_count() {
        // `<h1>a</h1><time>b</time>` is one word concatenated ("ab") but two words counted
        // separately, so totalWords - metadataWords is -1. A `usize` subtraction panics here.
        let doc = Document::from(
            r#"<body><div id="m"><div id="hero"><h1>a</h1><time>b</time></div>
               <p id="body">The article body starts here and runs on.</p></div></body>"#,
        );
        let main = node(&doc, "#m");
        let start = node(&doc, "#body");
        remove_hero_header(&main, Some(&start));
        assert!(!doc.html().contains(r#"id="hero""#), "{}", doc.html());
    }

    /// A long archive page: thousands of `<time>` elements above the content boundary, each
    /// climbing to one wrapper that holds the page `<h1>` and too much prose to be a hero block.
    /// Every walk failed and the next began, re-scanning that wrapper's metadata with a pairwise
    /// containment check: T x M^2 work. A 3.3 MB Common Crawl archive page held a cluster worker
    /// at 100% CPU here until its job was stopped. Run on a thread with a deadline, so a
    /// regression fails the test instead of hanging the suite.
    #[test]
    fn hero_header_on_a_long_archive_finishes() {
        use std::fmt::Write as _;
        let mut html = String::from(r#"<body><div id="m"><div id="wrap"><h1>Archive</h1>"#);
        for i in 0..1_500 {
            write!(
                html,
                r#"<div class="e"><h3>Entry {i}</h3><time>09:00</time><time>10:00</time>
                   <p>Some ordinary words about entry number {i} in the archive.</p></div>"#
            )
            .unwrap();
        }
        html.push_str(r#"</div><p id="body">The body starts here.</p></div></body>"#);

        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let doc = Document::from(html.as_str());
            remove_hero_header(&node(&doc, "#m"), Some(&node(&doc, "#body")));
            tx.send(doc.html().to_string()).ok();
        });
        let out = rx
            .recv_timeout(std::time::Duration::from_secs(30))
            .expect("remove_hero_header did not finish on a 1,500-entry archive");
        assert!(
            out.contains(r#"id="wrap""#),
            "a prose-heavy wrapper is not a hero block"
        );
        assert_eq!(
            out.matches(r#"class="e""#).count(),
            1_500,
            "no entry was removed"
        );
    }

    /// Only the outermost of a nested metadata pair is counted. With exactly 30 prose words the
    /// block is kept; counting the `<time>` inside the `<h1>` a second time would drop it to 28
    /// and delete it. Checking containment against the last kept element alone is exact because
    /// matches arrive in document order, so kept elements are disjoint subtrees and anything
    /// inside one is inside the most recent. The `<h3>` pins that ordering: were matches grouped
    /// by selector (`h1, h3, time`), the `<time>` would be checked against the `<h3>` alone and
    /// counted twice.
    #[test]
    fn hero_header_counts_nested_metadata_once() {
        let prose = (1..=30)
            .map(|n| format!("w{n}"))
            .collect::<Vec<_>>()
            .join(" ");
        let doc = Document::from(
            format!(
                r#"<body><div id="m"><div id="hero"><h1>Title <time>Mar 4</time></h1> <h3>Sub</h3> <p>{prose}</p></div>
                   <p id="body">The article body starts here and runs on.</p></div></body>"#
            )
            .as_str(),
        );
        remove_hero_header(&node(&doc, "#m"), Some(&node(&doc, "#body")));
        assert!(doc.html().contains(r#"id="hero""#), "{}", doc.html());
    }

    /// A walk may stop at an ancestor an earlier, unsuccessful walk already passed: that
    /// ancestor's verdict cannot have changed, so nothing above it can supply a hero block. The
    /// block found *below* it must still be removed.
    #[test]
    fn hero_header_found_below_an_ancestor_an_earlier_walk_cleared() {
        let doc = Document::from(
            r#"<body><div id="m"><div id="shared">
               <div id="a"><time>Earlier</time></div>
               <div id="hero"><h2>Title</h2><time>Mar 4</time></div>
               <p>Plenty of real article prose sits in this shared wrapper, comfortably more than
               the thirty words the hero walk allows before it decides it has climbed too far, so
               the shared wrapper itself is never a hero block and every walk stops there.</p>
               </div><p id="body">The article body starts here and runs on.</p></div></body>"#,
        );
        remove_hero_header(&node(&doc, "#m"), Some(&node(&doc, "#body")));
        let html = doc.html();
        assert!(
            !html.contains(r#"id="hero""#),
            "the hero block is removed: {html}"
        );
        assert!(
            html.contains(r#"id="shared""#) && html.contains(r#"id="a""#),
            "{html}"
        );
    }

    #[test]
    fn hero_header_walk_stops_at_a_prose_heavy_ancestor() {
        let doc = Document::from(
            r#"<body><div id="m"><div id="outer">
               <p>Lots of real article prose here, well over the thirty word threshold that the
               hero header walk uses to decide it has climbed too far up the tree, so the outer
               wrapper must not be chosen as the hero block at all, ever.</p>
               <div id="hero"><h1>Title</h1><time>Mar 4</time></div></div>
               <p id="body">The article body starts here and runs on.</p></div></body>"#,
        );
        let main = node(&doc, "#m");
        let start = node(&doc, "#body");
        remove_hero_header(&main, Some(&start));
        let html = doc.html();
        assert!(
            !html.contains(r#"id="hero""#),
            "inner block removed: {html}"
        );
        assert!(html.contains(r#"id="outer""#), "outer wrapper kept: {html}");
    }

    #[test]
    fn document_position_covers_containment_and_detachment() {
        let doc = Document::from(
            r#"<body><div id="a"><span id="a1">x</span></div>
               <div id="b"><span id="b1">y</span></div></body>"#,
        );
        let (a, a1, b) = (node(&doc, "#a"), node(&doc, "#a1"), node(&doc, "#b"));
        assert!(is_above_content_start(&a1, Some(&b)));
        assert!(!is_above_content_start(&b, Some(&a1)));
        // CONTAINED_BY sets the FOLLOWING bit too, so an ancestor counts as "above" its own
        // descendant -- and the reverse does not.
        assert!(is_above_content_start(&a, Some(&a1)));
        assert!(!is_above_content_start(&a1, Some(&a)));
        assert!(!is_above_content_start(&a1, Some(&a1)));
        assert!(!is_above_content_start(&a1, None));

        b.remove_from_parent();
        assert!(!is_above_content_start(&a1, Some(&b)), "disconnected");
    }

    #[test]
    fn content_start_prefers_the_paragraph_over_its_wrapper() {
        let doc = Document::from(
            r#"<body><div id="m"><div id="wrap">
               <p id="lede">Long sentence with at least seven words here.</p>
               </div></div></body>"#,
        );
        let start = find_content_start(&node(&doc, "#m"), "");
        assert_eq!(start.and_then(|n| n.attr("id")).as_deref(), Some("lede"));
    }

    #[test]
    fn content_start_anchors_on_the_title_heading() {
        // The anchor is the point of the function: without it the standfirst above the title
        // wins, and every "is this pre-content?" test below the boundary flips.
        let doc = Document::from(
            r#"<body><div id="m">
               <p id="early">Something earlier that is quite long indeed here.</p>
               <h1>My Title</h1>
               <p id="body">The article body begins right about here, finally.</p></div></body>"#,
        );
        let main = node(&doc, "#m");
        assert_eq!(
            find_content_start(&main, "My Title")
                .and_then(|n| n.attr("id"))
                .as_deref(),
            Some("body")
        );
        // Nothing qualifies after the title, so upstream retries from the top.
        let doc2 = Document::from(
            r#"<body><div id="m">
               <p id="early">Something earlier that is quite long indeed here.</p>
               <h1>My Title</h1></div></body>"#,
        );
        assert_eq!(
            find_content_start(&node(&doc2, "#m"), "My Title")
                .and_then(|n| n.attr("id"))
                .as_deref(),
            Some("early")
        );
    }

    #[test]
    fn breadcrumb_lists_are_recognised_by_shape() {
        let doc = Document::from(
            r#"<body><ul id="bc"><li><a href="/">Home</a></li>
               <li><a href="/blog">Blog</a></li><li>Post Title</li></ul>
               <ul id="ext"><li><a href="https://x.com/">Home</a></li>
               <li><a href="/blog">Blog</a></li><li>Post Title</li></ul>
               <ul id="prose"><li><a href="/">Home</a></li>
               <li><a href="/blog">Blog</a></li>
               <li>This item is far too long to be a breadcrumb label by any measure</li>
               </ul></body>"#,
        );
        assert!(is_breadcrumb_list(&node(&doc, "#bc")));
        assert!(!is_breadcrumb_list(&node(&doc, "#ext")), "external link");
        assert!(!is_breadcrumb_list(&node(&doc, "#prose")), "long item");
    }

    #[test]
    fn eyebrow_label_is_removed_above_the_heading_but_a_date_is_not() {
        let doc = Document::from(
            r#"<body><div id="m"><div><span id="eb">Announcements</span></div>
               <h1>Title</h1></div></body>"#,
        );
        remove_eyebrow_label(&node(&doc, "#m"));
        assert!(!doc.html().contains("Announcements"), "{}", doc.html());

        let dated = Document::from(
            r#"<body><div id="m"><p id="eb">Mar 4 2026</p><h1>Title</h1></div></body>"#,
        );
        remove_eyebrow_label(&node(&dated, "#m"));
        assert!(dated.html().contains("Mar 4 2026"), "dates are metadata");
    }

    #[test]
    fn eyebrow_label_length_is_measured_in_utf16_code_units() {
        // 21 emoji: 21 chars, 42 UTF-16 code units. Upstream's `text.length > 40` bails out;
        // a port that counts chars (or bytes) reaches a different verdict.
        let label = "\u{1f44d}".repeat(21);
        let html =
            format!(r#"<body><div id="m"><span id="eb">{label}</span><h1>Title</h1></div></body>"#);
        let doc = Document::from(html.as_str());
        remove_eyebrow_label(&node(&doc, "#m"));
        assert!(doc.html().contains(&label), "too long to be an eyebrow");
    }

    #[test]
    fn eyebrow_label_of_one_nel_is_removed_because_javascript_does_not_trim_it() {
        // U+0085 is whitespace to `str::trim` and not to `String.prototype.trim`, so upstream
        // sees a one-word, one-character label and removes it. A naive port sees "" and keeps it.
        let doc = Document::from(
            "<body><div id=\"m\"><span id=\"eb\">\u{85}</span><h1>Title</h1></div></body>",
        );
        remove_eyebrow_label(&node(&doc, "#m"));
        assert!(!doc.html().contains(r#"id="eb""#), "{}", doc.html());
    }

    #[test]
    fn walk_up_to_wrapper_stops_where_javascript_trim_would() {
        // The wrapper holds a stray NEL beside the span. To JavaScript its trimmed text differs
        // from the span's, so the climb stops at the span; `str::trim` would call them equal and
        // hand back the wrapper, deleting a sibling's worth of markup along with it.
        let doc = Document::from(
            "<body><div id=\"m\"><div id=\"wrap\">\u{85}<span id=\"el\">Mar 4, 2026</span>\
             </div></div></body>",
        );
        let el = node(&doc, "#el");
        let target = walk_up_to_wrapper(&el, &trimmed_text(&el), &node(&doc, "#m"));
        assert_eq!(target.attr("id").as_deref(), Some("el"));
    }

    #[test]
    fn walk_up_to_wrapper_climbs_through_a_bare_wrapper() {
        let doc = Document::from(
            r#"<body><div id="m"><div id="wrap">
               <span id="el">Mar 4, 2026</span></div></div></body>"#,
        );
        let el = node(&doc, "#el");
        let target = walk_up_to_wrapper(&el, &trimmed_text(&el), &node(&doc, "#m"));
        assert_eq!(target.attr("id").as_deref(), Some("wrap"));
    }

    #[test]
    fn thin_preceding_section_is_kept_when_a_heading_introduces_it() {
        let doc = Document::from(
            r#"<body><div id="m"><h2>Named section</h2><div id="thin">Short body.</div>
               <div id="target">Related</div></div></body>"#,
        );
        remove_thin_preceding_section(&node(&doc, "#target"));
        assert!(doc.html().contains(r#"id="thin""#), "{}", doc.html());

        let cta = Document::from(
            r#"<body><div id="m"><div id="thin">Buy now!</div>
               <div id="target">Related</div></div></body>"#,
        );
        remove_thin_preceding_section(&node(&cta, "#target"));
        assert!(!cta.html().contains(r#"id="thin""#), "{}", cta.html());
    }

    #[test]
    fn isolated_walk_stops_below_a_content_bearing_sibling() {
        let doc = Document::from(
            r#"<body><div id="m"><section id="s">
               <p>Eleven words of preceding prose is more than the walk will tolerate here</p>
               <div id="wrap"><div id="el">Related</div></div></section></div></body>"#,
        );
        let el = node(&doc, "#el");
        // #el has no preceding siblings so the walk reaches #wrap; #wrap's preceding <p> is over
        // ten words, so it stops there rather than swallowing the whole section.
        let target = walk_up_isolated(&el, &node(&doc, "#m"));
        assert_eq!(target.attr("id").as_deref(), Some("wrap"));
    }

    #[test]
    fn following_prose_is_detected_through_wrappers() {
        let long = "word ".repeat(30);
        let html = format!(
            r#"<body><div id="m"><div id="el">x</div><div><p>{long}</p></div></div></body>"#
        );
        let doc = Document::from(html.as_str());
        assert!(has_following_prose(
            &node(&doc, "#el"),
            FOLLOWING_PROSE_MIN_WORDS
        ));
        let short =
            Document::from(r#"<body><div id="m"><div id="el">x</div><p>a b</p></div></body>"#);
        assert!(!has_following_prose(
            &node(&short, "#el"),
            FOLLOWING_PROSE_MIN_WORDS
        ));
    }

    #[test]
    fn preceding_prose_words_sums_across_ancestor_levels() {
        let doc = Document::from(
            r#"<body><div id="m"><p>one two three</p><div><p>four five</p>
               <div id="el">x</div></div></div></body>"#,
        );
        assert_eq!(
            preceding_prose_words(&node(&doc, "#el"), &node(&doc, "#m")),
            5
        );
    }

    #[test]
    fn word_boundaries_stay_ascii_so_cjk_dates_still_strip() {
        // `\b\d+\b` finds no boundary beside 年 under a Unicode `\b`, so a naive port strips
        // nothing here and the "residual is empty" gates never fire on CJK pages.
        assert_eq!(strip_all(&METADATA_STRIP_BASE, "2026年5月"), "年月");
        // And `\d` stays ASCII: JavaScript does not read Arabic-Indic digits as a date.
        let arabic_date = "\u{664}\u{660}\u{662}\u{666}-\u{660}\u{661}-\u{660}\u{662}";
        assert!(!CONTENT_DATE_PATTERN.is_match(arabic_date));
        assert!(CONTENT_DATE_PATTERN.is_match("2026-01-02"));
    }

    #[test]
    fn read_time_strip_leaves_nothing_behind() {
        assert_eq!(strip_all(&READ_TIME_STRIP_PATTERNS, "8 min read"), "");
        assert_eq!(
            strip_all(&READ_TIME_STRIP_PATTERNS, "Mar 4th 2026 | 3 min read"),
            ""
        );
        // The byline table keeps spaces on purpose, so the caller can split the residual into
        // name words -- which is what this asserts rather than the exact run of blanks.
        let residual = strip_all(&BYLINE_STRIP_PATTERNS, "By Jane Smith, Mar 4 2026");
        let names: Vec<&str> = js_trim(&residual)
            .split(is_js_whitespace)
            .filter(|w| !w.is_empty())
            .collect();
        assert_eq!(names, ["Jane", "Smith"]);
    }

    #[test]
    fn newsletter_text_is_split_on_camel_case_but_counted_before_the_split() {
        let doc = Document::from(
            r#"<body><div id="a">Sign upNewsletter</div>
               <div id="b">SubscribeNewsletter</div>
               <div id="c">Subscribe to our newsletter<table><tr><td>x</td></tr></table></div>
               </body>"#,
        );
        assert!(is_newsletter_element(&node(&doc, "#a"), 30));
        // One run-together word: the raw word count is 1, so it is rejected before the splitter.
        assert!(!is_newsletter_element(&node(&doc, "#b"), 30));
        // A content element inside disqualifies it whatever the text says.
        assert!(!is_newsletter_element(&node(&doc, "#c"), 30));
    }

    #[test]
    fn boilerplate_loading_pattern_stays_case_sensitive() {
        let loading = &BOILERPLATE_PATTERNS[7];
        assert!(loading.is_match("Loading..."));
        assert!(!loading.is_match("loading..."));
    }

    #[test]
    fn utf16_length_counts_surrogate_pairs_twice() {
        assert_eq!(utf16_len("abc"), 3);
        assert_eq!(utf16_len("\u{1f44d}"), 2);
        assert_eq!(utf16_len("café"), 4);
    }
}
