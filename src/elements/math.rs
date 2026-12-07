//! Port of `src/elements/math.base.ts` (lines 1-652) and `src/elements/math.full.ts` --
//! `reconstructMathMLFromMjx`, `getMathMLFromElement`, `getBasicLatexFromElement`,
//! `getLatexFromElement`, `isBlockDisplay`, `extractLatexFromImageSrc`,
//! `wrapRawLatexDelimiters`, `createCleanMathEl` and the `mathRules` transform, driven by
//! [`apply_math_rules`].
//!
//! `math.full.ts` layers two libraries on `math.base.ts`. Only the first is here: the
//! MathML -> LaTeX direction, transcribed in [`crate::elements::mathml_to_latex`] and reached
//! through [`get_latex_from_element`]. The other direction is `temml`, which `createCleanMathEl`
//! uses to synthesize MathML from LaTeX when a page carried LaTeX and no MathML; it has no Rust
//! equivalent, so that branch still falls back to LaTeX-as-text, as upstream does when temml
//! throws. The asymmetry matches where the value is -- MathJax's assistive MathML ships the
//! `<math>` and no TeX, so the conversion this module *does* have is the one that turns an
//! empty `data-latex` into a formula.
//!
//! Two structural departures from the TypeScript, both because `dom_query` has no
//! `createElement`:
//!
//! * Every element this module *builds* is built as a markup string and handed to
//!   `replace_with_html`. The one consumer of `MathData::mathml` is a string anyway
//!   (`outerHTML` upstream), so nothing is lost.
//! * "Clone, mutate the clone, serialize" becomes `to_fragment()` (a real deep copy) plus the
//!   same mutation; see [`serialize_normalized_mathml`].

use dom_query::{Document, Matcher, NodeId, NodeRef, Selection};
use regex::Regex;
use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

use crate::dom::{class_name, closest_match, compile, tag_name};
use crate::elements::mathml_to_latex::mathml_to_latex;

/// MathML markup for one formula, plus whatever the page already knew about it.
///
/// Mirrors the `MathData` interface. `latex` is `None` rather than an empty string when the
/// source carried no `alttext`, matching upstream's `getAttribute(...) || null`.
#[derive(Debug, Clone)]
pub struct MathData {
    pub mathml: String,
    pub latex: Option<String>,
    pub is_block: bool,
}

// --- MathJax CHTML (mjx-*) -> MathML reconstruction -------------------------
//
// When MathJax v3 renders with the CHTML output and the page ships no assistive MathML, the
// original `<math>` is gone from the live DOM and the only math content left is the `mjx-*`
// render tree. That tree mirrors MathML closely -- token tags (`mjx-mi`, `mjx-mo`, ...) and
// structural tags (`mjx-mfrac`, `mjx-msub`, ...) map back by stripping the `mjx-` prefix, glyphs
// live in `mjx-c`, and the rest are layout wrappers. We rebuild a `<math>` so the normal MathML
// path can take over.

/// Leaf token elements: their content is the (normalized) glyph text.
const MJX_TOKEN_TAGS: &[&str] = &["mi", "mo", "mn", "mtext", "ms", "mspace", "mglyph"];

/// Structural containers that map name-for-name and pass children through.
const MJX_STRUCTURAL_TAGS: &[&str] = &[
    "mrow",
    "mstyle",
    "mpadded",
    "mphantom",
    "menclose",
    "merror",
    "mtable",
    "mtr",
    "mtd",
    "mlabeledtr",
];

/// Layout-only artifacts that carry no math meaning.
const MJX_DROP_TAGS: &[&str] = &[
    "mjx-nstrut",
    "mjx-dstrut",
    "mjx-strut",
    "mjx-line",
    "mjx-spacer",
    "mjx-break",
    "mjx-mark",
];

/// Recursion ceiling for the mjx walk.
///
/// Not upstream. The TypeScript recurses without a bound, which is survivable in a browser (a
/// RangeError is catchable) and fatal here: a stack overflow aborts the process, and this crate
/// runs over crawl data where deliberately-nested markup turns up. Genuine formula nesting is an
/// order of magnitude below this, so the guard is unreachable for real MathJax output.
const MAX_MJX_DEPTH: usize = 256;

/// Greek letters in the order the Mathematical Alphanumeric Symbols block lays them out:
/// 24 capitals with the capital-theta *symbol* wedged into Theta's variant slot, then nabla,
/// then 25 smalls (final sigma included), then partial-differential and six variant letters.
const MATH_GREEK: [char; 58] = [
    'Α', 'Β', 'Γ', 'Δ', 'Ε', 'Ζ', 'Η', 'Θ', 'Ι', 'Κ', 'Λ', 'Μ', 'Ν', 'Ξ', 'Ο', 'Π', 'Ρ', 'ϴ', 'Σ',
    'Τ', 'Υ', 'Φ', 'Χ', 'Ψ', 'Ω', '∇', 'α', 'β', 'γ', 'δ', 'ε', 'ζ', 'η', 'θ', 'ι', 'κ', 'λ', 'μ',
    'ν', 'ξ', 'ο', 'π', 'ρ', 'ς', 'σ', 'τ', 'υ', 'φ', 'χ', 'ψ', 'ω', '∂', 'ϵ', 'ϑ', 'ϰ', 'ϕ', 'ϱ',
    'ϖ',
];

/// Start of each 52-codepoint Latin alphabet (A-Z then a-z) in U+1D400..U+1D7FF.
const MATH_LATIN_STARTS: [u32; 13] = [
    0x1D400, 0x1D434, 0x1D468, 0x1D49C, 0x1D4D0, 0x1D504, 0x1D538, 0x1D56C, 0x1D5A0, 0x1D5D4,
    0x1D608, 0x1D63C, 0x1D670,
];

/// Start of each 58-codepoint Greek alphabet in U+1D400..U+1D7FF.
const MATH_GREEK_STARTS: [u32; 5] = [0x1D6A8, 0x1D6E2, 0x1D71C, 0x1D756, 0x1D790];

/// Unassigned slots inside the Latin alphabets, whose letters live in Letterlike Symbols
/// instead. NFKC leaves an unassigned codepoint alone, so the arithmetic below has to skip
/// these rather than fold them to the letter the slot *would* have held.
const MATH_ALPHA_HOLES: [u32; 24] = [
    0x1D455, 0x1D49D, 0x1D4A0, 0x1D4A1, 0x1D4A3, 0x1D4A4, 0x1D4A7, 0x1D4A8, 0x1D4AD, 0x1D4BA,
    0x1D4BC, 0x1D4C4, 0x1D506, 0x1D50B, 0x1D50C, 0x1D515, 0x1D51D, 0x1D53A, 0x1D53F, 0x1D545,
    0x1D547, 0x1D548, 0x1D549, 0x1D551,
];

static MJX_NUM: LazyLock<Option<Matcher>> = LazyLock::new(|| compile("mjx-num"));
static MJX_DEN: LazyLock<Option<Matcher>> = LazyLock::new(|| compile("mjx-den"));
static MJX_BOX: LazyLock<Option<Matcher>> = LazyLock::new(|| compile("mjx-box"));
static MJX_BASE: LazyLock<Option<Matcher>> = LazyLock::new(|| compile("mjx-base"));
static MJX_UNDER: LazyLock<Option<Matcher>> = LazyLock::new(|| compile("mjx-under"));
static MJX_OVER: LazyLock<Option<Matcher>> = LazyLock::new(|| compile("mjx-over"));
static MJX_MATH: LazyLock<Option<Matcher>> = LazyLock::new(|| compile("mjx-math"));
static MTABLE: LazyLock<Option<Matcher>> = LazyLock::new(|| compile("mtable"));
static MATH_TAG: LazyLock<Option<Matcher>> = LazyLock::new(|| compile("math"));
static KATEX: LazyLock<Option<Matcher>> = LazyLock::new(|| compile(".katex"));
static KATEX_DISPLAY: LazyLock<Option<Matcher>> = LazyLock::new(|| compile(".katex-display"));
static HAS_DISPLAY_ATTR: LazyLock<Option<Matcher>> = LazyLock::new(|| compile("[display]"));
static SCRIPT_WITH_SRC: LazyLock<Option<Matcher>> = LazyLock::new(|| compile("script[src]"));

static ASSISTIVE_MML: LazyLock<Option<Matcher>> =
    LazyLock::new(|| compile(".MJX_Assistive_MathML, mjx-assistive-mml"));
static KATEX_MATHML_MATH: LazyLock<Option<Matcher>> =
    LazyLock::new(|| compile(".katex-mathml math"));
static TEX_ANNOTATION: LazyLock<Option<Matcher>> =
    LazyLock::new(|| compile(r#"annotation[encoding="application/x-tex"]"#));
static KATEX_TEX_ANNOTATION: LazyLock<Option<Matcher>> =
    LazyLock::new(|| compile(r#".katex-mathml annotation[encoding="application/x-tex"]"#));
static TEX_SCRIPT: LazyLock<Option<Matcher>> =
    LazyLock::new(|| compile(r#"script[type="math/tex"]"#));
static TEX_DISPLAY_SCRIPT: LazyLock<Option<Matcher>> =
    LazyLock::new(|| compile(r#"script[type="math/tex; mode=display"]"#));
static TEX_SCRIPTS: LazyLock<Option<Matcher>> =
    LazyLock::new(|| compile(r#"script[type="math/tex"], script[type="math/tex; mode=display"]"#));
static MATH_SCRIPT: LazyLock<Option<Matcher>> =
    LazyLock::new(|| compile(r#"script[type^="math/"]"#));
static BLOCK_CONTAINER: LazyLock<Option<Matcher>> =
    LazyLock::new(|| compile(r#".katex-display, .MathJax_Display, [data-display="block"]"#));
static MWE_DISPLAY: LazyLock<Option<Matcher>> =
    LazyLock::new(|| compile(".mwe-math-fallback-image-display"));
static IMG_SRC: LazyLock<Option<Matcher>> = LazyLock::new(|| compile("img[src]"));
static MATHJAX_PREVIEW: LazyLock<Option<Matcher>> = LazyLock::new(|| compile(".MathJax_Preview"));
static SCRIPT_WITHOUT_SRC: LazyLock<Option<Matcher>> =
    LazyLock::new(|| compile("script:not([src])"));

/// The script/preview leftovers the `mathRules` transform sweeps out of the parent.
static MATH_SCRIPT_CLEANUP: LazyLock<Option<Matcher>> = LazyLock::new(|| {
    compile(concat!(
        r#"script[type^="math/"], .MathJax_Preview, "#,
        r#"script[type="text/javascript"][src*="mathjax"], "#,
        r#"script[type="text/javascript"][src*="katex"]"#
    ))
});

/// Cheap presence check before running the full [`MATH_SELECTORS`] scan.
///
/// Must remain a subset of [`MATH_SELECTORS`] -- every selector here should also appear there.
pub const MATH_FAST_CHECK: &str = concat!(
    "math, mjx-container, .MathJax, .katex, img.latex, ",
    r#"[data-math], [data-latex], script[type^="math/"]"#
);

/// Shared selector list for math elements, in upstream's order.
pub const MATH_SELECTORS: &[&str] = &[
    // WordPress LaTeX images
    r#"img.latex[src*="latex.php"]"#,
    // MathJax elements (v2 and v3)
    "span.MathJax",
    "mjx-container",
    r#"script[type="math/tex"]"#,
    r#"script[type="math/tex; mode=display"]"#,
    r#".MathJax_Preview + script[type="math/tex"]"#,
    ".MathJax_Display",
    ".MathJax_SVG",
    ".MathJax_MathML",
    // MediaWiki math elements
    ".mwe-math-element",
    ".mwe-math-fallback-image-inline",
    ".mwe-math-fallback-image-display",
    ".mwe-math-mathml-inline",
    ".mwe-math-mathml-display",
    // KaTeX elements
    ".katex",
    ".katex-display",
    ".katex-mathml",
    ".katex-html",
    "[data-katex]",
    r#"script[type="math/katex"]"#,
    // Generic math elements and other formats
    "math",
    "[data-math]",
    "[data-latex]",
    "[data-tex]",
    r#"script[type^="math/"]"#,
    r#"annotation[encoding="application/x-tex"]"#,
];

static MATH_FAST_CHECK_M: LazyLock<Option<Matcher>> = LazyLock::new(|| compile(MATH_FAST_CHECK));
static MATH_SELECTORS_M: LazyLock<Option<Matcher>> =
    LazyLock::new(|| compile(&MATH_SELECTORS.join(",")));

/// The formulas the maths rule reads under `convert_mathml` beyond upstream's [`MATH_SELECTORS`], each read by
/// [`written_tex_reading`] or rebuilt by [`get_mathml_reading`]: WP-KaTeX's TeX spans (`katex-eq`, and
/// `wp-katex-eq`), MathJax-node's SVG (`svg.mathjax`, TeX in its `<title>`), and MathJax 2's CommonHTML frame, which
/// upstream leaves to its source script, its glyphs beside it. [`fragment_selectors`] gives them to
/// `parsers/math_markup.py`, whose CSS engine reads every one and whose marks (`MATH_MARKS`) name each.
pub const HARK_MATH_SELECTORS: &[&str] = &[
    "span.katex-eq",
    "span.wp-katex-eq",
    "svg.mathjax",
    ".MathJax_CHTML",
];

/// The formulas the rule reads under `convert_mathml` that [`fragment_selectors`] leaves out: MathJax 3's SVG output
/// outside an `mjx-container` (Asciidoctor's `stem` blocks), its `g[data-mml-node]` tree being the formula, which
/// lxml's CSS engine cannot name; and Quill's formula (`ql-formula`, TeX in `data-value`), which no mark of
/// `math_markup` names, and whose KaTeX that module's selectors find inside it.
const HARK_PAGE_SELECTORS: &[&str] = &["svg:has([data-mml-node])", "span.ql-formula[data-value]"];

/// The `fastCheck` under `convert_mathml`: upstream's [`MATH_FAST_CHECK`] and what upstream's selectors name but its
/// check misses (MediaWiki's wrapper and fallback images, a `data-tex`), and the formulas [`HARK_MATH_SELECTORS`] and
/// [`HARK_PAGE_SELECTORS`] add. Every element it names is a formula those selectors name, or inside one.
const HARK_FAST_CHECK: &str = concat!(
    ".mwe-math-element, .mwe-math-fallback-image-inline, .mwe-math-fallback-image-display, [data-tex], ",
    "span.katex-eq, span.wp-katex-eq, span.ql-formula[data-value], svg.mathjax, .MathJax_CHTML, [data-mml-node]"
);

static HARK_FAST_CHECK_M: LazyLock<Option<Matcher>> =
    LazyLock::new(|| compile(&format!("{MATH_FAST_CHECK}, {HARK_FAST_CHECK}")));
static HARK_SELECTORS_M: LazyLock<Option<Matcher>> = LazyLock::new(|| {
    let all: Vec<&str> = MATH_SELECTORS
        .iter()
        .chain(HARK_MATH_SELECTORS)
        .chain(HARK_PAGE_SELECTORS)
        .copied()
        .collect();
    compile(&all.join(","))
});

/// The selectors of the formulas `standardize_math` reads under `convert_mathml` that a CSS engine without `:has()`
/// can find in its own tree: upstream's [`MATH_SELECTORS`] and [`HARK_MATH_SELECTORS`], joined by commas.
pub fn fragment_selectors() -> String {
    MATH_SELECTORS
        .iter()
        .chain(HARK_MATH_SELECTORS)
        .copied()
        .collect::<Vec<_>>()
        .join(", ")
}

/// The formulas the rule reads: upstream's, or under `convert_mathml` [`HARK_SELECTORS_M`].
fn formula_selectors(hark: bool) -> &'static Option<Matcher> {
    if hark {
        &HARK_SELECTORS_M
    } else {
        &MATH_SELECTORS_M
    }
}

/// The rule's `fastCheck`: upstream's, or under `convert_mathml` [`HARK_FAST_CHECK_M`].
fn fast_check(hark: bool) -> &'static Option<Matcher> {
    if hark {
        &HARK_FAST_CHECK_M
    } else {
        &MATH_FAST_CHECK_M
    }
}

/// Named query parameters used by LaTeX rendering services.
/// latex/tex/eq/math = generic; chl = Google Charts.
static LATEX_PARAM_REGEXES: LazyLock<Vec<Regex>> = LazyLock::new(|| {
    ["latex", "chl", "tex", "eq", "math"]
        .iter()
        .map(|p| Regex::new(&format!(r"(?i)[?&]{p}=([^&#]+)")).unwrap())
        .collect()
});

static LOOKS_LIKE_LATEX_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\\[a-zA-Z]{2,}").unwrap());
static QUERY_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\?([^#]+)").unwrap());
static PERCENT_5C_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"%5[Cc]").unwrap());
static WP_LATEX_SRC_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"latex\.php\?latex=([^&]+)").unwrap());
static MATHJAX_CONFIG_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"MathJax\s*[.=]").unwrap());
static KATEX_MENTION_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)katex").unwrap());
static LATEX_CMD_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\\[a-zA-Z]").unwrap());
static LATEX_STRUCT_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[_^{}]").unwrap());

/// ECMAScript's `\s` spelled out: WhiteSpace + LineTerminator + U+FEFF.
///
/// Rust's `\s` is the Unicode `White_Space` property, which *includes* U+0085 (NEL) and
/// *excludes* U+FEFF -- the two classes disagree on exactly those two characters. Both turn up
/// in scraped text, and both sit inside the `$...$` delimiter rule below.
const JS_WS_CLASS: &str = concat!(
    r"\t\n\x0B\f\r \u{a0}\u{1680}\u{2000}-\u{200a}",
    r"\u{2028}\u{2029}\u{202f}\u{205f}\u{3000}\u{feff}"
);

/// The same set as [`JS_WS_CLASS`], for [`js_trim`].
pub(crate) const JS_WS_CHARS: [char; 25] = [
    '\u{9}', '\u{a}', '\u{b}', '\u{c}', '\u{d}', '\u{20}', '\u{a0}', '\u{1680}', '\u{2000}',
    '\u{2001}', '\u{2002}', '\u{2003}', '\u{2004}', '\u{2005}', '\u{2006}', '\u{2007}', '\u{2008}',
    '\u{2009}', '\u{200a}', '\u{2028}', '\u{2029}', '\u{202f}', '\u{205f}', '\u{3000}', '\u{feff}',
];

/// Combined regex for LaTeX delimiters, ordered so longer/greedier delimiters match first:
/// `$$...$$`, `\[...\]`, `$...$`, `\(...\)`. `(?s).` stands in for upstream's `[\s\S]`.
static LATEX_DELIM_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(&format!(
        r"(?s)\$\$(.+?)\$\$|\\\[(.+?)\\\]|\$([^{ws}$][^$]*[^{ws}$]|[^{ws}$])\$|\\\((.+?)\\\)",
        ws = JS_WS_CLASS
    ))
    .unwrap()
});

/// Tags whose subtrees the raw-LaTeX scan refuses to enter.
///
/// Upstream tests `node.tagName` against an uppercase set, and which tags that set really
/// covers depends on the DOM. In a spec-compliant one the `MATH` and `SVG` entries are dead
/// letters, because `tagName` on a foreign element is its *lowercase* qualified name. defuddle's
/// Node runtime is linkedom, whose `tagName` uppercases every element in an HTML document, so
/// there both entries fire. We follow linkedom, the runtime this port is diffed against;
/// skipping foreign subtrees is plainly the intent anyway.
const RAW_LATEX_SKIP_TAGS: &[&str] = &["pre", "code", "script", "style", "math", "svg", "textarea"];

// --- small helpers ----------------------------------------------------------

/// `el.getAttribute(name) || null` -- an empty attribute value is not a value.
fn nonempty_attr(node: &NodeRef<'_>, name: &str) -> Option<String> {
    node.attr(name)
        .map(|v| v.to_string())
        .filter(|v| !v.is_empty())
}

fn attr_eq(node: &NodeRef<'_>, name: &str, value: &str) -> bool {
    node.attr(name).is_some_and(|v| &*v == value)
}

fn matches_opt(node: &NodeRef<'_>, matcher: &Option<Matcher>) -> bool {
    matcher.as_ref().is_some_and(|m| node.is_match(m))
}

/// `root.querySelector(sel)` -- first descendant match in document order, `root` excluded.
fn query_first<'a>(root: &NodeRef<'a>, matcher: &Option<Matcher>) -> Option<NodeRef<'a>> {
    let matcher = matcher.as_ref()?;
    Selection::from(*root)
        .select_single_matcher(matcher)
        .nodes()
        .first()
        .copied()
}

/// `root.querySelectorAll(sel)`, materialized so the tree can be mutated afterwards.
///
/// `dom_query`'s descendant iterator holds a `RefCell` borrow of the arena for its whole
/// lifetime, so mutating mid-iteration panics where the browser's live-vs-static NodeList
/// distinction merely changes what you see. Every call site here matches upstream's *static*
/// `querySelectorAll`, so collecting first is the same semantics, not a workaround.
fn query_all<'a>(root: &NodeRef<'a>, matcher: &Option<Matcher>) -> Vec<NodeRef<'a>> {
    match matcher.as_ref() {
        Some(m) => Selection::from(*root).select_matcher(m).nodes().to_vec(),
        None => Vec::new(),
    }
}

/// `String.prototype.trim()`, which is *not* `str::trim()`; see [`JS_WS_CLASS`].
pub(crate) fn js_trim(s: &str) -> &str {
    s.trim_matches(|c| JS_WS_CHARS.contains(&c))
}

/// Upstream's `escapeHtml`, in its order (`&` first, or the later escapes get double-escaped).
fn escape_text(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

fn escape_attr(s: &str) -> String {
    escape_text(s).replace('"', "&quot;")
}

/// `decodeURIComponent`, returning `None` where it would throw.
///
/// Percent-escapes decode to bytes and the result must be valid UTF-8, matching the spec's two
/// failure modes (a truncated or non-hex escape, and an ill-formed UTF-8 sequence).
fn decode_uri_component(raw: &str) -> Option<String> {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            let hex = raw.get(i + 1..i + 3)?;
            out.push(u8::from_str_radix(hex, 16).ok()?);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).ok()
}

// --- NFKC (the part of it math needs) ---------------------------------------

/// Fold one Mathematical Alphanumeric Symbols codepoint to its NFKC target.
fn math_alnum_fold(c: char) -> char {
    let cp = c as u32;
    if MATH_ALPHA_HOLES.contains(&cp) {
        return c;
    }
    for start in MATH_LATIN_STARTS {
        if (start..start + 52).contains(&cp) {
            let i = cp - start;
            let base = if i < 26 { 'A' as u32 } else { 'a' as u32 - 26 };
            return char::from_u32(base + i).unwrap_or(c);
        }
    }
    for start in MATH_GREEK_STARTS {
        if (start..start + 58).contains(&cp) {
            return MATH_GREEK[(cp - start) as usize];
        }
    }
    match cp {
        0x1D6A4 => 'ı',
        0x1D6A5 => 'ȷ',
        0x1D7CA => 'Ϝ',
        0x1D7CB => 'ϝ',
        0x1D7CE..=0x1D7FF => char::from_u32('0' as u32 + (cp - 0x1D7CE) % 10).unwrap_or(c),
        _ => c,
    }
}

/// Fold one Letterlike Symbols codepoint to its NFKC target, where that is a single character.
fn letterlike_fold(c: char) -> char {
    match c as u32 {
        0x2102 => 'C',
        0x2107 => 'Ɛ',
        0x210A => 'g',
        0x210B..=0x210D => 'H',
        0x210E => 'h',
        0x210F => 'ħ',
        0x2110 | 0x2111 => 'I',
        0x2112 => 'L',
        0x2113 => 'l',
        0x2115 => 'N',
        0x2119 => 'P',
        0x211A => 'Q',
        0x211B..=0x211D => 'R',
        0x2124 | 0x2128 => 'Z',
        0x2126 => 'Ω',
        0x212A => 'K',
        0x212B => 'Å',
        0x212C => 'B',
        0x212D => 'C',
        0x212F => 'e',
        0x2130 => 'E',
        0x2131 => 'F',
        0x2133 => 'M',
        0x2134 => 'o',
        0x2135 => 'א',
        0x2136 => 'ב',
        0x2137 => 'ג',
        0x2138 => 'ד',
        0x2139 | 0x2148 => 'i',
        0x213C => 'π',
        0x213D => 'γ',
        0x213E => 'Γ',
        0x213F => 'Π',
        0x2145 => 'D',
        0x2146 => 'd',
        0x2147 => 'e',
        0x2149 => 'j',
        _ => c,
    }
}

/// Fold math glyphs to plain letters and drop invisible operators.
///
/// Math glyphs use the Mathematical Alphanumeric Symbols block (italic z, bold sigma, ...) and
/// NFKC folds them back to `z`, `σ`. Invisible operators -- function application, invisible
/// times/separator/plus -- carry no LaTeX and are dropped.
///
/// Upstream calls `String.prototype.normalize('NFKC')`. There is no NFKC in this crate's
/// dependency set, so this is a hand-rolled subset: the math alphabets, Letterlike Symbols, and
/// the no-break space. Everything else NFKC would touch -- ligatures, fullwidth forms,
/// super/subscript digits, circled forms, canonical composition of combining marks -- passes
/// through unchanged. Lifting the restriction means adding `unicode-normalization` and calling
/// it here instead.
pub(crate) fn normalize_math_glyphs(s: &str) -> String {
    s.chars()
        .map(|c| match c as u32 {
            0x00A0 => ' ',
            0x2100..=0x214F => letterlike_fold(c),
            0x1D400..=0x1D7FF => math_alnum_fold(c),
            _ => c,
        })
        .filter(|c| !matches!(*c, '\u{2061}'..='\u{2064}'))
        .collect()
}

// --- mjx-* -> MathML --------------------------------------------------------

/// First *direct* element child named `tag` (upstream's `directChild`).
fn direct_child<'a>(node: &NodeRef<'a>, tag: &str) -> Option<NodeRef<'a>> {
    node.element_children()
        .into_iter()
        .find(|c| tag_name(c) == tag)
}

/// Convert every element child of `node` (optionally skipping one), concatenating the results. `glyphs` reads an
/// empty `mjx-c`'s character from its class ([`mjx_glyph_text`]).
fn flatten_mjx_children(
    node: Option<NodeRef<'_>>,
    skip: Option<NodeRef<'_>>,
    depth: usize,
    glyphs: bool,
) -> Vec<String> {
    let Some(node) = node else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for child in node.element_children() {
        if skip.is_some_and(|s| s.id == child.id) {
            continue;
        }
        out.extend(convert_mjx_node(&child, depth + 1, glyphs));
    }
    out
}

/// The text of an `mjx-*` element. With `glyphs` (`convert_mathml`), an `mjx-c` with no text is the character its
/// class names (`mjx-c1D465`, `elements::math_renderings::mjx_c_char`): MathJax 3 CHTML draws its glyphs from CSS,
/// so upstream reads nothing from them and rebuilds `PM$_{}$` for `PM$_{2.5}$`.
fn mjx_glyph_text(node: &NodeRef<'_>, glyphs: bool) -> String {
    if !glyphs {
        return node.text().to_string();
    }
    let own = |c: &NodeRef<'_>| {
        let text = c.text();
        if text.is_empty() {
            crate::elements::math_renderings::mjx_c_char(c)
                .map(String::from)
                .unwrap_or_default()
        } else {
            text.to_string()
        }
    };
    if tag_name(node) == "mjx-c" {
        return own(node);
    }
    let cs: Vec<NodeRef<'_>> = node
        .descendants_it()
        .filter(|d| d.is_element() && tag_name(d) == "mjx-c")
        .collect();
    if cs.is_empty() {
        node.text().to_string()
    } else {
        cs.iter().map(own).collect()
    }
}

/// Collapse a role's parts into a single MathML node (MathML scripts/fractions expect exactly
/// one node per slot); wrap multiples -- and, as upstream, zero -- in an `mrow`.
fn wrap_parts(parts: Vec<String>) -> String {
    if parts.len() == 1 {
        parts.into_iter().next().unwrap()
    } else {
        format!("<mrow>{}</mrow>", parts.concat())
    }
}

fn build_el(name: &str, children: &[String]) -> String {
    format!("<{name}>{}</{name}>", children.concat())
}

/// One `mjx-*` element to zero or more pieces of MathML markup.
fn convert_mjx_node(node: &NodeRef<'_>, depth: usize, glyphs: bool) -> Vec<String> {
    if depth > MAX_MJX_DEPTH {
        return Vec::new();
    }
    let tag = tag_name(node);

    if tag == "mjx-c" {
        let text = normalize_math_glyphs(&mjx_glyph_text(node, glyphs));
        return if text.is_empty() {
            Vec::new()
        } else {
            vec![escape_text(&text)]
        };
    }
    if MJX_DROP_TAGS.contains(&tag.as_str()) {
        return Vec::new();
    }
    let Some(name) = tag.strip_prefix("mjx-") else {
        return Vec::new();
    };

    if MJX_TOKEN_TAGS.contains(&name) {
        let text = normalize_math_glyphs(&mjx_glyph_text(node, glyphs));
        // Drop tokens left empty after stripping invisible operators -- but keep `mspace`,
        // which is empty by definition.
        if text.is_empty() && name != "mspace" {
            return Vec::new();
        }
        return vec![if text.is_empty() {
            format!("<{name}></{name}>")
        } else {
            format!("<{name}>{}</{name}>", escape_text(&text))
        }];
    }

    if MJX_STRUCTURAL_TAGS.contains(&name) {
        return vec![build_el(
            name,
            &flatten_mjx_children(Some(*node), None, depth, glyphs),
        )];
    }

    match name {
        "mfrac" => {
            // `querySelector`, not a direct-child lookup: upstream reaches through whatever
            // layout wrappers CHTML put in between.
            let num = wrap_parts(flatten_mjx_children(
                query_first(node, &MJX_NUM),
                None,
                depth,
                glyphs,
            ));
            let den = wrap_parts(flatten_mjx_children(
                query_first(node, &MJX_DEN),
                None,
                depth,
                glyphs,
            ));
            vec![build_el("mfrac", &[num, den])]
        }
        "msqrt" => {
            // The radicand sits in mjx-box; mjx-surd holds the root glyph, implicit in MathML.
            let boxed = query_first(node, &MJX_BOX).or(Some(*node));
            vec![build_el(
                "msqrt",
                &flatten_mjx_children(boxed, None, depth, glyphs),
            )]
        }
        "msub" | "msup" => {
            let script = direct_child(node, "mjx-script");
            let base = wrap_parts(flatten_mjx_children(Some(*node), script, depth, glyphs));
            let sup = wrap_parts(flatten_mjx_children(script, None, depth, glyphs));
            vec![build_el(name, &[base, sup])]
        }
        "msubsup" => {
            let script = direct_child(node, "mjx-script");
            let base = wrap_parts(flatten_mjx_children(Some(*node), script, depth, glyphs));
            // CHTML stacks the script as [sup, sub] (top->bottom); MathML msubsup expects
            // [base, sub, sup], so the script parts are reversed.
            let parts = flatten_mjx_children(script, None, depth, glyphs);
            let empty = "<mrow></mrow>".to_string();
            let (sub, sup) = if parts.len() > 1 {
                (parts[parts.len() - 1].clone(), parts[0].clone())
            } else {
                (parts.first().cloned().unwrap_or(empty.clone()), empty)
            };
            vec![build_el("msubsup", &[base, sub, sup])]
        }
        "munder" | "mover" | "munderover" => {
            // CHTML lays limits out as [over?, box[ munder[ base, under? ] ]]; read the role
            // wrappers directly and emit MathML order.
            let base = wrap_parts(flatten_mjx_children(
                query_first(node, &MJX_BASE),
                None,
                depth,
                glyphs,
            ));
            let under = query_first(node, &MJX_UNDER);
            let over = query_first(node, &MJX_OVER);
            match name {
                "munder" => vec![build_el(
                    "munder",
                    &[
                        base,
                        wrap_parts(flatten_mjx_children(under, None, depth, glyphs)),
                    ],
                )],
                "mover" => vec![build_el(
                    "mover",
                    &[
                        base,
                        wrap_parts(flatten_mjx_children(over, None, depth, glyphs)),
                    ],
                )],
                _ => vec![build_el(
                    "munderover",
                    &[
                        base,
                        wrap_parts(flatten_mjx_children(under, None, depth, glyphs)),
                        wrap_parts(flatten_mjx_children(over, None, depth, glyphs)),
                    ],
                )],
            }
        }
        // Layout wrapper (mjx-frac, mjx-num, mjx-box, mjx-script, ...): transparent.
        _ => flatten_mjx_children(Some(*node), None, depth, glyphs),
    }
}

/// Rebuild a `<math>` element from a MathJax CHTML `mjx-math` render tree.
///
/// Returns `None` when there is nothing to recover (e.g. an unrendered `mjx-lazy`
/// placeholder), in which case the formula is simply dropped.
pub fn reconstruct_mathml_from_mjx(mjx_math: &NodeRef<'_>) -> Option<MathData> {
    reconstruct_mjx(mjx_math, false)
}

/// [`reconstruct_mathml_from_mjx`]; `glyphs` (`convert_mathml`) reads an empty `mjx-c`'s character from its class
/// ([`mjx_glyph_text`]) and refuses a rebuild with an empty slot (`math_renderings::mathml_complete`): never
/// `\frac{}{}`.
fn reconstruct_mjx(mjx_math: &NodeRef<'_>, glyphs: bool) -> Option<MathData> {
    let mut parts = Vec::new();
    for child in mjx_math.element_children() {
        parts.extend(convert_mjx_node(&child, 0, glyphs));
    }
    // Every part is non-empty by construction, so "no parts" is upstream's
    // `math.childNodes.length === 0`.
    if parts.is_empty() {
        return None;
    }

    let is_block = attr_eq(mjx_math, "display", "true");
    let mathml = if is_block {
        format!(
            r#"<math xmlns="http://www.w3.org/1998/Math/MathML" display="block">{}</math>"#,
            parts.concat()
        )
    } else {
        format!(
            r#"<math xmlns="http://www.w3.org/1998/Math/MathML">{}</math>"#,
            parts.concat()
        )
    };
    if glyphs && !crate::elements::math_renderings::mathml_complete(&mathml) {
        return None;
    }
    Some(MathData {
        mathml,
        latex: None,
        is_block,
    })
}

// --- tagged-equation flattening ---------------------------------------------

/// Flatten tagged single equations (`\tag{...}`) back into inline expressions.
///
/// MathJax renders `equation \tag{x}` as an `<mtable>` whose only row is an `<mlabeledtr>`: the
/// first `<mtd>` holds the `(x)` label, the rest holds the equation. MathML Core dropped
/// `mlabeledtr`, so native MathML renderers cannot lay the table out and collapse the whole
/// equation into a vertical stack. Unwrap the table into the equation content with the label
/// appended on the right. Multi-row tables (genuine aligned systems) are left untouched.
///
/// Deviation: upstream *moves* the surviving cells' children into a fresh `<mrow>`; with no
/// `createElement` available we serialize them and reparse. The only caller serializes the
/// result immediately, so a round trip through the parser is unobservable -- except for nested
/// tables, whose nodes a string copy would orphan. Hence the reverse iteration: flattening the
/// innermost table first means an outer table's serialization already contains the flattened
/// inner one, which is the end state upstream reaches by moving the nodes and then editing them
/// in place.
fn flatten_tagged_equation_tables(math_el: &NodeRef<'_>) {
    for table in query_all(math_el, &MTABLE).into_iter().rev() {
        let rows: Vec<NodeRef<'_>> = table
            .element_children()
            .into_iter()
            .filter(|c| {
                let name = tag_name(c);
                name == "mtr" || name == "mlabeledtr"
            })
            .collect();
        if rows.len() != 1 {
            continue;
        }
        let row = rows[0];
        if tag_name(&row) != "mlabeledtr" {
            continue;
        }
        let cells: Vec<NodeRef<'_>> = row
            .element_children()
            .into_iter()
            .filter(|c| tag_name(c) == "mtd")
            .collect();
        if cells.len() < 2 {
            continue;
        }

        // In an mlabeledtr the first cell is the equation number/label; the rest is the
        // equation itself.
        let label_cell = cells[0];
        let mut inner = String::new();
        for cell in &cells[1..] {
            inner.push_str(&cell.inner_html());
        }
        // `childNodes.length > 0`, so a label cell holding only whitespace still counts.
        if !label_cell.children().is_empty() {
            inner.push_str(r#"<mspace width="2em"></mspace>"#);
            inner.push_str(&label_cell.inner_html());
        }
        let replacement = format!("<mrow>{inner}</mrow>");
        table.replace_with_html(replacement.as_str());
    }
}

/// Clone a math element, flatten tagged-equation tables, and serialize it.
///
/// `to_fragment()` is a genuine deep copy into its own arena, so the live document is never
/// touched -- the property upstream gets from `cloneNode(true)`, and the reason a `<math>` still
/// has its `<mtable>` after extraction. The copy is the only child of the synthetic `<html>`
/// that `to_fragment` builds around it.
fn serialize_normalized_mathml(math_el: &NodeRef<'_>) -> String {
    let frag = math_el.to_fragment();
    let clone = frag
        .root()
        .element_children()
        .into_iter()
        .flat_map(|html| html.element_children())
        .next();
    match clone {
        Some(clone) => {
            flatten_tagged_equation_tables(&clone);
            clone.html().to_string()
        }
        None => math_el.html().to_string(),
    }
}

// --- extraction -------------------------------------------------------------

/// Find MathML for `el`, trying the five sources upstream tries, in order.
///
/// Direct `<math>`, a `data-mathml` attribute, MathJax assistive MathML, KaTeX's hidden MathML,
/// and finally a MathJax v3 CHTML render tree. Returns `None` when the element carries no
/// recoverable MathML at all.
pub fn get_mathml_from_element(el: &NodeRef<'_>) -> Option<MathData> {
    get_mathml_reading(el, false)
}

/// [`get_mathml_from_element`], and under `convert_mathml` (`hark`) what upstream does not read, after its four
/// sources of MathML the page wrote: a MathJax 2 `math/mml` script's MathML, the element's own or its frame's
/// ([`mml_script_data`]); a MediaWiki wrapper's hidden `<math>`; then upstream's MathJax 3 CHTML rebuild, each `mjx-c`'s
/// glyph read from its class and a rebuild with an empty slot none. The rebuilds of the other renderings are
/// [`rebuilt_mathml`]'s, the last resort.
fn get_mathml_reading(el: &NodeRef<'_>, hark: bool) -> Option<MathData> {
    // 1. Direct MathML content
    if tag_name(el) == "math" {
        return Some(MathData {
            mathml: serialize_normalized_mathml(el),
            latex: nonempty_attr(el, "alttext"),
            is_block: attr_eq(el, "display", "block"),
        });
    }

    // 2. MathML in data-mathml attribute
    if let Some(mathml_str) = nonempty_attr(el, "data-mathml") {
        let parsed = Document::from(mathml_str.as_str());
        if let Some(matcher) = MATH_TAG.as_ref() {
            let found = parsed.select_matcher(matcher);
            if let Some(math_element) = found.nodes().first() {
                return Some(MathData {
                    mathml: serialize_normalized_mathml(math_element),
                    latex: nonempty_attr(math_element, "alttext"),
                    is_block: attr_eq(math_element, "display", "block"),
                });
            }
        }
    }

    // 3. MathJax assistive MathML
    if let Some(container) = query_first(el, &ASSISTIVE_MML) {
        // A container without a `<math>` inside falls through to the checks below rather than
        // returning null -- upstream has no `else` here.
        if let Some(math_element) = query_first(&container, &MATH_TAG) {
            // Check both the math element and the container for display mode.
            let is_block = attr_eq(&math_element, "display", "block")
                || attr_eq(&container, "display", "block");
            return Some(MathData {
                mathml: serialize_normalized_mathml(&math_element),
                latex: nonempty_attr(&math_element, "alttext"),
                is_block,
            });
        }
    }

    // 4. KaTeX MathML
    if let Some(katex_mathml) = query_first(el, &KATEX_MATHML_MATH) {
        return Some(MathData {
            mathml: serialize_normalized_mathml(&katex_mathml),
            latex: None,     // LaTeX comes from the annotation instead
            is_block: false, // the container decides
        });
    }

    if hark {
        if let Some(data) = mml_script_data(el) {
            return Some(data);
        }
        if el.has_class("mwe-math-element") {
            if let Some(math_element) = query_first(el, &MATH_TAG) {
                return Some(MathData {
                    mathml: serialize_normalized_mathml(&math_element),
                    latex: nonempty_attr(&math_element, "alttext"),
                    is_block: attr_eq(&math_element, "display", "block"),
                });
            }
        }
    }

    // 5. MathJax v3 CHTML render tree (no assistive MathML / annotation) -- reconstruct MathML
    // from the mjx-* tree. Unrendered mjx-lazy placeholders have no mjx-math and fall through
    // to None (the formula is simply dropped).
    let mjx_math = if tag_name(el) == "mjx-math" {
        Some(*el)
    } else {
        query_first(el, &MJX_MATH)
    };
    if let Some(mjx_math) = mjx_math {
        if let Some(reconstructed) = reconstruct_mjx(&mjx_math, hark) {
            return Some(reconstructed);
        }
    }

    None
}

/// Under `convert_mathml`, MathML rebuilt from a rendering that carries no TeX and no MathML, read only when nothing
/// else is ([`replace_math_elements`]): MathJax 3's SVG (`math_renderings::mathjax_svg_mathml`), KaTeX's HTML
/// (`katex_mathml`), MathJax 2's HTML-CSS and CommonHTML (`mathjax2_mathml`). A formula whose TeX the page wrote keeps
/// that TeX as its `<math>`'s content too, as upstream writes it, rather than the rebuild's glyphs, which a pass reading
/// the formula's text (a heading's) would take instead. A rebuild with an empty slot is none, and a formula whose
/// rendering cannot be read is left as it came.
fn rebuilt_mathml(el: &NodeRef<'_>) -> Option<MathData> {
    use crate::elements::math_renderings::{katex_mathml, mathjax2_mathml, mathjax_svg_mathml};
    let rebuilt = mathjax_svg_mathml(el)
        .or_else(|| katex_mathml(el))
        .or_else(|| is_mathjax2_frame(el).then(|| mathjax2_mathml(el)).flatten())?;
    Some(MathData {
        mathml: rebuilt,
        latex: None,
        is_block: false,
    })
}

// --- MathJax 2: a rendered frame and its source script (`convert_mathml`) ---------------------------------------

/// The classes of MathJax 2's output frames, a rendering's own (`span.MathJax` is HTML-CSS's, `MathJax_CHTML`
/// CommonHTML's) or the display block around one. MathJax 3's `mjx-container` carries `MathJax` too, and is not one.
const MATHJAX2_FRAMES: [&str; 7] = [
    "MathJax",
    "MathJax_Display",
    "MathJax_SVG",
    "MathJax_SVG_Display",
    "MathJax_CHTML",
    "MathJax_MathML",
    "MathJax_PHTML",
];

/// The display blocks MathJax 2 writes around a frame.
const MATHJAX2_DISPLAY_BLOCKS: [&str; 3] =
    ["MathJax_Display", "MathJax_SVG_Display", "MJXc-display"];

fn is_mathjax2_frame(el: &NodeRef<'_>) -> bool {
    !matches!(tag_name(el).as_str(), "mjx-container" | "script")
        && MATHJAX2_FRAMES.iter().any(|class| el.has_class(class))
}

fn is_math_script(el: &NodeRef<'_>) -> bool {
    tag_name(el) == "script"
        && el
            .attr("type")
            .is_some_and(|t| t.trim().to_ascii_lowercase().starts_with("math/"))
}

/// A MathJax 2 frame's own source script: the math script just after the frame, or after the display block that
/// holds it, whose id is the frame's without its `-Frame` (MathJax 2 names them `MathJax-Element-N-Frame` and
/// `MathJax-Element-N`); any id when the frame carries none. Upstream reads the first TeX script anywhere in the
/// frame's parent, so every formula of a paragraph took the first one's TeX and the sweep after it took the rest's
/// scripts: in `Since f commutes with s^0_0`, the second formula was gone.
fn mathjax2_source_script<'a>(el: &NodeRef<'a>) -> Option<NodeRef<'a>> {
    let frame_id = std::iter::once(*el)
        .chain(el.descendants_it())
        .filter(|d| d.is_element())
        .find_map(|d| d.attr("id").filter(|id| id.ends_with("-Frame")))
        .map(|id| id.trim_end_matches("-Frame").to_string());
    let mut anchor = *el;
    for _ in 0..3 {
        if let Some(next) = anchor.next_element_sibling() {
            if is_math_script(&next)
                && frame_id
                    .as_deref()
                    .is_none_or(|id| next.attr("id").is_some_and(|own| &*own == id))
            {
                return Some(next);
            }
        }
        let parent = anchor.parent().filter(|p| {
            p.is_element()
                && MATHJAX2_DISPLAY_BLOCKS
                    .iter()
                    .any(|class| p.has_class(class))
                && p.element_children().len() == 1
        })?;
        anchor = parent;
    }
    None
}

/// The `.MathJax_Preview` just before a MathJax 2 frame or script, or before the display block holding the frame:
/// the TeX or image MathJax shows until it has typeset the formula.
fn mathjax2_preview<'a>(el: &NodeRef<'a>) -> Option<NodeRef<'a>> {
    let mut anchor = *el;
    loop {
        if let Some(prev) = anchor.prev_element_sibling() {
            if prev.has_class("MathJax_Preview") {
                return Some(prev);
            }
        }
        anchor = anchor.parent().filter(|p| {
            p.is_element()
                && MATHJAX2_DISPLAY_BLOCKS
                    .iter()
                    .any(|class| p.has_class(class))
        })?;
    }
}

/// A script's text without the CDATA markers a page's templating wraps it in (`//<![CDATA[ ... //]]>`).
fn strip_cdata(text: &str) -> &str {
    let mut t = js_trim(text);
    for open in ["//<![CDATA[", "% <![CDATA[", "%<![CDATA[", "<![CDATA["] {
        if let Some(rest) = t.strip_prefix(open) {
            t = js_trim(rest);
            break;
        }
    }
    for close in ["//]]>", "% ]]>", "%]]>", "]]>"] {
        if let Some(rest) = t.strip_suffix(close) {
            t = js_trim(rest);
            break;
        }
    }
    t
}

/// The MathML a MathJax 2 `math/mml` script holds (`math/mml; mode=display` is a display formula): `el`'s own when it
/// is one, else a frame's source script's ([`mathjax2_source_script`]). Its text is markup the HTML parser kept as
/// text, read as `data-mathml` is read. The page's depth guard (`depth_guard`) reads a script's content as text, so it
/// never saw this markup's nesting: MathML that would nest past `MAX_NESTING_DEPTH` under the script's own ancestors
/// is not read, and the formula is left as it came.
fn mml_script_data(el: &NodeRef<'_>) -> Option<MathData> {
    use crate::depth_guard::{exceeds_nesting_limit, MAX_NESTING_DEPTH};

    let script = if is_math_script(el) {
        *el
    } else if is_mathjax2_frame(el) {
        mathjax2_source_script(el)?
    } else {
        return None;
    };
    let kind = script.attr("type")?.to_ascii_lowercase();
    if !kind.trim_start().starts_with("math/mml") {
        return None;
    }
    let text = script.text();
    let mathml = strip_cdata(&text);
    let room = MAX_NESTING_DEPTH.saturating_sub(script.ancestors_it(None).count());
    if exceeds_nesting_limit(mathml, room) {
        return None;
    }
    let parsed = Document::from(mathml);
    let math_element = query_first(&parsed.root(), &MATH_TAG)?;
    Some(MathData {
        mathml: serialize_normalized_mathml(&math_element),
        latex: nonempty_attr(&math_element, "alttext"),
        is_block: attr_eq(&math_element, "display", "block") || kind.contains("mode=display"),
    })
}

/// Recover LaTeX that is already present in the page, without converting anything.
///
/// This is `getBasicLatexFromElement`: attributes first, then WordPress LaTeX images, then TeX
/// annotations, then MathJax v2 script tags, then a `<math>`'s own text, then `alt`. Note what
/// it never reads: a `<math>`'s `alttext`. That is upstream's behaviour in the core bundle, and
/// it is why, without `convert_mathml`, a `<math alttext="...">` comes out of [`apply_math_rules`] with its *text*
/// in `data-latex`, not its alttext. Kept as upstream's entry point for the parity tests; [`get_latex_from_element`]
/// gives the order under `convert_mathml`.
pub fn get_basic_latex_from_element(el: &NodeRef<'_>) -> Option<String> {
    basic_latex(written_tex(el), el)
}

/// `getBasicLatexFromElement`'s answer, given what [`written_tex`] found.
fn basic_latex(written: WrittenTex, el: &NodeRef<'_>) -> Option<String> {
    match written {
        WrittenTex::Found(tex) => Some(tex),
        WrittenTex::EmptyScript => None,
        WrittenTex::Absent => text_or_alt(el),
    }
}

/// What [`get_basic_latex_from_element`] reads before its last two fallbacks: TeX the page wrote down.
enum WrittenTex {
    /// From an attribute, a LaTeX image, an annotation or a MathJax script; empty for a whitespace-only annotation,
    /// as upstream returns it.
    Found(String),
    /// A MathJax script, the element's own or its parent's, holding nothing: upstream's search ends there.
    EmptyScript,
    /// None of those: a `<math>`'s own text and the element's `alt` come next.
    Absent,
}

fn written_tex(el: &NodeRef<'_>) -> WrittenTex {
    written_tex_reading(el, false)
}

/// [`written_tex`]'s search, and under `convert_mathml` (`hark`) what upstream does not read of the TeX a page wrote:
/// a `data-tex` without its own delimiters ([`data_tex`]) and Quill's `data-value` beside `data-latex`; an annotation
/// in any TeX encoding ([`TEX_ENCODINGS`]); a MathJax 2 frame's own source script only ([`mathjax2_source_script`]),
/// read past a CDATA wrapper, `data-latex-markup` first; then MathJax 4's TeX on a container's math node
/// ([`mathjax_node_tex`]), WP-KaTeX's TeX span, an SVG's TeX `alt` or `<title>` ([`svg_tex`]), a MediaWiki wrapper's
/// fallback image ([`mediawiki_tex`]), and an `aria-label` that reads as TeX ([`aria_label_tex`]).
fn written_tex_reading(el: &NodeRef<'_>, hark: bool) -> WrittenTex {
    if let Some(v) = nonempty_attr(el, "data-latex") {
        return WrittenTex::Found(v);
    }
    if let Some(v) = nonempty_attr(el, "data-math") {
        return WrittenTex::Found(v);
    }
    if hark {
        if let Some((tex, _)) = data_tex(el) {
            return WrittenTex::Found(tex);
        }
        if el.has_class("ql-formula") {
            if let Some(v) = nonempty_attr(el, "data-value") {
                return WrittenTex::Found(js_trim(&v).to_string());
            }
        }
    }
    if let Some(parent) = el.parent().filter(|p| p.is_element()) {
        if parent.has_class("hurmet-tex") {
            // A hurmet-tex parent with no data-entry falls through rather than returning.
            if let Some(v) = nonempty_attr(&parent, "data-entry") {
                return WrittenTex::Found(v);
            }
        }
    }

    // WordPress LaTeX images
    if tag_name(el) == "img" && el.has_class("latex") {
        // Try alt text first as it's cleaner.
        if let Some(alt) = nonempty_attr(el, "alt") {
            return WrittenTex::Found(alt);
        }
        if let Some(src) = nonempty_attr(el, "src") {
            if let Some(caps) = WP_LATEX_SRC_RE.captures(&src) {
                let raw = caps.get(1).unwrap().as_str();
                // Upstream lets a malformed escape throw out of `decodeURIComponent` here (no
                // try/catch on this path, unlike `decodeLatex`), which would abort the whole
                // standardize pass. We keep the raw text instead; the replacements below then
                // still run, which is what upstream does on the success path.
                let decoded = decode_uri_component(raw).unwrap_or_else(|| raw.to_string());
                // Decode-then-replace is upstream's order, so an *escaped* plus (`%2B`) has
                // already become a literal `+` and is destroyed along with the separators. And
                // `%5C` is already `\` by now, so the second replace only fires on
                // double-encoded input. Ported as written.
                return WrittenTex::Found(decoded.replace('+', " ").replace("%5C", "\\"));
            }
        }
    }

    // LaTeX in annotation
    let annotation = if hark {
        tex_annotation(el)
    } else {
        query_first(el, &TEX_ANNOTATION)
    };
    if let Some(annotation) = annotation {
        let text = annotation.text();
        // Guarded on the *untrimmed* text, so whitespace-only content returns `Some("")`.
        if !text.is_empty() {
            return WrittenTex::Found(js_trim(&text).to_string());
        }
    }

    // KaTeX formats
    if matches_opt(el, &KATEX) {
        if let Some(katex_annotation) = query_first(el, &KATEX_TEX_ANNOTATION) {
            let text = katex_annotation.text();
            if !text.is_empty() {
                return WrittenTex::Found(js_trim(&text).to_string());
            }
        }
    }

    // MathJax scripts
    if matches_opt(el, &TEX_SCRIPT) || matches_opt(el, &TEX_DISPLAY_SCRIPT) {
        // `|| null` -- an empty script ends upstream's search (`EmptyScript`) rather than falling through to the
        // element's text.
        return if hark {
            script_tex_reading(el)
        } else {
            script_tex(el)
        };
    }

    if hark {
        if is_mathjax2_frame(el) {
            if let Some(script) = mathjax2_source_script(el).filter(|s| is_tex_script(s)) {
                return script_tex_reading(&script);
            }
        }
        return hark_written_tex(el);
    }

    // Check for sibling script element
    if let Some(parent) = el.parent().filter(|p| p.is_element()) {
        if let Some(sibling_script) = query_first(&parent, &TEX_SCRIPTS) {
            return script_tex(&sibling_script);
        }
    }
    WrittenTex::Absent
}

/// The annotation encodings that hold TeX, matched without regard to case: pluggakuten.se writes `LaTeX`.
const TEX_ENCODINGS: [&str; 5] = [
    "application/x-tex",
    "tex",
    "latex",
    "application/x-latex",
    "text/x-tex",
];

static ANNOTATION: LazyLock<Option<Matcher>> = LazyLock::new(|| compile("annotation"));

/// The first annotation under `el` whose encoding is one of [`TEX_ENCODINGS`].
fn tex_annotation<'a>(el: &NodeRef<'a>) -> Option<NodeRef<'a>> {
    query_all(el, &ANNOTATION).into_iter().find(|a| {
        a.attr("encoding")
            .is_some_and(|e| TEX_ENCODINGS.contains(&js_trim(&e).to_ascii_lowercase().as_str()))
    })
}

fn is_tex_script(script: &NodeRef<'_>) -> bool {
    script
        .attr("type")
        .is_some_and(|t| t.trim().to_ascii_lowercase().starts_with("math/tex"))
}

/// A MathJax script's TeX under `convert_mathml`: Confluence's `data-latex-markup`, else its text past a CDATA
/// wrapper (`//<![CDATA[ ... //]]>`, which upstream keeps in the TeX).
fn script_tex_reading(script: &NodeRef<'_>) -> WrittenTex {
    if let Some(markup) = nonempty_attr(script, "data-latex-markup") {
        if !js_trim(&markup).is_empty() {
            return WrittenTex::Found(js_trim(&markup).to_string());
        }
    }
    let text = script.text();
    let tex = strip_cdata(&text);
    if tex.is_empty() {
        WrittenTex::EmptyScript
    } else {
        WrittenTex::Found(tex.to_string())
    }
}

/// A `data-tex` value as TeX, without its own delimiters, and whether they said display (`$$`, `\[`): Centre
/// Mersenne writes `data-tex="$L^2$"` around the formula's MathML. A flag (`inline`, Habr's on its formula images) is
/// no TeX, nor is a value holding several delimited spans.
fn data_tex(el: &NodeRef<'_>) -> Option<(String, bool)> {
    let raw = nonempty_attr(el, "data-tex")?;
    if is_flag(&raw) {
        return None;
    }
    if let Some((inner, display)) = strip_tex_delimiters(&raw) {
        return Some((inner.to_string(), display));
    }
    let trimmed = js_trim(&raw);
    let delimited =
        holds_unescaped_dollar(trimmed) || trimmed.contains("\\(") || trimmed.contains("\\[");
    (!trimmed.is_empty() && !delimited).then(|| (trimmed.to_string(), false))
}

static MATHJAX_NODE_TEX: LazyLock<Option<Matcher>> = LazyLock::new(|| {
    compile(concat!(
        r#"mjx-math[data-latex], [data-mml-node="math"][data-latex], "#,
        r#"mjx-assistive-mml math[data-latex], [data-mml-node="math"][data-semantic-attributes*="latex:"]"#
    ))
});

/// MathJax 4's TeX for a container: the `data-latex` it writes on `mjx-math`, on the SVG's `g[data-mml-node="math"]`
/// and on the assistive `<math>`, never on `mjx-container`; or the `latex` entry of the math node's
/// `data-semantic-attributes` ([`semantic_attribute`]). Only a container, its math node or its SVG reads it, so a
/// glyph's own `data-latex` (MathJax 4 writes one on every node) is never the formula's.
fn mathjax_node_tex(el: &NodeRef<'_>) -> Option<String> {
    if !matches!(tag_name(el).as_str(), "mjx-container" | "mjx-math" | "svg")
        && !el.attr("data-mml-node").is_some_and(|n| &*n == "math")
    {
        return None;
    }
    let node = std::iter::once(*el)
        .filter(|n| matches_opt(n, &MATHJAX_NODE_TEX))
        .chain(query_first(el, &MATHJAX_NODE_TEX))
        .next()?;
    if let Some(tex) = nonempty_attr(&node, "data-latex").filter(|t| !js_trim(t).is_empty()) {
        return Some(js_trim(&tex).to_string());
    }
    let attributes = node.attr("data-semantic-attributes")?;
    let tex = js_trim(semantic_attribute(&attributes, "latex")?);
    (!tex.is_empty()).then(|| tex.to_string())
}

/// The entry names speech-rule-engine writes in a `data-semantic-attributes`: the only ones in about 13,000 such
/// attributes of our pages.
const SEMANTIC_ATTRIBUTE_NAMES: [&str; 3] = ["latex", "texclass", "href"];

/// The value of `key` in a `data-semantic-attributes`, which speech-rule-engine writes as `key:value` entries joined
/// by `;` (`latex:\frac{a}{b};texclass:ORD`) and does not escape. An entry ends only at a `;` after an even run of
/// backslashes (none, or TeX's `\\` line break; `\;` is TeX's thin space) followed by the name of an entry it writes
/// ([`SEMANTIC_ATTRIBUTE_NAMES`]) and its `:`, so a `;` in the TeX (`\;f:X`, `\Gamma;x:A`, `f(x;y)`) stays in the
/// value; a key is matched whole, so `mylatex` is not `latex`.
fn semantic_attribute<'a>(attributes: &'a str, key: &str) -> Option<&'a str> {
    let starts_entry = |at: usize| {
        let backslashes = attributes[..at]
            .bytes()
            .rev()
            .take_while(|&b| b == b'\\')
            .count();
        let rest = &attributes[at + 1..];
        backslashes % 2 == 0
            && SEMANTIC_ATTRIBUTE_NAMES.iter().any(|name| {
                rest.strip_prefix(name)
                    .is_some_and(|after| after.starts_with(':'))
            })
    };
    let mut entry_start = 0;
    let mut entries: Vec<&str> = Vec::new();
    for (at, _) in attributes.match_indices(';') {
        if starts_entry(at) {
            entries.push(&attributes[entry_start..at]);
            entry_start = at + 1;
        }
    }
    entries.push(&attributes[entry_start..]);
    entries.into_iter().find_map(|entry| {
        let (name, value) = entry.split_once(':')?;
        (js_trim(name) == key).then_some(value)
    })
}

/// The TeX an SVG formula carries: `alt` on the `<svg>` (max-academy writes it on MathJax 3's), a `<title>` that is
/// MathJax-node's TeX (`svg.mathjax`) or reads as TeX, an `aria-label` that reads as TeX. `el` is the `<svg>` or the
/// `mjx-container` around it.
fn svg_tex(el: &NodeRef<'_>) -> Option<String> {
    let svg = if tag_name(el) == "svg" {
        *el
    } else if tag_name(el) == "mjx-container" {
        el.element_children()
            .into_iter()
            .find(|c| tag_name(c) == "svg")?
    } else {
        return None;
    };
    if let Some(alt) = nonempty_attr(&svg, "alt").filter(|a| !js_trim(a).is_empty()) {
        return Some(js_trim(&alt).to_string());
    }
    if let Some(title) = svg
        .element_children()
        .into_iter()
        .find(|c| tag_name(c) == "title")
    {
        let text = js_trim(&title.text()).to_string();
        if !text.is_empty() && (svg.has_class("mathjax") || reads_as_tex(&text)) {
            return Some(text);
        }
    }
    nonempty_attr(&svg, "aria-label").filter(|label| reads_as_tex(label))
}

static MWE_FALLBACK_IMAGE: LazyLock<Option<Matcher>> = LazyLock::new(|| {
    compile("img.mwe-math-fallback-image-inline[alt], img.mwe-math-fallback-image-display[alt]")
});
static LATEX_MATH: LazyLock<Option<Matcher>> = LazyLock::new(|| compile("math[data-latex]"));

/// A MediaWiki formula wrapper's TeX when it holds no annotation: the `<math data-latex>` the image step made of its
/// fallback image, else that image's alt. Kept as the annotation's is, `{\displaystyle ...}` and all.
fn mediawiki_tex(el: &NodeRef<'_>) -> Option<String> {
    if !el.has_class("mwe-math-element") {
        return None;
    }
    query_all(el, &LATEX_MATH)
        .into_iter()
        .find_map(|m| nonempty_attr(&m, "data-latex"))
        .or_else(|| query_first(el, &MWE_FALLBACK_IMAGE).and_then(|img| nonempty_attr(&img, "alt")))
        .map(|tex| js_trim(&tex).to_string())
        .filter(|tex| !tex.is_empty())
}

/// An `aria-label` that reads as TeX: the formula's own (LessWrong's `mjx-container`), or for KaTeX the one on the
/// element wrapping the formula alone (ems.press's `span[role="math"]`, techno-science's), KaTeX's HTML-only output
/// carrying no TeX of its own. Speech (`upper T greater than upper R`) does not read as TeX.
fn aria_label_tex(el: &NodeRef<'_>) -> Option<String> {
    if let Some(label) = nonempty_attr(el, "aria-label").filter(|l| reads_as_tex(l)) {
        return Some(js_trim(&label).to_string());
    }
    if !(el.has_class("katex") || el.has_class("katex-display") || el.has_class("katex-html")) {
        return None;
    }
    let mut node = *el;
    let wrapper = loop {
        let parent = node.parent().filter(|p| p.is_element())?;
        if parent.has_class("katex") || parent.has_class("katex-display") {
            node = parent;
            continue;
        }
        break parent;
    };
    if wrapper.element_children().len() != 1 {
        return None;
    }
    nonempty_attr(&wrapper, "aria-label")
        .filter(|l| reads_as_tex(l))
        .map(|l| js_trim(&l).to_string())
}

/// What [`written_tex_reading`] reads under `convert_mathml` after every source upstream reads.
fn hark_written_tex(el: &NodeRef<'_>) -> WrittenTex {
    let found = mathjax_node_tex(el)
        .or_else(|| {
            let wp_katex = el.has_class("katex-eq") || el.has_class("wp-katex-eq");
            // rendered in a browser, the span holds KaTeX's output, whose annotation is read above
            (wp_katex
                && !el
                    .descendants_it()
                    .any(|d| d.is_element() && d.has_class("katex")))
            .then(|| js_trim(&el.text()).to_string())
            .filter(|tex| !tex.is_empty())
        })
        .or_else(|| svg_tex(el))
        .or_else(|| mediawiki_tex(el))
        .or_else(|| aria_label_tex(el));
    match found {
        Some(tex) => WrittenTex::Found(tex),
        None => WrittenTex::Absent,
    }
}

fn script_tex(script: &NodeRef<'_>) -> WrittenTex {
    let text = js_trim(&script.text()).to_string();
    if text.is_empty() {
        WrittenTex::EmptyScript
    } else {
        WrittenTex::Found(text)
    }
}

/// The last two fallbacks of `getBasicLatexFromElement`, after every source of written TeX.
fn text_or_alt(el: &NodeRef<'_>) -> Option<String> {
    // For <math> elements, textContent gives clean Unicode (e.g. "f'", "a~").
    // Only safe for <math> -- other containers (mjx-container, .katex) have garbage textContent.
    if tag_name(el) == "math" {
        let text = js_trim(&el.text()).to_string();
        if !text.is_empty() {
            return Some(text);
        }
    }

    // Fallback to alt text only
    nonempty_attr(el, "alt")
}

/// LaTeX for a math element: what the page already carried, else a conversion of its MathML.
///
/// This is `math.full.ts`'s `getLatexFromElement`, the one place the full bundle adds to
/// `math.core.ts`. The conversion is what rescues MathJax's assistive MathML, which ships the
/// `<math>` and no TeX at all.
///
/// Upstream calls `getMathMLFromElement` a second time inside this function; it is pure, so the
/// caller's result is passed in instead. Note that [`get_basic_latex_from_element`] can return
/// `Some("")` for a whitespace-only annotation, and upstream's `if (basicLatex)` treats that as
/// a miss -- hence the emptiness filter rather than a plain `?`.
///
/// With `convert_mathml` ([`crate::core::Divergences::convert_mathml`], which says why) the order is: TeX the page
/// wrote; a `<math>`'s `alttext` when it reads as TeX ([`reads_as_tex`]; LaTeXML and Wikipedia write TeX there, PMC
/// and MathJax's accessibility layer write words such as `greater than 500,000`, and upstream never reads it); the
/// conversion; then the element's text and `alt`, when the conversion fails or is empty.
///
/// # Arguments
///
/// * `el` - the math element being transformed.
/// * `math_data` - the element's MathML, as [`get_mathml_from_element`] returned it.
/// * `convert_mathml` - convert the MathML before falling back to the element's text and `alt`.
///
/// # Returns
///
/// The LaTeX for the element, or `None` when the page carried none and the MathML could not be
/// converted (upstream catches the converter's throw and returns `null` the same way).
pub fn get_latex_from_element(
    el: &NodeRef<'_>,
    math_data: Option<&MathData>,
    convert_mathml: bool,
) -> Option<String> {
    let converted = || {
        math_data
            .filter(|data| !data.mathml.is_empty())
            .and_then(|data| mathml_to_latex(&data.mathml))
    };
    let written = written_tex_reading(el, convert_mathml);
    if !convert_mathml {
        return basic_latex(written, el)
            .filter(|s| !s.is_empty())
            .or_else(converted);
    }
    if let WrittenTex::Found(tex) = &written {
        if !tex.is_empty() {
            return Some(tex.clone());
        }
    }
    if let Some(alttext) = math_data
        .and_then(|data| data.latex.as_deref())
        .filter(|s| reads_as_tex(s))
    {
        return Some(alttext.to_string());
    }
    converted()
        .filter(|s| !s.is_empty())
        .or_else(|| basic_latex(written, el).filter(|s| !s.is_empty()))
}

/// Decide whether a math element should render as a block.
///
/// Nine checks in upstream's order; the first that fires wins. Checks 6, 7 and 9 *return*
/// rather than fall through, so a `.katex` outside a `.katex-display` is inline even where a
/// later check would have said otherwise.
pub fn is_block_display(el: &NodeRef<'_>) -> bool {
    // Check explicit display attribute
    if attr_eq(el, "display", "block") {
        return true;
    }

    // Check common class names. Note how loose this is: any class containing "block" or
    // "display" anywhere in it counts, "inline-block" included.
    let class_names = class_name(el).to_lowercase();
    if class_names.contains("display") || class_names.contains("block") {
        return true;
    }

    // Check container classes
    if BLOCK_CONTAINER
        .as_ref()
        .is_some_and(|m| closest_match(el, m).is_some())
    {
        return true;
    }

    // Check if preceded by block element
    if el
        .prev_element_sibling()
        .is_some_and(|prev| tag_name(&prev) == "p")
    {
        return true;
    }

    // Check specific formats
    if matches_opt(el, &MWE_DISPLAY) {
        return true;
    }

    // KaTeX elements are inline by default; only block if explicitly marked as display.
    if matches_opt(el, &KATEX) {
        return KATEX_DISPLAY
            .as_ref()
            .is_some_and(|m| closest_match(el, m).is_some());
    }

    // Check MathJax v3 display attribute
    if el.has_attr("display") {
        return attr_eq(el, "display", "true");
    }

    // Check MathJax script display attribute
    if matches_opt(el, &TEX_DISPLAY_SCRIPT) {
        return true;
    }

    // Check parent container display attribute
    if let Some(container) = HAS_DISPLAY_ATTR.as_ref().and_then(|m| closest_match(el, m)) {
        return attr_eq(&container, "display", "true");
    }

    false
}

/// True when a string carries a multi-letter LaTeX command (upstream's `LOOKS_LIKE_LATEX_RE`).
///
/// `standardizeContent` uses it to decide whether an image's `alt` text is really a formula.
pub fn looks_like_latex(s: &str) -> bool {
    LOOKS_LIKE_LATEX_RE.is_match(s)
}

/// A URL query value as text: `+` a space, then percent-escapes decoded; `None` for a malformed escape.
fn decode_query_value(raw: &str) -> Option<String> {
    decode_uri_component(&raw.replace('+', " "))
}

/// Decode a URL-encoded string and return it if it contains a LaTeX command.
fn decode_latex(raw: &str) -> Option<String> {
    let decoded = decode_query_value(raw)?;
    if LOOKS_LIKE_LATEX_RE.is_match(&decoded) {
        Some(decoded)
    } else {
        None
    }
}

/// Extract LaTeX from an image `src` by detecting URL-encoded LaTeX commands.
///
/// Works with any LaTeX rendering service without hardcoding domain names: named query
/// parameters first, then the whole query string as bare LaTeX (CodeCogs, mimeTeX), then path
/// segments that contain an encoded backslash, scanned from the last segment backwards.
pub fn extract_latex_from_image_src(src: &str) -> Option<String> {
    locate_src_tex(src).map(|(_, latex)| latex)
}

/// Where [`extract_latex_from_image_src`] finds an image's TeX in its `src`: the value as the URL writes it, and
/// upstream's reading of it (`+` a space, percent-escapes decoded).
fn locate_src_tex(src: &str) -> Option<(&str, String)> {
    for re in LATEX_PARAM_REGEXES.iter() {
        if let Some(caps) = re.captures(src) {
            let raw = caps.get(1).unwrap().as_str();
            if let Some(latex) = decode_latex(raw) {
                return Some((raw, latex));
            }
        }
    }

    if let Some(caps) = QUERY_RE.captures(src) {
        let raw = caps.get(1).unwrap().as_str();
        if let Some(latex) = decode_latex(raw) {
            return Some((raw, latex));
        }
    }

    let path_part = src.split('?').next().unwrap_or("");
    for segment in path_part.split('/').rev() {
        if PERCENT_5C_RE.is_match(segment) {
            if let Some(latex) = decode_latex(segment) {
                return Some((segment, latex));
            }
        }
    }

    None
}

// --- formula images without a TeX command (`Divergences::formula_images`) -----------------------

/// The images the maths rule reads its TeX from directly ([`written_tex`]): a WordPress `latex.php` image, by
/// `MATH_SELECTORS`' first entry, and one carrying `data-latex` or `data-math`. An image a math attribute only flags
/// (Habr's `data-tex="inline"`) is not among them: the rule would fall back to its alt, delimiters and all.
static MATH_RULE_IMAGES: LazyLock<Option<Matcher>> = LazyLock::new(|| {
    compile(&format!(
        "{}, img[data-latex], img[data-math]",
        MATH_SELECTORS[0]
    ))
});

/// The classes formula images are drawn with, their TeX in the alt: AoPS's `latex` and `latexcenter`; QuickLaTeX's
/// `ql-img-inline-formula` and `ql-img-displayed-equation`; Doxygen's `formulaInl` and `formulaDsp`; Sphinx
/// imgmath's `math`; `tex` (sdamgia, ilemaths, MediaWiki's texvc copies); Open Problem Garden's `teximage`; schullv's
/// `mathjax-formula`. A token of the class attribute must be one of these exactly: `latexpage` and `latex-figure` are
/// not.
pub const FORMULA_IMAGE_CLASSES: [&str; 10] = [
    "latex",
    "latexcenter",
    "ql-img-inline-formula",
    "ql-img-displayed-equation",
    "formulaInl",
    "formulaDsp",
    "math",
    "tex",
    "teximage",
    "mathjax-formula",
];

/// The classes of [`FORMULA_IMAGE_CLASSES`] that say the formula is displayed: QuickLaTeX's and Doxygen's. AoPS's
/// `latexcenter` does not; its alt's own delimiters say it.
const DISPLAY_FORMULA_IMAGE_CLASSES: [&str; 2] = ["ql-img-displayed-equation", "formulaDsp"];

/// The title QuickLaTeX gives every image it renders, whatever its class.
const QUICKLATEX_TITLE: &str = "Rendered by QuickLaTeX.com";

/// The TeX renderers a `src` names before its query, host or path, in any case: CodeCogs' `png.latex`, AoPS's
/// `latex.` host, `mimetex.cgi`, `mathtex.cgi`. Google Charts names one in its query instead ([`TEX_CHART`]).
const TEX_RENDERERS: [&str; 3] = ["latex", "mimetex", "mathtex"];
/// Google Charts' TeX chart type, in a `src`'s query: `cht=qr`, a QR code of its `chl`, is not one.
const TEX_CHART: &str = r"[?&]cht=tx(?:&|$)";

/// [`TEX_RENDERERS`], read in a `src` before its query ([`names_tex_renderer`]).
static TEX_RENDERER_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(&format!("(?i){}", TEX_RENDERERS.join("|"))).unwrap());
/// [`TEX_CHART`], in any case.
static TEX_CHART_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(&format!("(?i){TEX_CHART}")).unwrap());

/// The image step's renderer test: whether a `src` names a TeX renderer before its query ([`TEX_RENDERER_RE`]) or is
/// Google's TeX chart ([`TEX_CHART_RE`]), in any case. An image whose alt is the TeX such a URL carries is a formula
/// ([`alt_repeats_src`]).
fn names_tex_renderer(src: &str) -> bool {
    let before_query = src.split('?').next().unwrap_or("");
    TEX_RENDERER_RE.is_match(before_query) || TEX_CHART_RE.is_match(src)
}

/// [`names_tex_renderer`] as one regular expression that Python's `re` and Rust's `regex` read alike, its case-blind
/// flag inside it: a `src` it is found in (`re.search(pattern, src)`) names a TeX renderer before its query or is
/// Google's TeX chart, and its image is one the image step may convert by its `src`, when the alt is the TeX the URL
/// carries. [`formula_image_selectors`] name such images only in the spellings pages write, since lxml's CSS has no
/// case-blind match: a caller searches each image's `src` with this to find the rest (`MimeTex.cgi`, `MathTex.cgi`).
pub fn formula_image_src_pattern() -> String {
    format!(r"(?i)^[^?]*(?:{})|{TEX_CHART}", TEX_RENDERERS.join("|"))
}

/// A `src` in a cache of TeX images, named by a hash of the TeX the alt holds: QuickLaTeX's
/// `ql-cache/quicklatex.com-<hash>`, Sphinx imgmath's `_images/math/<sha1>`, Open Problem Garden's
/// `files/tex/<sha1>`, sdamgia's `formula/svg/`, SPIP's `local/cache-TeX/`, KöMaL's `keplet.cgi?k=`.
static TEX_CACHE_SRC_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r"quicklatex\.com-|_images/math/[0-9a-f]{40}\.|files/tex/[0-9a-f]{40}\.|formula/svg/|",
        r"local/cache-TeX/|keplet\.cgi\?k="
    ))
    .unwrap()
});

/// A `src` in a cache of TeX images whose alt is the TeX when its title repeats it: SPIP's thumbnails of its TeX
/// images (`local/cache-vignettes/L71xH21/<md5>-<hash>.png`; a photo's thumbnail is `arton12-<hash>.jpg`), and the
/// numbered equation images of `<page>_eq0218.gif`.
static TITLED_TEX_CACHE_SRC_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"cache-vignettes/L\d+xH\d+/[0-9a-f]{32}-|_eq\d+\.(?:gif|png)(?:$|\?)").unwrap()
});

/// The CSS selectors of every image the image step can turn into a formula, with one for each class of
/// [`FORMULA_IMAGE_CLASSES`] ([`formula_image_selector_list`]): images whose `src` or alt holds a backslash (any TeX
/// command), whose alt holds a dollar sign, whose `src` names a renderer ([`TEX_RENDERERS`], [`TEX_CHART`], in the
/// spellings pages write; CSS has no case-blind match lxml reads, and [`formula_image_src_pattern`] names the rest) or
/// a TeX cache ([`TEX_CACHE_SRC_RE`], [`TITLED_TEX_CACHE_SRC_RE`]), or QuickLaTeX's title. With that pattern, wider
/// than what the step converts, never narrower: `tests::the_selectors_name_every_image_the_step_converts` holds them
/// to it.
const FORMULA_IMAGE_SELECTOR_LIST: [&str; 23] = [
    r#"img[src*="\\"]"#,
    r#"img[src*="%5c"]"#,
    r#"img[src*="%5C"]"#,
    r#"img[alt*="\\"]"#,
    r#"img[alt*="$"]"#,
    r#"img[src*="latex"]"#,
    r#"img[src*="Latex"]"#,
    r#"img[src*="LaTeX"]"#,
    r#"img[src*="LATEX"]"#,
    r#"img[src*="mimetex"]"#,
    r#"img[src*="mimeTeX"]"#,
    r#"img[src*="mathtex"]"#,
    r#"img[src*="mathTeX"]"#,
    r#"img[src*="cht=tx"]"#,
    r#"img[src*="quicklatex.com-"]"#,
    r#"img[src*="_images/math/"]"#,
    r#"img[src*="files/tex/"]"#,
    r#"img[src*="formula/svg/"]"#,
    r#"img[src*="cache-TeX/"]"#,
    r#"img[src*="keplet.cgi"]"#,
    r#"img[src*="cache-vignettes/"]"#,
    r#"img[src*="_eq"]"#,
    r#"img[title="Rendered by QuickLaTeX.com"]"#,
];

/// [`FORMULA_IMAGE_SELECTOR_LIST`] and an `img.<class>` for each of [`FORMULA_IMAGE_CLASSES`]: what a caller selects
/// in its own tree, with the images whose `src` [`formula_image_src_pattern`] is found in, to find every image
/// [`standardize_math`] may turn into a formula. An image they name may still be no formula, and `standardize_math`
/// then answers `None` for it.
pub fn formula_image_selector_list() -> Vec<String> {
    FORMULA_IMAGE_SELECTOR_LIST
        .iter()
        .map(|selector| selector.to_string())
        .chain(
            FORMULA_IMAGE_CLASSES
                .iter()
                .map(|class| format!("img.{class}")),
        )
        .collect()
}

/// [`formula_image_selector_list`] joined by commas, one selector a caller's CSS engine reads whole.
pub fn formula_image_selectors() -> String {
    formula_image_selector_list().join(", ")
}

/// The delimiters a formula's own text can carry, longest first: `$$..$$` and `\[..\]` say display, `\(..\)` and
/// `$..$` inline.
const TEX_DELIMITERS: [(&str, &str, bool); 4] = [
    ("$$", "$$", true),
    ("\\[", "\\]", true),
    ("\\(", "\\)", false),
    ("$", "$", false),
];

/// Whether `text` holds a `$` that is a delimiter: one after an even run of backslashes (none, or TeX's `\\`), not
/// TeX's dollar sign `\$`.
fn holds_unescaped_dollar(text: &str) -> bool {
    let mut backslashes = 0usize;
    for c in text.chars() {
        if c == '$' && backslashes.is_multiple_of(2) {
            return true;
        }
        backslashes = if c == '\\' { backslashes + 1 } else { 0 };
    }
    false
}

/// A formula's TeX without its own delimiters, and whether they said display: `$x$` is `x` inline, `$$x$$` and
/// `\[x\]` display; `None` when the text is not one delimited span: no delimiters, two spans (`$x$ and $y$`,
/// `\(x\) and \(y\)`), or a dollar span holding another delimiter `$` (`$$ - $$$`, `$$$$$`, `$$$x$$$`, `$a\\$b$`).
/// `\$` is TeX's dollar sign (`$\$20$`), and a closing delimiter after an odd run of backslashes is escaped (`$x\$`).
///
/// The `<math>` the TeX goes into gets its delimiters from the markdown step, so the TeX must not keep its own:
/// AoPS's alt `$x$` came out `$$x$$`.
fn strip_tex_delimiters(tex: &str) -> Option<(&str, bool)> {
    let trimmed = js_trim(tex);
    TEX_DELIMITERS
        .into_iter()
        .find_map(|(open, close, display)| {
            let inner = trimmed.strip_prefix(open)?.strip_suffix(close)?;
            if !inner
                .chars()
                .rev()
                .take_while(|&c| c == '\\')
                .count()
                .is_multiple_of(2)
            {
                return None;
            }
            let one_span = if open.starts_with('$') {
                !holds_unescaped_dollar(inner)
            } else {
                !inner.contains(close)
            };
            (one_span && !js_trim(inner).is_empty()).then(|| (js_trim(inner), display))
        })
}

/// Whether a dollar-delimited alt has whitespace just inside its delimiters (`$ SALE $`, `$$ SALE $$`): a banner or a
/// price, not the TeX LaTeX2HTML writes, when nothing but its delimiters says formula.
fn spaced_inside_dollars(alt: &str) -> bool {
    let width = if alt.starts_with("$$") { 2 } else { 1 };
    let is_space = |c: Option<char>| c.is_some_and(|c| JS_WS_CHARS.contains(&c));
    alt.starts_with('$')
        && alt.len() > 2 * width
        && (is_space(alt[width..].chars().next())
            || is_space(alt[..alt.len() - width].chars().next_back()))
}

/// Whether TeX holds a mark of TeX -- a command, a group, a sub- or superscript -- as `$ T_1$` and `$ \ell $` do and
/// `$ SALE $` does not.
fn has_tex_mark(tex: &str) -> bool {
    tex.contains(['\\', '^', '_', '{'])
}

/// Whether an alt reads as words rather than TeX: it holds a soft hyphen, as sdamgia's spoken formulas do
/// (`дробь: чис\u{ad}ли\u{ad}тель`), or three words of four letters or more and nothing TeX or an equation writes
/// (`\`, `^`, `_`, braces, `=`, `+`, `<`, `>`) -- a page title an SEO plugin wrote into every image's alt, as on copies
/// of QuickLaTeX pages. A formula image's class or `src` says formula; its alt says what, and words are not TeX.
fn reads_as_words(alt: &str) -> bool {
    if alt.contains('\u{ad}') {
        return true;
    }
    if alt.contains(['\\', '^', '_', '{', '}', '=', '+', '<', '>']) {
        return false;
    }
    alt.split(|c: char| !c.is_alphanumeric())
        .filter(|word| word.chars().count() >= 4 && word.chars().all(char::is_alphabetic))
        .count()
        >= 3
}

/// The character references a TeX image's URL or alt can carry after the page's own HTML is decoded: CodeCogs'
/// `&space;` and `&plus;`, which its editor writes for a space and a plus, and markup escaped twice (`&amp;lt;`).
static TEX_ENTITY_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"&(space|plus|nbsp|amp|lt|gt|quot|apos|#[0-9]{1,7}|#[xX][0-9a-fA-F]{1,6});")
        .unwrap()
});

/// `tex` with the references [`TEX_ENTITY_RE`] names decoded once; a numeric one naming no character is left.
fn decode_tex_entities(tex: &str) -> String {
    TEX_ENTITY_RE
        .replace_all(tex, |caps: &regex::Captures<'_>| {
            let name = &caps[1];
            let decoded = match name {
                "space" | "nbsp" => Some(' '),
                "plus" => Some('+'),
                "amp" => Some('&'),
                "lt" => Some('<'),
                "gt" => Some('>'),
                "quot" => Some('"'),
                "apos" => Some('\''),
                _ => {
                    let digits = &name[1..];
                    let code = match digits.strip_prefix(['x', 'X']) {
                        Some(hex) => u32::from_str_radix(hex, 16).ok(),
                        None => digits.parse().ok(),
                    };
                    code.and_then(char::from_u32)
                }
            };
            decoded.map_or_else(|| caps[0].to_string(), String::from)
        })
        .into_owned()
}

/// The rendering directives mathTeX, mimeTeX and CodeCogs read from the head of a formula's URL, which are no part of
/// the formula: an image format (`\png`, `\gif`), its resolution (`\dpi{150}`), its colours and background
/// (`\definecolor{c}{RGB}{47,47,47}`, `\bg_white`, `\bg{white}`), its font (`\fn_cm`), `\inline`, `\usepackage{..}`.
static IMAGE_DIRECTIVE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r"\\(?:png|gif|svg|jpe?g|inline|opaque|reverse|nodepth)\b\s*|",
        r"\\(?:dpi|density|gammacorrection|bg|usepackage)\s*(?:\[[^\]]*\])?\{[^{}]*\}\s*|",
        r"\\(?:bg|fn|fg)_[a-zA-Z]+\s*|",
        r"\\definecolor\s*\{[^{}]*\}\s*\{[^{}]*\}\s*\{[^{}]*\}\s*"
    ))
    .unwrap()
});

/// `tex` without the directives [`IMAGE_DIRECTIVE_RE`] names, and out of a `\color{name}{...}` that wraps the whole of
/// what is left, as mathTeX's colour is written around the formula (`\color{mgray}{H=\sqrt{2}}`).
fn strip_image_directives(tex: &str) -> String {
    let stripped = IMAGE_DIRECTIVE_RE.replace_all(tex, "");
    let trimmed = js_trim(&stripped);
    color_wrapped(trimmed).unwrap_or(trimmed).to_string()
}

/// What `\color{name}{...}` wraps when it is the whole of `tex`; `None` otherwise.
fn color_wrapped(tex: &str) -> Option<&str> {
    let rest = tex.strip_prefix("\\color")?.trim_start();
    let rest = rest.strip_prefix('{')?;
    let rest = &rest[rest.find('}')? + 1..];
    let body = rest.trim_start().strip_prefix('{')?;
    let mut depth = 1usize;
    let mut escaped = false;
    for (at, c) in body.char_indices() {
        match c {
            _ if escaped => escaped = false,
            '\\' => escaped = true,
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return (at + 1 == body.len()).then(|| js_trim(&body[..at]));
                }
            }
            _ => {}
        }
    }
    None
}

/// What two writings of one formula agree on: references decoded, directives and a colour wrapper left out
/// ([`strip_image_directives`]), and neither whitespace nor `+`, which one reads as a space where the other keeps it.
fn tex_key(tex: &str) -> String {
    strip_image_directives(&decode_tex_entities(tex))
        .chars()
        .filter(|c| !c.is_whitespace() && *c != '+')
        .collect()
}

/// Whether a URL's value was never form-encoded: it holds a character form encoding escapes (a space, a backslash, a
/// brace, `^`, `|`), so a `+` in it is a plus, not a space -- ilemaths' `latex-0.tex?p \in \mathbb{R}^+`, a mimeTeX
/// `?F_0(x)+\sum_t`.
fn never_form_encoded(raw: &str) -> bool {
    raw.contains([' ', '\\', '{', '}', '^', '|', '"', '<', '>'])
}

/// The TeX a URL's value writes, as the page meant it: percent-escapes decoded, a `+` a space only in a value that was
/// form-encoded ([`never_form_encoded`]), CodeCogs' references decoded and the renderer's directives left out
/// ([`strip_image_directives`]). Upstream's reading turns every `+` into a space (`\mathbb{R}^+` became `\mathbb{R}^`)
/// and keeps the rest; `None` for a malformed escape, which upstream does not read either.
fn read_src_tex(raw: &str) -> Option<String> {
    let decoded = if never_form_encoded(raw) {
        decode_uri_component(raw)?
    } else {
        decode_query_value(raw)?
    };
    Some(strip_image_directives(&decode_tex_entities(&decoded))).filter(|tex| !tex.is_empty())
}

/// Whether `alt` is the TeX a rendering service's URL carries -- a `latex`/`tex`/`eq`/`math`/`chl` parameter, or the
/// whole query (CodeCogs, mimeTeX), read with `+` as a space or as itself -- up to [`tex_key`] (whitespace, `+`,
/// CodeCogs' `&space;`, a renderer's directives), in a `src` that names a TeX renderer before its query. What
/// [`extract_latex_from_image_src`] reads only when the TeX holds a command, which `f(x)` or `2^n` does not.
fn alt_repeats_src(alt: &str, src: &str) -> bool {
    let want = tex_key(alt);
    if want.is_empty() || !names_tex_renderer(src) {
        return false;
    }
    LATEX_PARAM_REGEXES
        .iter()
        .chain(std::iter::once(&*QUERY_RE))
        .filter_map(|re| re.captures(src))
        .flat_map(|caps| {
            let raw = caps.get(1).unwrap().as_str();
            [decode_query_value(raw), decode_uri_component(raw)]
        })
        .flatten()
        .any(|tex| tex_key(&tex) == want)
}

/// An alt that is a file's path: a Windows path, a drive letter, `:\` and a name, with none of TeX's braces, scripts
/// or dollars (`C:\Users\...`, whose `\Users` upstream's test reads as a command; `f:\mathbb{R}` and `T:\ V` are TeX),
/// or a name ending in an image file's extension (`...\x.jpg`, `\Images\logo.PNG`).
static FILE_PATH_ALT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)^[a-z]:\\[^\s{}^_$][^{}^_$]*$|\.(?:jpe?g|png|gif|webp|bmp|svg|tiff?|ico|avif|heic)$",
    )
    .unwrap()
});

/// Whether an image's alt is a file's path ([`FILE_PATH_ALT_RE`]), no formula: gamesfreezer's screenshots carry
/// `C:\Users\...\x.jpg`, which upstream's test reads as TeX by its `\Users`.
fn file_path_alt(alt: &str) -> bool {
    FILE_PATH_ALT_RE.is_match(js_trim(alt))
}

/// A figure's LaTeX source in an image's alt (`\includegraphics`, `\epsfig`, `\psfig`, `\epsfbox`, `\epsffile`), which
/// LaTeX2HTML writes for a figure's image and upstream's test reads as TeX by its command: a figure, no formula
/// (dsprelated.com's `$\includegraphics[width=\twidth]{eps/speechspgm}$`, heasarc.gsfc.nasa.gov's).
static FIGURE_COMMAND_ALT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\\(?:includegraphics|epsfig|psfig|epsfbox|epsffile)(?:[^A-Za-z]|$)").unwrap()
});

/// Whether an image's alt is no formula though it may read as TeX: a file's path ([`FILE_PATH_ALT_RE`]) or a
/// figure's LaTeX source ([`FIGURE_COMMAND_ALT_RE`]).
fn not_formula_alt(alt: &str) -> bool {
    file_path_alt(alt) || FIGURE_COMMAND_ALT_RE.is_match(alt)
}

/// Whether an image's alt is AoPS's Asymptote source (`[asy] draw(...); [/asy]`): a diagram's code, not a formula,
/// though its labels may hold TeX commands.
fn asymptote_alt(img: &NodeRef<'_>) -> bool {
    img.attr("alt")
        .is_some_and(|alt| js_trim(&alt).starts_with("[asy]"))
}

/// Whether an image's class is one of [`FORMULA_IMAGE_CLASSES`], and whether one says display.
fn formula_image_class(img: &NodeRef<'_>) -> (bool, bool) {
    let class = class_name(img);
    let tokens = || class.split_ascii_whitespace();
    (
        tokens().any(|token| FORMULA_IMAGE_CLASSES.contains(&token)),
        tokens().any(|token| DISPLAY_FORMULA_IMAGE_CLASSES.contains(&token)),
    )
}

/// Whether an image's `src` or title says it is a TeX image: a TeX cache ([`TEX_CACHE_SRC_RE`]), QuickLaTeX's title,
/// or a cache whose images' title repeats their alt ([`TITLED_TEX_CACHE_SRC_RE`]) with the title doing so.
fn tex_cache_image(img: &NodeRef<'_>, alt: &str) -> bool {
    let title = img.attr("title");
    let title = title.as_deref().map(js_trim);
    img.attr("src").is_some_and(|src| {
        TEX_CACHE_SRC_RE.is_match(&src)
            || (TITLED_TEX_CACHE_SRC_RE.is_match(&src) && title == Some(alt))
    }) || title == Some(QUICKLATEX_TITLE)
}

/// The TeX of an `<img>` that is a formula though no TeX command says so, and whether it is displayed: its alt, when
/// the image is of a formula class ([`FORMULA_IMAGE_CLASSES`]) or in a TeX cache ([`tex_cache_image`]) and the alt does
/// not read as words ([`reads_as_words`]), when its alt is the TeX its renderer's URL carries ([`alt_repeats_src`]),
/// or when its alt is a single delimited TeX span with no space just inside dollar delimiters
/// ([`spaced_inside_dollars`]) or a mark of TeX inside them ([`has_tex_mark`]: LaTeX2HTML's `$ T_1$`). An alt holding
/// delimiters that do not make one span (`$x$ and $y$`) is refused, since they would reach the `<math>` and the
/// markdown step would wrap them again; and so is AoPS's Asymptote source ([`asymptote_alt`]). Display comes from the
/// alt's own delimiters, or from a class that says it ([`DISPLAY_FORMULA_IMAGE_CLASSES`]).
fn formula_image_alt(img: &NodeRef<'_>) -> Option<(String, bool)> {
    let alt = nonempty_attr(img, "alt")?;
    let trimmed = js_trim(&alt);
    if trimmed.is_empty() || asymptote_alt(img) || not_formula_alt(trimmed) {
        return None;
    }
    let span = strip_tex_delimiters(trimmed);
    if span.is_none()
        && (trimmed.contains('$') || trimmed.contains("\\(") || trimmed.contains("\\["))
    {
        return None;
    }
    let (classed, class_display) = formula_image_class(img);
    let is_formula = ((classed || tex_cache_image(img, trimmed)) && !reads_as_words(trimmed))
        || span.is_some_and(|(inner, _)| !spaced_inside_dollars(trimmed) || has_tex_mark(inner))
        || img
            .attr("src")
            .is_some_and(|src| alt_repeats_src(trimmed, &src));
    if !is_formula {
        return None;
    }
    Some(match span {
        Some((inner, display)) => (inner.to_string(), display || class_display),
        None => (trimmed.to_string(), class_display),
    })
}

/// Whether an `<img>` is a formula under `Divergences::formula_images`, its alt by [`formula_image_alt`]'s tests or
/// its `src` holding TeX upstream reads: the small-image removal spares such an image, as it spares one whose alt
/// holds a TeX command. An image the maths rule reads its TeX from (a WordPress `latex.php` image) can pass too, though
/// [`formula_image`] leaves it to that rule.
pub fn is_formula_image(img: &NodeRef<'_>) -> bool {
    formula_image_alt(img).is_some()
        || img
            .attr("src")
            .is_some_and(|src| locate_src_tex(&src).is_some())
}

/// What the image step writes for an `<img>` under [`crate::core::Divergences::formula_images`]: its TeX and whether
/// it is displayed; `None` leaves the image.
///
/// `upstream` is what upstream's two tests read from it, the TeX in its `src` else an alt holding a TeX command. TeX
/// read from the `src` gives way to the alt when the two are one formula up to [`tex_key`] -- the alt is what the
/// page wrote, where the URL's `+` reads as a space, CodeCogs writes `&plus;` and `&space;`, and mathTeX leads with
/// its directives (`\png \definecolor{..}\color{mgray}{H=\sqrt{2}}`) -- and otherwise is read again as the page meant
/// it ([`read_src_tex`]). Either way the TeX's delimiters are stripped when it is one delimited span. When the tests
/// read nothing, an image the maths rule reads its TeX from ([`MATH_RULE_IMAGES`]: a WordPress `latex.php` image, a
/// `data-latex`) is left to it, and otherwise a formula image without a command gives its alt
/// ([`formula_image_alt`]). AoPS's Asymptote source is left an image either way, and so is an image whose only TeX
/// would be an alt that is a file's path or a figure's LaTeX source ([`not_formula_alt`]), which upstream reads when a
/// folder's name or a figure command follows a backslash. A class that says display ([`DISPLAY_FORMULA_IMAGE_CLASSES`]) makes the formula a block.
pub fn formula_image(img: &NodeRef<'_>, upstream: Option<String>) -> Option<(String, bool)> {
    if asymptote_alt(img) {
        return None;
    }
    match upstream {
        Some(tex) => {
            let from_src = img.attr("src").and_then(|src| {
                let (raw, reading) = locate_src_tex(&src)?;
                Some(src_or_alt(img, raw, reading))
            });
            // the alt upstream read for its command: a file's path or a figure's source is none
            if from_src.is_none() && not_formula_alt(&tex) {
                return None;
            }
            let tex = from_src.unwrap_or(tex);
            let (_, class_display) = formula_image_class(img);
            Some(match strip_tex_delimiters(&tex) {
                Some((inner, display)) => (inner.to_string(), display || class_display),
                None => (tex, class_display),
            })
        }
        None if matches_opt(img, &MATH_RULE_IMAGES) => None,
        None => formula_image_alt(img),
    }
}

/// The TeX of an image whose `src` holds it, `raw` as the URL writes it and `reading` upstream's reading of it: the
/// alt, when it is the same formula up to [`tex_key`]; else the `src`'s TeX as the page meant it ([`read_src_tex`]).
fn src_or_alt(img: &NodeRef<'_>, raw: &str, reading: String) -> String {
    let written = read_src_tex(raw).unwrap_or(reading);
    let alt = nonempty_attr(img, "alt");
    let alt = alt.as_deref().map(js_trim).filter(|alt| !alt.is_empty());
    match alt {
        Some(alt) => {
            let inner = strip_tex_delimiters(alt).map_or(alt, |(inner, _)| inner);
            if tex_key(inner) == tex_key(&written) {
                alt.to_string()
            } else {
                written
            }
        }
        None => written,
    }
}

/// Whether the image step turns `img` into a formula, by upstream's tests (TeX in its `src`, a command in its alt) or,
/// under `formula_images`, by [`formula_image`]'s: what the list pass of `removeByContentPattern` asks of an image.
pub fn reads_as_formula_image(img: &NodeRef<'_>, formula_images: bool) -> bool {
    let src = img.attr("src").map(|s| s.to_string()).unwrap_or_default();
    if src.is_empty() {
        return false;
    }
    let upstream = extract_latex_from_image_src(&src)
        .filter(|tex| !tex.is_empty())
        .or_else(|| nonempty_attr(img, "alt").filter(|alt| looks_like_latex(alt)));
    if formula_images {
        formula_image(img, upstream).is_some()
    } else {
        upstream.is_some()
    }
}

/// Whether `el` holds a formula, as the metadata-list step reads one under `convert_mathml`: raw TeX between
/// delimiters in its text (`\(..\)` and `\[..\]` always, `$..$` and `$$..$$` with a TeX command or a script in them,
/// as [`wrap_raw_latex_delimiters`] reads them), an element the rule reads under that switch ([`formula_selectors`]:
/// upstream's `MATH_SELECTORS`, WP-KaTeX's, MathJax-node's and MathJax 3's SVG, Quill's), or an image the image step
/// turns into a formula ([`reads_as_formula_image`]).
pub fn holds_formula(el: &NodeRef<'_>, formula_images: bool) -> bool {
    let text = el.text();
    let raw_tex = (text.contains('$') || text.contains("\\(") || text.contains("\\["))
        && LATEX_DELIM_RE.captures_iter(&text).any(|caps| {
            caps.get(2).is_some()
                || caps.get(4).is_some()
                || caps
                    .get(1)
                    .or_else(|| caps.get(3))
                    .is_some_and(|content| contains_latex_command(js_trim(content.as_str())))
        });
    raw_tex
        || query_first(el, formula_selectors(true)).is_some()
        || query_all(el, &IMG_SRC)
            .iter()
            .any(|img| reads_as_formula_image(img, formula_images))
}

// --- raw `$...$` scanning ---------------------------------------------------

fn contains_latex_command(s: &str) -> bool {
    LATEX_CMD_RE.is_match(s) || LATEX_STRUCT_RE.is_match(s)
}

thread_local! {
    /// Whether the page, *as parsed*, shipped a MathJax or KaTeX library script.
    ///
    /// Upstream runs the whole removal pipeline on `this.doc.cloneNode(true)` and then hands
    /// `standardizeContent` the original `this.doc`, so `hasMathLibrary` reads a document no
    /// removal pass ever touched. This port has a single tree, and by the time
    /// `standardizeContent` runs, `EXACT_SELECTORS` (`script:not([type^="math/"])`) has deleted
    /// every library script from it -- so the answer has to be sampled while it is still
    /// available. Thread-local rather than threaded through four signatures because the value
    /// belongs to one pipeline pass on one thread, and `parse` is the only writer.
    static MATH_LIBRARY_IN_SOURCE: Cell<bool> = const { Cell::new(false) };
}

/// Record whether `doc` ships a MathJax or KaTeX library script.
///
/// Must be called once per pipeline pass, on the freshly parsed document, before any removal
/// pass prunes it; [`wrap_raw_latex_delimiters`] reads nothing else. See
/// [`MATH_LIBRARY_IN_SOURCE`].
pub fn note_math_library(doc: &Document) {
    let root = doc.root();
    let mut found = false;

    for script in query_all(&root, &SCRIPT_WITH_SRC) {
        let src = script
            .attr("src")
            .map(|s| s.to_lowercase())
            .unwrap_or_default();
        if src.contains("mathjax") || src.contains("katex") {
            found = true;
            break;
        }
    }
    if !found {
        for script in query_all(&root, &SCRIPT_WITHOUT_SRC) {
            let text = script.text();
            if MATHJAX_CONFIG_RE.is_match(&text) || KATEX_MENTION_RE.is_match(&text) {
                found = true;
                break;
            }
        }
    }

    MATH_LIBRARY_IN_SOURCE.set(found);
}

/// One piece of a split text node: literal text, or a formula to wrap.
enum LatexPart {
    Text(String),
    Math { latex: String, is_block: bool },
}

/// Collect the text nodes the raw-LaTeX scan is allowed to touch.
///
/// Upstream recurses; an explicit worklist keeps pathologically deep markup off the call stack,
/// where an overflow aborts the process. Children are pushed in reverse so the collected order
/// is still document order -- not that it is observable, since each replacement is independent.
fn collect_scannable_text_nodes<'a>(root: &NodeRef<'a>, out: &mut Vec<NodeRef<'a>>) {
    let mut stack = vec![*root];
    while let Some(node) = stack.pop() {
        if node.is_element() && RAW_LATEX_SKIP_TAGS.contains(&tag_name(&node).as_str()) {
            continue;
        }
        if node.is_text() {
            out.push(node);
            continue;
        }
        for child in node.children().into_iter().rev() {
            stack.push(child);
        }
    }
}

/// Wrap raw LaTeX delimiters (`$...$`, `$$...$$`, `\(...\)`, `\[...\]`) in `<math>` elements.
///
/// Only runs when a MathJax or KaTeX script tag is present in the document, to avoid false
/// positives on pages that use `$` for currency, and only when the subtree has no rendered math
/// of its own -- the normal pipeline handles those. Mutates in place.
pub fn wrap_raw_latex_delimiters(element: &NodeRef<'_>) {
    wrap_raw_latex(element, false);
}

/// [`wrap_raw_latex_delimiters`] under `Divergences::convert_mathml`: a `$$...$$` or `\[...\]` stays display with text
/// or other elements beside it. Upstream writes such a formula inline unless its text node is the only content of its
/// parent, so a display equation inside a sentence, or beside a Sphinx equation number (`<span class="eqno">`), came
/// out as `$...$`: 776 display formulas on 142 pages of four maths-rich Common Crawl samples.
pub fn wrap_raw_latex_delimiters_keeping_display(element: &NodeRef<'_>) {
    wrap_raw_latex(element, true);
}

/// [`wrap_raw_latex_delimiters`], each display delimiter kept display when `keep_display` says so.
fn wrap_raw_latex(element: &NodeRef<'_>, keep_display: bool) {
    if !MATH_LIBRARY_IN_SOURCE.get() {
        return;
    }

    // Skip if the page already has rendered math elements.
    if query_first(element, &MATH_FAST_CHECK_M).is_some() {
        return;
    }

    let mut text_nodes = Vec::new();
    collect_scannable_text_nodes(element, &mut text_nodes);

    for text_node in text_nodes {
        let text = text_node.text().to_string();
        if !text.contains('$') && !text.contains("\\(") && !text.contains("\\[") {
            continue;
        }

        // First pass: collect all valid LaTeX matches (block display TBD).
        let mut parts: Vec<LatexPart> = Vec::new();
        let mut last_index = 0usize;
        let mut has_block_math = false;

        for caps in LATEX_DELIM_RE.captures_iter(&text) {
            // Groups: 1=$$...$$, 2=\[...\], 3=$...$, 4=\(...\)
            let block_content = caps.get(1).or_else(|| caps.get(2));
            let inline_content = caps.get(3).or_else(|| caps.get(4));
            let is_block = block_content.is_some();
            let Some(content) = block_content.or(inline_content) else {
                continue;
            };
            let latex = js_trim(content.as_str()).to_string();
            // Backslash delimiters are unambiguous math markers; dollar delimiters need the
            // heuristic to avoid matching currency.
            let is_backslash_delim = caps.get(2).is_some() || caps.get(4).is_some();
            if !is_backslash_delim && !contains_latex_command(&latex) {
                continue;
            }

            let whole = caps.get(0).unwrap();
            if last_index < whole.start() {
                parts.push(LatexPart::Text(text[last_index..whole.start()].to_string()));
            }
            if is_block {
                has_block_math = true;
            }
            parts.push(LatexPart::Math { latex, is_block });
            last_index = whole.end();
        }

        if parts.is_empty() {
            continue;
        }
        if last_index < text.len() {
            parts.push(LatexPart::Text(text[last_index..].to_string()));
        }

        // Determine if $$...$$ should be forced inline: block only when the text node is the
        // sole content of its parent paragraph.
        if has_block_math && !keep_display {
            let has_surrounding_text = parts
                .iter()
                .any(|p| matches!(p, LatexPart::Text(s) if !js_trim(s).is_empty()));
            let parent_has_other_content = match text_node.parent().filter(|p| p.is_element()) {
                Some(parent) => parent.children().iter().any(|n| {
                    n.id != text_node.id
                        && ((n.is_text() && !js_trim(&n.text()).is_empty()) || n.is_element())
                }),
                None => false,
            };

            if has_surrounding_text || parent_has_other_content {
                for part in parts.iter_mut() {
                    if let LatexPart::Math { is_block, .. } = part {
                        *is_block = false;
                    }
                }
            }
        }

        // Upstream builds a DocumentFragment of text nodes and `<math>` elements; the markup
        // string below parses to exactly that. No part is ever the empty string, so no empty
        // text node is created or lost. The element upstream hand-builds here is byte-for-byte
        // the one `createCleanMathEl` builds, so it is reused rather than duplicated.
        let mut html = String::new();
        for part in &parts {
            match part {
                LatexPart::Text(s) => html.push_str(&escape_text(s)),
                LatexPart::Math { latex, is_block } => {
                    html.push_str(&create_clean_math_el(None, Some(latex.as_str()), *is_block));
                }
            }
        }
        text_node.replace_with_html(html.as_str());
    }
}

// --- math.core.ts -----------------------------------------------------------

/// Build the canonical `<math>` element defuddle emits, as markup.
///
/// Port of `createCleanMathEl`. Returns a string rather than an element because `dom_query` has
/// no `createElement`; every caller hands it straight to `replace_with_html`.
///
/// `data-latex` is always written, empty string included. MathML content wins over LaTeX: when
/// `math_data` carries non-empty markup but no `<math>` can be found inside it, the result is an
/// *empty* math element -- upstream's `else if` never runs in that case. Ported as-is.
pub fn create_clean_math_el(
    math_data: Option<&MathData>,
    latex: Option<&str>,
    is_block: bool,
) -> String {
    let inner = match math_data.filter(|d| !d.mathml.is_empty()) {
        Some(data) => {
            let parsed = Document::from(data.mathml.as_str());
            match MATH_TAG.as_ref() {
                Some(matcher) => {
                    let found = parsed.select_matcher(matcher);
                    match found.nodes().first() {
                        Some(math_content) => math_content.inner_html().to_string(),
                        None => String::new(),
                    }
                }
                None => String::new(),
            }
        }
        // Only reached when there is no MathML at all: store the LaTeX as text content.
        None => match latex.filter(|l| !l.is_empty()) {
            Some(l) => escape_text(l),
            None => String::new(),
        },
    };

    // Assembled by hand rather than with `format!` only to keep the attribute order (xmlns,
    // display, data-latex) visible and the lines inside the width budget. Every quote here is
    // load-bearing: an unterminated attribute value runs to end of input, and html5ever drops
    // the whole tag on EOF-in-tag, so a missing one makes `replace_with_html` silently delete
    // the element instead of replacing it -- no error, and the match still counts.
    let mut out = String::from(r#"<math xmlns="http://www.w3.org/1998/Math/MathML" display=""#);
    out.push_str(if is_block { "block" } else { "inline" });
    out.push_str(r#"" data-latex=""#);
    out.push_str(&escape_attr(latex.unwrap_or("")));
    out.push_str(r#"">"#);
    out.push_str(&inner);
    out.push_str("</math>");
    out
}

/// Replace every math element under `element` with a clean `<math>`, and report how many. `convert_mathml` is
/// [`get_latex_from_element`]'s.
///
/// This is the `mathRules` entry of `ELEMENT_STANDARDIZATION_RULES` plus the loop in
/// `standardizeContent` that drives it: the `fastCheck` guard, the joined selector scan, and
/// `el.replaceWith(transform(el))` once per hit.
///
/// The count is upstream's `processedCount`, incremented per *match*, not per visible change.
/// Two kinds of match produce no output and still count: an element nested inside one already
/// replaced (its replacement lands in a detached subtree), and a `script[type="math/tex"]` that
/// an earlier match's cleanup already removed from the document. Under `convert_mathml` a container of prose
/// ([`is_math_container`]) is neither replaced nor counted; the formulas in it are.
///
/// Returns 0 without touching anything if the selector tables fail to compile, mirroring the
/// `try { querySelectorAll } catch { return }` upstream wraps the rule in for DOM
/// implementations that cannot parse them.
pub fn apply_math_rules(element: &NodeRef<'_>, convert_mathml: bool) -> usize {
    if convert_mathml {
        remove_mathjax_interface(element);
    }
    if query_first(element, fast_check(convert_mathml)).is_none() {
        return 0;
    }
    replace_math_elements(element, convert_mathml, false)
}

/// The attributes `MATH_SELECTORS` matches an element by, a container of prose as readily as a formula.
const MATH_ATTRIBUTES: [&str; 4] = ["data-math", "data-latex", "data-tex", "data-katex"];

/// Block elements, for [`is_math_container`].
const MATH_CONTAINER_TAGS: [&str; 35] = [
    "p",
    "div",
    "li",
    "ul",
    "ol",
    "dl",
    "dd",
    "dt",
    "table",
    "tr",
    "td",
    "th",
    "pre",
    "blockquote",
    "section",
    "article",
    "form",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "figure",
    "figcaption",
    "main",
    "aside",
    "header",
    "footer",
    "nav",
    "details",
    "summary",
    "address",
    "fieldset",
    "center",
];

/// `MATH_SELECTORS` without its attribute selectors: what a formula matches by its tag or its class.
static FORMULA_SHAPES_M: LazyLock<Option<Matcher>> = LazyLock::new(|| {
    let shapes: Vec<&str> = MATH_SELECTORS
        .iter()
        .copied()
        .filter(|selector| !selector.starts_with('['))
        .collect();
    compile(&shapes.join(","))
});

/// [`FORMULA_SHAPES_M`] with the shapes `convert_mathml` adds ([`HARK_MATH_SELECTORS`], [`HARK_PAGE_SELECTORS`]).
static HARK_FORMULA_SHAPES_M: LazyLock<Option<Matcher>> = LazyLock::new(|| {
    let shapes: Vec<&str> = MATH_SELECTORS
        .iter()
        .chain(HARK_MATH_SELECTORS)
        .chain(HARK_PAGE_SELECTORS)
        .copied()
        .filter(|selector| !selector.starts_with('['))
        .collect();
    compile(&shapes.join(","))
});

/// Whether an element `MATH_SELECTORS` matches holds prose rather than being a formula: it holds a block element
/// outside every formula in it; or it is matched by a math attribute alone, whose value is not TeX, and it wraps a
/// formula that reads by itself ([`reads_by_itself`]) or its value is a flag ([`is_flag`]) -- a `<div
/// data-math="true">` or a `<span data-math="display-math">` around a `<math>`; or it is a block matched by a math
/// attribute alone whose value is not TeX and which has text of its own, outside its formulas, other than that value --
/// an article carrying `data-math="true"`, a list item carrying `data-latex="1"`. Otherwise the attribute is the
/// formula, as upstream reads it: `<div data-latex="2x+3=7">` drawn as an image, `<span data-math="18">` around KaTeX's
/// HTML-only rendering, TeX the page wrote on the wrapper of a `<math>`. Upstream replaces a container whole, by its
/// attribute's value (`$true$`), and its prose or its formula is gone; under `convert_mathml`, and always on the
/// fragment path, it stays, and its formulas are replaced one by one.
fn is_math_container(el: &NodeRef<'_>, hark: bool) -> bool {
    let is_block = |node: &NodeRef<'_>| MATH_CONTAINER_TAGS.contains(&tag_name(node).as_str());
    let is_formula =
        |node: &NodeRef<'_>| tag_name(node) == "math" || matches_opt(node, formula_selectors(hark));
    let mut stack: Vec<NodeRef<'_>> = el
        .children()
        .into_iter()
        .filter(|c| c.is_element())
        .collect();
    let mut formulas = Vec::new();
    while let Some(node) = stack.pop() {
        if is_formula(&node) {
            formulas.push(node);
            continue;
        }
        if is_block(&node) {
            return true;
        }
        stack.extend(node.children().into_iter().filter(|c| c.is_element()));
    }
    let shapes = if hark {
        &HARK_FORMULA_SHAPES_M
    } else {
        &FORMULA_SHAPES_M
    };
    if matches_opt(el, shapes) {
        return false;
    }
    let values = math_attribute_values(el);
    if values.iter().any(|value| reads_as_tex(value)) {
        return false;
    }
    if !formulas.is_empty()
        && (values.iter().all(|value| is_flag(value))
            || formulas.iter().any(|f| reads_by_itself(f, hark)))
    {
        return true;
    }
    if !is_block(el) {
        return false;
    }
    let mut text = String::new();
    push_text_outside_formulas(el, &is_formula, &mut text);
    let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
    !text.is_empty()
        && !values
            .iter()
            .any(|value| value.split_whitespace().collect::<Vec<_>>().join(" ") == text)
}

/// Whether a formula carries what the rule reads it by -- TeX the page wrote, or MathML -- rather than only a
/// rendering's glyphs. `hark` is `convert_mathml`, whose readers find more TeX ([`written_tex_reading`]).
fn reads_by_itself(formula: &NodeRef<'_>, hark: bool) -> bool {
    matches!(written_tex_reading(formula, hark), WrittenTex::Found(tex) if !tex.trim().is_empty())
        || get_mathml_from_element(formula).is_some_and(|data| !data.mathml.is_empty())
}

/// The values `el` carries in `MATH_ATTRIBUTES`, the empty ones left out.
fn math_attribute_values(el: &NodeRef<'_>) -> Vec<String> {
    MATH_ATTRIBUTES
        .iter()
        .filter_map(|name| nonempty_attr(el, name))
        .collect()
}

/// Whether a math attribute's value marks its element rather than writing a formula: empty, or one of the words
/// pages use for that (`true`, `display`). It decides only around a formula that does not read by itself: there any
/// other value is the formula, as a short one usually is -- `<span class="math-inline" data-math="18">` around KaTeX's
/// HTML-only rendering of `18`, `data-latex="n"` around Gauthmath's.
fn is_flag(value: &str) -> bool {
    const FLAGS: [&str; 9] = [
        "true", "false", "yes", "no", "on", "off", "display", "inline", "block",
    ];
    let value = value.trim();
    value.is_empty() || FLAGS.iter().any(|flag| value.eq_ignore_ascii_case(flag))
}

/// Whether `node` has text of its own outside the formulas in it; stops at the first.
fn has_text_outside_formulas(node: &NodeRef<'_>, hark: bool) -> bool {
    node.children().into_iter().any(|child| {
        if child.is_text() {
            !child.text().trim().is_empty()
        } else {
            child.is_element()
                && tag_name(&child) != "math"
                && !matches_opt(&child, formula_selectors(hark))
                && has_text_outside_formulas(&child, hark)
        }
    })
}

/// The text of `node`'s descendants, in order, outside the formulas in it.
fn push_text_outside_formulas(
    node: &NodeRef<'_>,
    is_formula: &dyn Fn(&NodeRef<'_>) -> bool,
    out: &mut String,
) {
    for child in node.children() {
        if child.is_text() {
            out.push_str(&child.text());
            out.push(' ');
        } else if child.is_element() && !is_formula(&child) {
            push_text_outside_formulas(&child, is_formula, out);
        }
    }
}

/// Whether a value a page put in an attribute holds TeX -- a command, a group, a sub- or superscript -- rather than
/// words or a flag: `\to`, `x_n` and `{a}` do; `greater than 5`, `true` and `1` do not. A formula as simple as `x`
/// reads as words too; as `alttext` that costs nothing, since its MathML converts to the same `x`.
fn reads_as_tex(value: &str) -> bool {
    value.contains(['\\', '^', '_', '{'])
}

/// [`apply_math_rules`] after its `fastCheck`, which a caller holding several pieces of one content makes once.
///
/// `fragment` is [`standardize_math`]'s path, markup this crate did not produce, where there is no upstream answer to
/// keep: a container of prose ([`is_math_container`]) is left in place whatever `convert_mathml` says, and so is a
/// formula the rule recovers nothing from -- no TeX, no MathML -- whose empty `<math>` would render nothing where its
/// text at least reads. Neither is counted.
///
/// Under `convert_mathml` the page path does the same, rather than empty such a formula into `<math data-latex="">`
/// as upstream does (KaTeX's or MathJax 2's glyphs, a MediaWiki wrapper upstream reads nothing from), and a formula
/// inside one left as it came is left with it (MathJax 4 writes `data-latex` on every glyph of an SVG, which would
/// otherwise each become a `<math>` inside the `<svg>`). Its selectors and readers are `convert_mathml`'s
/// ([`formula_selectors`], [`get_mathml_reading`], [`written_tex_reading`]); a display delimiter, attribute or script
/// type, or MathML that says display, makes a block ([`hark_display`]); and the scripts and previews swept after a
/// formula are its own ([`sweep_own_parts`]), where upstream sweeps every math script and preview of the parent.
fn replace_math_elements(element: &NodeRef<'_>, convert_mathml: bool, fragment: bool) -> usize {
    let hark = convert_mathml;
    let targets = query_all(element, formula_selectors(hark));

    let mut processed = 0usize;
    // The containers left in place so far, each with whether it lends its formulas a block display: one holding
    // nothing but formulas -- a `<div class="equation-display" data-math="true">` around one `<math>` -- gives them its
    // display, as upstream's replacement of the container had it. A target comes after its containers.
    let mut containers: HashMap<NodeId, bool> = HashMap::new();
    // The formulas left as they came, under `convert_mathml`; a target inside one is left with it.
    let mut left: HashSet<NodeId> = HashSet::new();
    for el in targets {
        if hark && !left.is_empty() && el.ancestors_it(None).any(|node| left.contains(&node.id)) {
            continue;
        }
        if (convert_mathml || fragment) && is_math_container(&el, hark) {
            containers.insert(
                el.id,
                !has_text_outside_formulas(&el, hark) && is_block_display(&el),
            );
            continue;
        }
        let mut math_data = get_mathml_reading(&el, hark);
        let mut latex = get_latex_from_element(&el, math_data.as_ref(), convert_mathml);
        if hark
            && latex.as_deref().is_none_or(str::is_empty)
            && math_data.as_ref().is_none_or(|d| d.mathml.is_empty())
        {
            if let Some(rebuilt) = rebuilt_mathml(&el) {
                latex = mathml_to_latex(&rebuilt.mathml).filter(|l| !l.is_empty());
                math_data = Some(rebuilt);
            }
        }
        let recovered = latex.as_deref().is_some_and(|l| !l.is_empty())
            || math_data.as_ref().is_some_and(|d| !d.mathml.is_empty());
        if (fragment || hark) && !recovered {
            if hark {
                left.insert(el.id);
            }
            continue;
        }
        // a fragment's stand-ins are not targets, so none is among `containers`: one carries an ancestor's
        // attributes but holds the formula alone
        let lent = el
            .ancestors(None)
            .into_iter()
            .find_map(|node| containers.get(&node.id).copied());
        let is_block = is_block_display(&el)
            || lent == Some(true)
            || (hark && hark_display(&el, math_data.as_ref()));
        let clean = create_clean_math_el(math_data.as_ref(), latex.as_deref(), is_block);

        if hark {
            sweep_own_parts(&el);
        } else if let Some(parent) = el.parent().filter(|p| p.is_element()) {
            // Clean up any associated math scripts now that their content is extracted. Skip when
            // `el` itself is a math script -- it is about to be replaced, and removing siblings here
            // would destroy unprocessed scripts. Note the search is rooted at the *parent*, so it
            // also sweeps previews nested inside `el`.
            if !matches_opt(&el, &MATH_SCRIPT) {
                for doomed in query_all(&parent, &MATH_SCRIPT_CLEANUP) {
                    doomed.remove_from_parent();
                }
            } else if fragment && latex.as_deref().is_some_and(|l| !js_trim(l).is_empty()) {
                // On the fragment path without `convert_mathml` (under it `sweep_own_parts` takes the preview whatever
                // it shows), a script whose TeX was read takes its own preview, the element just before it, when the
                // preview shows no text: upstream leaves it, and a preview drawn as an image in a styling span
                // (WordPress's LaTeX plugin under MathJax 2) was then taken by the `span:has(img)` rule for an image
                // wrapper, the formula with it. A preview showing text (MathJax's PreviewHTML: the TeX itself) stays,
                // as upstream leaves it.
                if let Some(preview) = el
                    .prev_element_sibling()
                    .filter(|prev| matches_opt(prev, &MATHJAX_PREVIEW) && !shows_text(prev))
                {
                    preview.remove_from_parent();
                }
            }
        }

        // `Node.replaceWith` on a parentless node is a no-op in the DOM; `replace_with_html`
        // would instead splice the new nodes into a detached sibling chain, so guard it.
        if el.parent().is_some() {
            el.replace_with_html(clean.as_str());
        }
        processed += 1;
    }

    processed
}

/// Whether `node` holds text a reader sees: a text node with more than whitespace outside a `<noscript>`, `<script>` or
/// `<style>`.
fn shows_text(node: &NodeRef<'_>) -> bool {
    node.children().into_iter().any(|child| {
        if child.is_text() {
            !js_trim(&child.text()).is_empty()
        } else {
            child.is_element()
                && !matches!(tag_name(&child).as_str(), "noscript" | "script" | "style")
                && shows_text(&child)
        }
    })
}

/// MathJax's library scripts, which upstream's sweep takes with a formula's parts.
static MATH_LIBRARY_SCRIPTS: LazyLock<Option<Matcher>> = LazyLock::new(|| {
    compile(concat!(
        r#"script[type="text/javascript"][src*="mathjax"], "#,
        r#"script[type="text/javascript"][src*="katex"]"#
    ))
});
static MWE_DISPLAY_PARTS: LazyLock<Option<Matcher>> = LazyLock::new(|| {
    compile(r#".mwe-math-fallback-image-display, .mwe-math-mathml-display, math[display="block"]"#)
});

/// Under `convert_mathml`, what a formula's TeX or MathML says of its display beyond [`is_block_display`]: a
/// `data-tex` in `$$` or `\[` delimiters, WP-KaTeX's `data-katex-display="true"` (or `data-display`), a script of a
/// `mode=display` type (`math/mml; mode=display` too) or a MathJax 2 frame's such source script, a MediaWiki
/// wrapper around a display image or MathML, and MathML that says `display="block"`.
fn hark_display(el: &NodeRef<'_>, math_data: Option<&MathData>) -> bool {
    let display_script = |s: &NodeRef<'_>| {
        s.attr("type")
            .is_some_and(|t| t.to_ascii_lowercase().contains("mode=display"))
    };
    data_tex(el).is_some_and(|(_, display)| display)
        || attr_eq(el, "data-katex-display", "true")
        || ((el.has_class("katex-eq") || el.has_class("wp-katex-eq"))
            && attr_eq(el, "data-display", "true"))
        || (is_math_script(el) && display_script(el))
        || (is_mathjax2_frame(el) && mathjax2_source_script(el).is_some_and(|s| display_script(&s)))
        || (el.has_class("mwe-math-element") && query_first(el, &MWE_DISPLAY_PARTS).is_some())
        || math_data.is_some_and(|data| data.is_block)
}

/// Under `convert_mathml`, the parts of a formula swept once it is read: a MathJax 2 frame's own source script and
/// preview, a script's own preview (MathJax shows the TeX or an image of it there until it has typeset the formula),
/// and MathJax's library scripts in the parent. Upstream sweeps every math script and preview of the parent, and so
/// the next formulas' scripts before they are read.
fn sweep_own_parts(el: &NodeRef<'_>) {
    let mut doomed: Vec<NodeRef<'_>> = Vec::new();
    if is_mathjax2_frame(el) {
        doomed.extend(mathjax2_source_script(el));
        doomed.extend(mathjax2_preview(el));
    } else if is_math_script(el) {
        doomed.extend(mathjax2_preview(el));
    }
    if let Some(parent) = el.parent().filter(|p| p.is_element()) {
        doomed.extend(query_all(&parent, &MATH_LIBRARY_SCRIPTS));
    }
    for node in doomed {
        node.remove_from_parent();
    }
}

/// Under `convert_mathml`, the exact selectors' collection (`removals::selectors::exact_doomed`) less what it holds of a
/// formula for being `aria-hidden`: MathJax 3 and 4 hide their visual `mjx-math` (class `MJX-TEX`, `NCM-N`, so the
/// row's `:not([class*="math"])` does not spare it) and MathJax 4 its `mjx-assistive-mml` too, KaTeX its HTML
/// rendering, and MathJax 2 its `nobr`; upstream's `[aria-hidden="true"]` row deleted them before the maths rule ran,
/// leaving an empty container where the formula's TeX, MathML or rendering was. A node is spared when it is
/// `aria-hidden` and it or an element above it is a formula by its tag or class ([`HARK_FORMULA_SHAPES_M`]), never by
/// a math attribute alone, which an article can carry. What the rule reads, it replaces whole; what it cannot read it
/// leaves as it came.
pub fn spare_hidden_formula_parts(doc: &Document, doomed: Vec<NodeId>) -> Vec<NodeId> {
    doomed
        .into_iter()
        .filter(|id| {
            let Some(node) = doc.tree.get(id) else {
                return true;
            };
            !(attr_eq(&node, "aria-hidden", "true")
                && std::iter::once(node)
                    .chain(node.ancestors_it(None))
                    .any(|a| a.is_element() && matches_opt(&a, &HARK_FORMULA_SHAPES_M)))
        })
        .collect()
}

/// MathJax's own interface, which is no part of any formula: its loading and typesetting messages (`#MathJax_Message`,
/// `Loading [MathJax]/extensions/...`), its font test, hidden measuring and glyph-cache boxes, hover frames, zoom box
/// and menus (MathJax 2's, and MathJax 3's context menu, whose `CtxtMenu_Attached_N` class on a container is not one).
/// Its assistive MathML (`mjx-assistive-mml`) is a formula, not interface.
static MATHJAX_INTERFACE: LazyLock<Option<Matcher>> = LazyLock::new(|| {
    compile(concat!(
        "#MathJax_Message, #MathJax_Font_Test, #MathJax_Hidden, #MathJax_SVG_Hidden, #MathJax_SVG_glyphs, ",
        ".MathJax_Hover_Frame, .MathJax_Hover_Arrow, #MathJax_Zoom, #MathJax_ZoomFrame, #MathJax_ZoomOverlay, ",
        "#MathJax_MenuFrame, .MathJax_Menu, .CtxtMenu_MenuFrame, .CtxtMenu_Menu, .CtxtMenu_Info"
    ))
});

/// Under `convert_mathml`, removes MathJax's interface ([`MATHJAX_INTERFACE`]) from `element`, before the maths rule
/// reads it: on 519 browser-saved pages its status line (`Typesetting math: 88%`) reached the text.
fn remove_mathjax_interface(element: &NodeRef<'_>) {
    for node in query_all(element, &MATHJAX_INTERFACE) {
        node.remove_from_parent();
    }
}

/// Whether an `<svg>` is a formula the maths rule reads under `convert_mathml`: MathJax-node's `svg.mathjax`, one
/// holding MathJax 3's `data-mml-node` tree, or one in an `mjx-container`. The small-image removal spares it: MathJax
/// sizes its SVGs in `ex`, which upstream reads as a few pixels, and removed every one before the rule could read it.
pub fn is_formula_svg(svg: &NodeRef<'_>) -> bool {
    svg.has_class("mathjax")
        || svg
            .descendants_it()
            .any(|d| d.is_element() && d.has_attr("data-mml-node"))
        || svg
            .ancestors_it(None)
            .any(|a| tag_name(&a) == "mjx-container")
}

/// Marks, in a fragment sent to [`standardize_math`], the element whose math is standardized: a stand-in for the
/// math's parent, below stand-ins for its other ancestors. `parsers/math_markup.py` writes it as `ROOT_ATTR`.
pub const FRAGMENT_ROOT_ATTR: &str = "data-hark-math-root";
/// Marks, in a fragment sent to [`standardize_math`], a stand-in for the element just before the math, when that is
/// a `<p>`: [`is_block_display`] reads it, and it is not returned. `parsers/math_markup.py` writes it as
/// `PREVIOUS_ATTR`.
pub const FRAGMENT_PREVIOUS_ATTR: &str = "data-hark-math-previous";
/// Marks, in a fragment sent to [`standardize_math`], the stand-in for a `<p>` whose only child node is the formula:
/// what the image step reads of a formula image's parent (`p.childNodes.length === 1` makes it a block), where a
/// stand-in is a `<div>` (`standardize::elements::convert_formula_image`). `parsers/math_markup.py` writes it on the
/// stand-in it marks [`FRAGMENT_ROOT_ATTR`].
pub const FRAGMENT_SOLE_ATTR: &str = "data-hark-math-sole";

static FRAGMENT_ROOT: LazyLock<Option<Matcher>> =
    LazyLock::new(|| compile(&format!("[{FRAGMENT_ROOT_ATTR}]")));
static FRAGMENT_PREVIOUS: LazyLock<Option<Matcher>> =
    LazyLock::new(|| compile(&format!("[{FRAGMENT_PREVIOUS_ATTR}]")));

/// The math of markup this crate did not produce -- readability's parse of a page, a domain rule's -- standardized as
/// [`apply_math_rules`] standardizes a page's, one fragment per formula; `None` for a fragment left as it came.
///
/// Each fragment holds one formula (a math element `MATH_SELECTORS` names, with a rendered MathJax v2 span's preview
/// and source script beside it) inside stand-ins for its ancestors, the innermost marked [`FRAGMENT_ROOT_ATTR`], and
/// after a stand-in for a `<p>` before it, marked [`FRAGMENT_PREVIOUS_ATTR`] -- what [`is_block_display`] and the
/// MathJax script lookup read around an element. What comes back is the marked element's inner markup, the formula
/// standardized, the stand-in for the `<p>` gone. A fragment with no marked element is standardized whole; one whose
/// mark the parse drops is left as it came.
///
/// As `standardizeContent` runs it on a page, spaces are standardized first (a no-break space in MathML otherwise
/// reaches the converter as `&nbsp;`) and the `fastCheck` is made once, over every fragment, since they are one
/// parse's math. There being no upstream answer for this markup, a container of prose ([`is_math_container`]) is kept
/// whatever `convert_mathml` says, and a formula the rule recovers nothing from -- no TeX, no MathML -- is left as it
/// came: an empty `<math>` renders nothing, where the element's own text, a KaTeX rendering's glyphs or a MathJax
/// span's, at least reads. A fragment nested deeper than `depth_guard::MAX_NESTING_DEPTH` is left as it came, as
/// `parse` refuses such a page.
///
/// Of the rest of the element sweep only the image step runs here, first, as on a page
/// (`standardize::elements::convert_formula_image`): a formula drawn as an image -- a rendering service's (CodeCogs,
/// mimeTeX), an alt holding a TeX command and, under `formula_images` (`Divergences::formula_images`), every image
/// [`formula_image`] reads -- becomes the `<math>` a page's would, a block when the stand-in for its parent carries
/// [`FRAGMENT_SOLE_ATTR`]. An image that is no formula is left, and a fragment holding nothing else is `None`.
/// [`formula_image_selectors`] names every image this can turn into a formula.
pub fn standardize_math(
    fragments: &[String],
    convert_mathml: bool,
    formula_images: bool,
) -> Vec<Option<String>> {
    use crate::depth_guard::{exceeds_nesting_limit, MAX_NESTING_DEPTH};

    let documents: Vec<Option<Document>> = fragments
        .iter()
        .map(|f| {
            (!exceeds_nesting_limit(f, MAX_NESTING_DEPTH)).then(|| Document::fragment(f.as_str()))
        })
        .collect();
    let roots: Vec<Option<NodeRef<'_>>> = fragments
        .iter()
        .zip(&documents)
        .map(|(fragment, document)| {
            document.as_ref().and_then(|document| {
                let top = document.html_root();
                match query_first(&top, &FRAGMENT_ROOT) {
                    Some(root) => Some(root),
                    // the mark was sent but the parse dropped it (a table part outside a table): what is under `top`
                    // is not the formula in its place, so the fragment is left as it came
                    None if fragment.contains(FRAGMENT_ROOT_ATTR) => None,
                    None => Some(top),
                }
            })
        })
        .collect();
    let image_step = crate::standardize::elements::Externals {
        extract_latex_from_image_src: Some(extract_latex_from_image_src),
        formula_image: formula_images.then_some(formula_image as _),
        ..Default::default()
    };
    let images: Vec<usize> = roots
        .iter()
        .map(|root| {
            let Some(root) = root else { return 0 };
            crate::standardize::spaces::standardize_spaces(root);
            query_all(root, &IMG_SRC)
                .iter()
                .filter(|img| crate::standardize::elements::convert_formula_image(img, &image_step))
                .count()
        })
        .collect();
    let math = roots
        .iter()
        .flatten()
        .any(|root| query_first(root, fast_check(convert_mathml)).is_some());
    if !math && images.iter().all(|&n| n == 0) {
        return vec![None; fragments.len()];
    }
    roots
        .iter()
        .zip(images)
        .map(|(root, images)| {
            let root = root.as_ref()?;
            let replaced = if math {
                replace_math_elements(root, convert_mathml, true)
            } else {
                0
            };
            if images + replaced == 0 {
                return None;
            }
            for stand_in in query_all(root, &FRAGMENT_PREVIOUS) {
                stand_in.remove_from_parent();
            }
            Some(root.inner_html().to_string())
        })
        .collect()
}

#[cfg(test)]
#[path = "math_hark_tests.rs"]
mod hark_tests;

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(html: &str) -> Document {
        Document::from(html)
    }

    /// The whole point of `math.full.ts`: MathJax's SVG output carries the formula only as
    /// assistive MathML, with no TeX anywhere, so `getBasicLatexFromElement` finds nothing and
    /// the converter is the only thing standing between this and an empty `data-latex`.
    #[test]
    fn assistive_mathml_with_no_tex_gets_a_converted_data_latex() {
        let doc = parse(concat!(
            r#"<body><p><mjx-container class="MathJax" jax="SVG"><svg><path></path></svg>"#,
            r#"<mjx-assistive-mml><math xmlns="http://www.w3.org/1998/Math/MathML">"#,
            r#"<msub><mi>r</mi><mrow data-mjx-texclass="ORD"><mtext>perf</mtext></mrow></msub>"#,
            r#"</math></mjx-assistive-mml></mjx-container></p></body>"#,
        ));
        let root = doc.select("body").nodes()[0];
        assert!(apply_math_rules(&root, false) > 0);

        let html = doc.html();
        assert!(html.contains(r#"data-latex="r_{\text{perf}}""#), "{html}");
    }

    /// A bare `<math>`, MathML with no annotation, as PMC and Serlo write it: upstream takes its text, which runs the
    /// subscript into its base; `convert_mathml` converts it.
    #[test]
    fn convert_mathml_converts_a_bare_math_that_upstream_flattens() {
        let page = r#"<body><p><math><msub><mi>ε</mi><mi>XX</mi></msub><mo>=</mo><mfrac><mi>a</mi><mn>2</mn></mfrac></math></p></body>"#;
        let upstream = parse(page);
        assert_eq!(
            apply_math_rules(&upstream.select("body").nodes()[0], false),
            1
        );
        let flat = upstream.html();
        assert!(
            flat.contains(r#"data-latex="εXX=a2""#),
            "the control: {flat}"
        );

        let converting = parse(page);
        assert_eq!(
            apply_math_rules(&converting.select("body").nodes()[0], true),
            1
        );
        let html = converting.html();
        assert!(
            html.contains("_{XX}") && html.contains(r"\frac{a}{2}"),
            "{html}"
        );
        assert!(html.contains("<msub>"), "the MathML stays inside: {html}");
    }

    /// TeX the page wrote comes before the conversion: a TeX annotation's `x^2` is kept as written, not replaced
    /// by the converted `x^{2}`, and so is a MathJax script's.
    #[test]
    fn convert_mathml_still_takes_the_tex_the_page_wrote_first() {
        let page = r#"<body><p><math><semantics><msup><mi>x</mi><mn>2</mn></msup><annotation encoding="application/x-tex">x^2</annotation></semantics></math></p></body>"#;
        let doc = parse(page);
        // One match: the annotation, left inside the `<math>` it replaced, reads nothing by itself and is left with
        // it, not counted, as on the fragment path; upstream counts two.
        assert_eq!(apply_math_rules(&doc.select("body").nodes()[0], true), 1);
        assert_eq!(
            apply_math_rules(&parse(page).select("body").nodes()[0], false),
            2
        );
        let html = doc.html();
        assert!(html.contains(r#"data-latex="x^2""#), "{html}");

        let script = parse(r#"<body><p><script type="math/tex">a_1 + b</script></p></body>"#);
        apply_math_rules(&script.select("body").nodes()[0], true);
        assert!(
            script.html().contains(r#"data-latex="a_1 + b""#),
            "{}",
            script.html()
        );
    }

    /// A formula the converter refuses -- an `<mfrac>` with one child -- falls back to its text, as upstream's
    /// answer is.
    #[test]
    fn convert_mathml_falls_back_to_the_text_when_the_conversion_fails() {
        let page = r#"<body><p><math><mfrac><mi>a</mi></mfrac></math></p></body>"#;
        let doc = parse(page);
        apply_math_rules(&doc.select("body").nodes()[0], true);
        assert!(doc.html().contains(r#"data-latex="a""#), "{}", doc.html());
    }

    /// `alttext` is TeX the page wrote -- LaTeXML and Wikipedia write it there -- so under `convert_mathml` it comes
    /// before the conversion; upstream never reads it.
    #[test]
    fn convert_mathml_reads_alttext_before_converting() {
        let page = r#"<body><p><math alttext="x^{2}"><mi>x</mi></math></p></body>"#;
        let upstream = parse(page);
        apply_math_rules(&upstream.select("body").nodes()[0], false);
        assert!(
            upstream.html().contains(r#"data-latex="x""#),
            "the control: {}",
            upstream.html()
        );
        let converting = parse(page);
        apply_math_rules(&converting.select("body").nodes()[0], true);
        assert!(
            converting.html().contains(r#"data-latex="x^{2}""#),
            "{}",
            converting.html()
        );
        // Words, as PMC writes them for a screen reader, are not TeX: the MathML is converted instead.
        let spoken = parse(
            r#"<body><p><math alttext="greater than 5"><mo>&gt;</mo><mn>5</mn></math></p></body>"#,
        );
        apply_math_rules(&spoken.select("body").nodes()[0], true);
        assert!(
            spoken.html().contains(r#"data-latex="&gt; 5""#)
                && !spoken.html().contains("greater than"),
            "{}",
            spoken.html()
        );
    }

    #[test]
    fn convert_mathml_leaves_a_container_of_prose_and_replaces_its_formulas() {
        let prose = "A paragraph of prose the reader came for.";
        let pages = [
            format!(
                r#"<body><article data-math="true"><p>{prose}</p><p>Then <math><mi>x</mi></math>.</p></article></body>"#
            ),
            format!(r#"<body><ul><li data-latex="1">{prose}</li></ul></body>"#),
        ];
        for page in &pages {
            let upstream = parse(page);
            apply_math_rules(&upstream.select("body").nodes()[0], false);
            assert!(
                !upstream.html().contains(prose),
                "the control: {}",
                upstream.html()
            );
            let converting = parse(page);
            apply_math_rules(&converting.select("body").nodes()[0], true);
            let html = converting.html();
            assert!(
                html.contains(prose) && !html.contains(r#"data-latex="true""#),
                "{html}"
            );
        }
        let article = parse(&pages[0]);
        apply_math_rules(&article.select("body").nodes()[0], true);
        assert!(
            article.html().contains(r#"data-latex="x""#),
            "{}",
            article.html()
        );
    }

    /// A block whose math attribute holds TeX is a formula, and so is a MediaWiki display formula, whose parts are
    /// blocks the selectors name: neither is a container.
    #[test]
    fn convert_mathml_still_replaces_a_formula_drawn_in_blocks() {
        // the `<div>` itself is the formula, so one `<math>` replaces it rather than sitting in it
        let tex = parse(r#"<body><div data-latex="E=mc^2">E=mc2</div></body>"#);
        apply_math_rules(&tex.select("body").nodes()[0], true);
        assert_eq!(tex.select("math").nodes().len(), 1, "{}", tex.html());
        assert!(
            tex.select("div").nodes().is_empty() && tex.html().contains(r#"data-latex="E=mc^2""#),
            "{}",
            tex.html()
        );

        let wiki = parse(concat!(
            r#"<body><p>The relation</p><div class="mwe-math-element"><div class="mwe-math-mathml-display">"#,
            r#"<math display="block"><semantics><mrow><mi>E</mi><mo>=</mo><mi>m</mi><msup><mi>c</mi><mn>2</mn>"#,
            r#"</msup></mrow><annotation encoding="application/x-tex">{\displaystyle E=mc^{2}}</annotation>"#,
            r#"</semantics></math></div><img class="mwe-math-fallback-image-display" alt="x" src="x.svg"></div></body>"#
        ));
        apply_math_rules(&wiki.select("body").nodes()[0], true);
        assert_eq!(wiki.select("math").nodes().len(), 1, "{}", wiki.html());
        assert!(
            wiki.html()
                .contains(r#"data-latex="{\displaystyle E=mc^{2}}""#),
            "{}",
            wiki.html()
        );
    }

    /// A block whose math attribute is all the text it has -- a formula drawn as an image, or written out as the
    /// attribute says it, TeX or not -- is a formula, not a container; a figure carrying the attribute with a
    /// caption of its own is a container.
    #[test]
    fn a_block_whose_attribute_is_its_only_text_is_a_formula() {
        for page in [
            r#"<body><div data-latex="2x+3=7"><img src="eq.png"></div></body>"#,
            r#"<body><div data-math="2 x + 3 = 7">2 x + 3
               = 7</div></body>"#,
        ] {
            let drawn = parse(page);
            apply_math_rules(&drawn.select("body").nodes()[0], true);
            assert_eq!(drawn.select("math").nodes().len(), 1, "{}", drawn.html());
            assert!(drawn.select("div").nodes().is_empty(), "{}", drawn.html());
        }

        let caption = "A caption the reader came for, longer than a word.";
        let figure = parse(&format!(
            r#"<body><figure data-math="true"><img src="a.png"><figcaption>{caption}</figcaption></figure></body>"#
        ));
        apply_math_rules(&figure.select("body").nodes()[0], true);
        assert!(figure.html().contains(caption), "{}", figure.html());
    }

    /// An element a math attribute names, wrapping a formula, with a flag for its value, is a container, a block or
    /// not: its formula is replaced in it, on a page and on the fragment path, where upstream writes the flag
    /// (`$true$`) or nothing.
    #[test]
    fn a_flag_wrapping_a_formula_keeps_the_formula() {
        let formula = "<math><mi>x</mi><mo>+</mo><mn>1</mn></math>";
        for (open, close) in [
            (r#"<div data-math="true">"#, "</div>"),
            (r#"<div data-math="">"#, "</div>"),
            (r#"<p data-math="block">"#, "</p>"),
            (r#"<span data-math="true">"#, "</span>"),
        ] {
            let page = format!("<body><p>Intro</p>{open}{formula}{close}</body>");
            let upstream = parse(&page);
            apply_math_rules(&upstream.select("body").nodes()[0], false);
            assert!(
                !upstream.html().contains(r#"data-latex="x"#),
                "the control: {}",
                upstream.html()
            );
            let converting = parse(&page);
            apply_math_rules(&converting.select("body").nodes()[0], true);
            let html = converting.html();
            assert!(
                html.contains(r#"data-latex="x + 1""#),
                "the conversion: {html}"
            );
            // one `<math>`, the formula's: the wrapper stays, its attribute with it, which the markdown step never
            // reads off anything but a `<math>`
            assert_eq!(converting.select("math").nodes().len(), 1, "{html}");

            let fragment = format!(r#"<div data-hark-math-root="">{open}{formula}{close}</div>"#);
            let out = standardize_math(&[fragment], false, false)
                .remove(0)
                .expect("the formula in it is replaced");
            assert!(
                out.contains(r#"data-latex="x+1""#) && out.starts_with(&open[..2]),
                "{out}"
            );
        }
    }

    /// A block whose attribute writes the formula, around a rendering of it the rule cannot read, is that formula:
    /// the TeX the page wrote stays, as upstream has it.
    #[test]
    fn a_formula_written_in_the_attribute_around_its_rendering_is_the_formula() {
        for inside in [
            r#"<span class="katex"><span class="katex-html" aria-hidden="true"><span class="mord">2x+3=7</span></span></span>"#,
            r#"<span class="MathJax_SVG"><svg></svg></span>"#,
        ] {
            let page = format!(
                r#"<body><p>Intro</p><div data-latex="2x+3=7">{inside}</div><p>Outro</p></body>"#
            );
            let doc = parse(&page);
            apply_math_rules(&doc.select("body").nodes()[0], true);
            // the `<div>` is replaced: kept as a container, its own attribute would still read `2x+3=7`
            assert!(doc.select("div").nodes().is_empty(), "{}", doc.html());
            assert_eq!(doc.select("math").nodes().len(), 1, "{}", doc.html());
            assert!(
                doc.html().contains(r#"data-latex="2x+3=7""#),
                "{}",
                doc.html()
            );
        }
    }

    /// An inline element whose attribute writes its formula is that formula, as upstream has it, though its text
    /// spaces the formula otherwise.
    #[test]
    fn an_inline_element_writing_its_formula_is_the_formula() {
        let doc = parse(r#"<body><p>So <span data-math="a+b">a + b</span> holds.</p></body>"#);
        apply_math_rules(&doc.select("body").nodes()[0], true);
        assert_eq!(doc.select("math").nodes().len(), 1, "{}", doc.html());
        assert!(doc.html().contains(r#"data-latex="a+b""#), "{}", doc.html());
    }

    /// A short value is a formula, not a flag: the TeX the page wrote around a rendering with none to read, an
    /// inline formula staying inline (KaTeX's HTML-only renderings, `math-inline` and Gauthmath's).
    #[test]
    fn a_short_value_around_a_rendering_is_the_formula() {
        let html_only = |glyphs: &str| {
            format!(
                r#"<span class="katex"><span class="katex-html" aria-hidden="true"><span class="mord">{glyphs}</span></span></span>"#
            )
        };
        for (wrapper, close, tex) in [
            (r#"<span class="math-inline" data-math="18">"#.to_string(), "</span>", "18"),
            (r#"<span data-latex="n">"#.to_string(), "</span>", "n"),
            (
                r#"<span class="katex-container katex-inline" data-latex="x"><span class="for-copy">$$x$$</span><span class="katex-display">"#
                    .to_string(),
                "</span></span>",
                "x",
            ),
        ] {
            let page = format!(
                "<body><p>Aged {wrapper}{}{close} months, of which</p></body>",
                html_only(tex)
            );
            let doc = parse(&page);
            apply_math_rules(&doc.select("body").nodes()[0], true);
            let html = doc.html();
            assert_eq!(doc.select("math").nodes().len(), 1, "{html}");
            assert!(
                html.contains(&format!(r#"display="inline" data-latex="{tex}""#)),
                "{html}"
            );
            assert!(doc.select("[data-math], [data-latex]:not(math)").nodes().is_empty(), "{html}");
        }
    }

    /// Around a formula that reads by itself, the wrapper's value is a label, whatever its words, and the formula is
    /// read; TeX the page wrote on the wrapper still comes first.
    #[test]
    fn a_label_around_a_readable_formula_keeps_the_formula_and_tex_on_the_wrapper_wins() {
        let formula = "<math><msup><mi>x</mi><mn>2</mn></msup><mo>+</mo><mn>1</mn></math>";
        let labelled = parse(&format!(
            r#"<body><div class="eq" data-math="display-math">{formula}</div></body>"#
        ));
        apply_math_rules(&labelled.select("body").nodes()[0], true);
        assert!(
            labelled.html().contains(r#"data-latex="x^{2} + 1""#),
            "{}",
            labelled.html()
        );
        assert!(
            !labelled.html().contains(r#"data-latex="display-math""#),
            "{}",
            labelled.html()
        );

        let written = parse(&format!(
            r#"<body><div data-latex="x^2+1">{formula}</div></body>"#
        ));
        apply_math_rules(&written.select("body").nodes()[0], true);
        assert!(
            written.select("div").nodes().is_empty(),
            "{}",
            written.html()
        );
        assert!(
            written.html().contains(r#"data-latex="x^2+1""#),
            "{}",
            written.html()
        );
    }

    /// On the fragment path the root stand-in carries an ancestor's attributes but holds the formula alone -- a table
    /// cell is never sent whole -- so it lends the formula no display.
    #[test]
    fn a_stand_in_lends_no_display() {
        let fragment = r#"<div class="math-display" data-math="true" data-hark-math-root=""><math><mi>x</mi></math></div>"#;
        let out = standardize_math(&[fragment.to_string()], true, true)
            .remove(0)
            .expect("replaced");
        assert!(out.contains(r#"display="inline""#), "{out}");
    }

    /// A flag wrapper that holds its formula and nothing else gives the formula its display, as upstream's
    /// replacement of the wrapper had it; one that holds prose does not.
    #[test]
    fn a_flag_wrapper_holding_only_its_formula_gives_it_its_display() {
        let formula = "<math><mi>a</mi><mo>=</mo><mi>b</mi></math>";
        let filled = parse(&format!(
            r#"<body><div class="equation-display" data-math="true">{formula}</div></body>"#
        ));
        apply_math_rules(&filled.select("body").nodes()[0], true);
        assert!(
            filled.html().contains(r#"display="block""#),
            "{}",
            filled.html()
        );
        let prose = parse(&format!(
            r#"<body><div class="equation-display" data-math="true">Then {formula} holds.</div></body>"#
        ));
        apply_math_rules(&prose.select("body").nodes()[0], true);
        assert!(
            prose.html().contains(r#"display="inline""#),
            "{}",
            prose.html()
        );
    }

    /// On the fragment path a container of prose stays whatever `convert_mathml` says, since there is no upstream
    /// answer there to keep, and a formula in it the rule recovers nothing from keeps its text while the others
    /// are replaced.
    #[test]
    fn standardize_math_keeps_a_containers_prose_and_its_unread_formulas() {
        let prose = "A paragraph of prose the reader came for.";
        let fragment = format!(
            r#"<div data-hark-math-root=""><article data-math="true"><p>{prose}</p><p>A <math><mi>x</mi></math> and
               <span class="katex"><span class="katex-html"><span>π</span><span>r</span></span></span>.</p></article></div>"#
        );
        for convert in [true, false] {
            let out = standardize_math(std::slice::from_ref(&fragment), convert, convert)
                .remove(0)
                .expect("the formula in it is replaced");
            assert!(
                out.contains(prose) && out.contains(r#"data-latex="x""#),
                "{out}"
            );
            assert!(
                out.contains("<span>π</span>"),
                "the unread formula keeps its text: {out}"
            );
        }
    }

    /// A fragment whose mark the parse drops -- a table part sent outside a table -- is left as it came: what is
    /// left is not the formula in its place.
    #[test]
    fn standardize_math_leaves_a_fragment_whose_mark_is_lost() {
        let orphan =
            r#"<tr data-hark-math-root=""><td><math><mi>x</mi></math></td></tr>"#.to_string();
        let out = standardize_math(&[orphan, "<math><mi>y</mi></math>".into()], true, true);
        assert_eq!(out[0], None);
        assert!(
            out[1]
                .as_deref()
                .is_some_and(|y| y.contains(r#"data-latex="y""#)),
            "the control, beside it: {out:?}"
        );
    }

    /// A fragment nested past the depth guard is left as it came, as `parse` refuses such a page.
    #[test]
    fn standardize_math_leaves_a_fragment_nested_too_deep() {
        let depth = crate::depth_guard::MAX_NESTING_DEPTH + 1;
        let deep = format!(
            "{}<math><mi>x</mi></math>{}",
            "<span>".repeat(depth),
            "</span>".repeat(depth)
        );
        let out = standardize_math(&[deep, "<math><mi>y</mi></math>".into()], true, true);
        assert_eq!(out[0], None);
        assert!(
            out[1]
                .as_deref()
                .is_some_and(|y| y.contains(r#"data-latex="y""#)),
            "the control, beside it: {out:?}"
        );
    }

    fn standardize_one(fragment: &str) -> Option<String> {
        standardize_math(&[fragment.to_string()], true, true).remove(0)
    }

    /// `standardize_math` on the fragments HarkParser sends: a server-rendered KaTeX span becomes one `<math>`
    /// holding its annotation's TeX, its glyph-by-glyph rendering gone; a lone MathJax script stays in a body
    /// context, where a document parse would move it to `<head>`; markup with no math is `None`.
    #[test]
    fn standardize_math_reads_a_fragment_as_the_page_rule_would() {
        let katex = concat!(
            r#"<span class="katex"><span class="katex-mathml"><math><semantics><mrow><mi>A</mi><mi>B</mi></mrow>"#,
            r#"<annotation encoding="application/x-tex">AB</annotation></semantics></math></span>"#,
            r#"<span class="katex-html" aria-hidden="true"><span class="mord mathnormal">A</span>"#,
            r#"<span class="mord mathnormal">B</span></span></span>"#,
        );
        let out = standardize_one(katex).expect("a KaTeX span is math");
        assert!(
            out.starts_with("<math") && out.contains(r#"data-latex="AB""#),
            "{out}"
        );
        assert!(
            !out.contains("katex-html") && !out.contains("mathnormal"),
            "{out}"
        );

        let script =
            standardize_one(r#"<script type="math/tex; mode=display">\sum_i x_i</script>"#)
                .expect("a math script is math");
        assert!(
            script.contains(r#"display="block""#) && script.contains(r#"data-latex="\sum_i x_i""#),
            "{script}"
        );

        assert_eq!(standardize_one("<p>no formula here</p>"), None);
        assert_eq!(standardize_one(""), None);
    }

    /// As on a page, spaces are standardized before the rule: a no-break space in MathML would otherwise reach the
    /// converter as the text `&nbsp;`.
    #[test]
    fn standardize_math_standardizes_spaces_first() {
        let out = standardize_one("<math><mn>5</mn><mo>\u{a0}</mo><mtext>\u{a0}kg</mtext></math>")
            .unwrap();
        assert!(!out.contains("nbsp") && out.contains("5"), "{out}");
    }

    /// A formula the rule recovers no TeX from -- a KaTeX span rendered as HTML only, a MathJax v2 span whose script
    /// is gone -- is left as it came, its glyphs the only text it has.
    #[test]
    fn standardize_math_leaves_a_formula_it_recovers_nothing_from() {
        let html_only = r#"<span class="katex"><span class="katex-html"><span>π</span><span>r2</span></span></span>"#;
        let mathjax = r#"<span class="MathJax"><span>x+1</span></span>"#;
        assert_eq!(
            standardize_math(&[html_only.into(), mathjax.into()], true, true),
            vec![None, None]
        );
    }

    /// The `fastCheck` is made once over all the fragments, as over a page's content: an element it does not name,
    /// here a MediaWiki fallback image under upstream's check, is standardized when another fragment holds a `<math>`,
    /// and not alone. `convert_mathml`'s check names it.
    #[test]
    fn standardize_math_checks_for_math_once_over_every_fragment() {
        let image =
            r#"<img class="mwe-math-fallback-image-inline" alt="x^2" src="x.svg">"#.to_string();
        assert_eq!(
            standardize_math(std::slice::from_ref(&image), false, false),
            vec![None]
        );
        assert!(
            standardize_math(std::slice::from_ref(&image), true, false)[0]
                .as_deref()
                .is_some_and(|out| out.contains(r#"data-latex="x^2""#)),
            "convert_mathml's check names MediaWiki's image"
        );
        let both = standardize_math(&[image, "<math><mi>y</mi></math>".into()], false, false);
        assert!(
            both[0]
                .as_deref()
                .is_some_and(|m| m.contains(r#"data-latex="x^2""#)),
            "{both:?}"
        );
    }

    /// What `is_block_display` reads around a formula comes in stand-ins: a `<p>` before it makes a bare `<math>` a
    /// block, as on a page, and an ancestor's `data-display` too; neither stand-in is returned.
    #[test]
    fn standardize_math_reads_display_from_the_stand_ins_around_the_formula() {
        let bare = "<math><mi>x</mi></math>";
        let inline =
            standardize_one(&format!(r#"<div data-hark-math-root="">{bare}</div>"#)).unwrap();
        assert!(inline.contains(r#"display="inline""#), "{inline}");
        let after_p = standardize_one(&format!(
            r#"<div data-hark-math-root=""><p data-hark-math-previous=""></p>{bare}</div>"#
        ))
        .unwrap();
        assert!(
            after_p.starts_with("<math") && after_p.contains(r#"display="block""#),
            "{after_p}"
        );
        let in_display = standardize_one(&format!(
            r#"<div data-display="block"><span data-hark-math-root="">{bare}</span></div>"#
        ))
        .unwrap();
        assert!(in_display.contains(r#"display="block""#), "{in_display}");
    }

    /// A rendered MathJax v2 formula comes as its preview, its span and its source script: one formula, the TeX the
    /// script holds, the preview and the script swept as on a page.
    #[test]
    fn standardize_math_reads_a_mathjax_v2_formula_whole() {
        let out = standardize_one(concat!(
            r#"<div data-hark-math-root=""><span class="MathJax_Preview">x^2</span>"#,
            r#"<span class="MathJax"><span>x2</span></span><script type="math/tex">x^2</script></div>"#
        ))
        .unwrap();
        assert_eq!(out.matches("<math").count(), 1, "{out}");
        assert!(
            out.contains(r#"data-latex="x^2""#)
                && !out.contains("MathJax_Preview")
                && !out.contains("<script"),
            "{out}"
        );
    }

    #[test]
    fn plain_mathml_keeps_its_content_and_takes_latex_from_text_not_alttext() {
        // The core bundle never reads `alttext` for `data-latex` -- `getBasicLatexFromElement`
        // has no branch for it and falls through to the element's own text. A port that
        // "helpfully" used `MathData::latex` here would emit `data-latex="x^{2}"`.
        let doc = parse(r#"<body><p><math alttext="x^{2}"><mi>x</mi></math></p></body>"#);
        let root = doc.select("body").nodes()[0];
        assert_eq!(apply_math_rules(&root, false), 1);

        let html = doc.html();
        assert!(html.contains(r#"data-latex="x""#), "{html}");
        assert!(html.contains(r#"display="inline""#), "{html}");
        assert!(html.contains("<mi>x</mi>"), "{html}");
    }

    #[test]
    fn katex_latex_comes_from_the_annotation_and_display_from_the_container() {
        let doc = parse(
            r#"<body><span class="katex-display"><span class="katex">
               <span class="katex-mathml"><math><semantics>
               <annotation encoding="application/x-tex">\frac{1}{2}</annotation>
               </semantics></math></span>
               <span class="katex-html">1/2</span></span></span></body>"#,
        );
        let root = doc.select("body").nodes()[0];
        // Six elements match the selector list: .katex-display, .katex, .katex-mathml, math,
        // the annotation and .katex-html. Only the outermost produces visible output -- the
        // other five are replaced inside a subtree that is already detached -- but every one
        // of them is counted, which is upstream's processedCount.
        assert_eq!(apply_math_rules(&root, false), 6);

        let html = doc.html();
        assert!(html.contains(r#"data-latex="\frac{1}{2}""#), "{html}");
        assert!(html.contains(r#"display="block""#), "{html}");
        assert!(
            !html.contains("katex-html"),
            "old subtree must be gone: {html}"
        );
    }

    #[test]
    fn a_script_removed_by_an_earlier_match_still_counts_but_is_not_reinserted() {
        // `span.MathJax` is processed first and its cleanup deletes the sibling math/tex
        // script, which is itself in the (static) match list. Reaching it later, upstream's
        // `replaceWith` is a no-op because the node has no parent -- but processedCount still
        // went up. A port that skipped detached nodes would return 1, and one that called
        // `replace_with_html` unguarded would splice an orphan <math> into the arena.
        let doc = parse(
            r#"<body><p><span class="MathJax" data-latex="a+b">a+b</span>
               <script type="math/tex">a+b</script></p></body>"#,
        );
        let root = doc.select("body").nodes()[0];
        assert_eq!(apply_math_rules(&root, false), 2);

        let html = doc.html();
        assert_eq!(doc.select("math").nodes().len(), 1, "{html}");
        assert!(!html.contains("math/tex"), "{html}");
        assert!(html.contains(r#"data-latex="a+b""#), "{html}");
    }

    #[test]
    fn mathjax_chtml_is_rebuilt_into_mathml_with_glyphs_folded() {
        // No assistive MathML and no annotation: the mjx-* render tree is all there is.
        // U+1D467 is MATHEMATICAL BOLD ITALIC SMALL Z; NFKC folds it to plain "z".
        let doc = parse(
            "<body><mjx-container display=\"true\"><mjx-math display=\"true\">\
             <mjx-mi><mjx-c>\u{1D467}</mjx-c></mjx-mi>\
             <mjx-mo><mjx-c>=</mjx-c></mjx-mo>\
             <mjx-msqrt><mjx-surd><mjx-c>\u{221A}</mjx-c></mjx-surd>\
             <mjx-box><mjx-mn><mjx-c>2</mjx-c></mjx-mn></mjx-box></mjx-msqrt>\
             </mjx-math></mjx-container></body>",
        );
        let root = doc.select("body").nodes()[0];
        assert_eq!(apply_math_rules(&root, false), 1);

        let html = doc.html();
        assert!(html.contains("<mi>z</mi>"), "{html}");
        assert!(html.contains("<mo>=</mo>"), "{html}");
        // mjx-surd carries the radical glyph, which MathML leaves implicit: only the mjx-box
        // radicand survives.
        assert!(html.contains("<msqrt><mn>2</mn></msqrt>"), "{html}");
        assert!(html.contains(r#"display="block""#), "{html}");
        assert!(!html.contains("mjx-"), "{html}");
    }

    #[test]
    fn a_tagged_equation_table_is_flattened_in_the_copy_not_the_document() {
        let doc = parse(
            r#"<body><math display="block"><mtable><mlabeledtr>
               <mtd><mtext>(1)</mtext></mtd>
               <mtd><mi>E</mi><mo>=</mo><mi>m</mi></mtd>
               </mlabeledtr></mtable></math></body>"#,
        );
        let math = doc.select("math").nodes()[0];
        let data = get_mathml_from_element(&math).expect("mathml recovered");

        assert!(!data.mathml.contains("mlabeledtr"), "{}", data.mathml);
        assert!(!data.mathml.contains("mtable"), "{}", data.mathml);
        assert!(
            data.mathml.contains(r#"<mspace width="2em">"#),
            "{}",
            data.mathml
        );
        let eq = data.mathml.find("<mi>E</mi>").expect("equation kept");
        let label = data.mathml.find("(1)").expect("label kept");
        assert!(
            eq < label,
            "label must follow the equation: {}",
            data.mathml
        );

        // The flattening happens on a clone: a port that edited the live node in place would
        // leave the document without its table, and every later pass would see the edit.
        assert!(doc.html().contains("mlabeledtr"), "live document untouched");
    }

    #[test]
    fn a_multi_row_table_is_left_alone() {
        let doc = parse(
            r#"<body><math><mtable>
               <mlabeledtr><mtd><mtext>(1)</mtext></mtd><mtd><mi>a</mi></mtd></mlabeledtr>
               <mtr><mtd><mi>b</mi></mtd></mtr>
               </mtable></math></body>"#,
        );
        let math = doc.select("math").nodes()[0];
        let data = get_mathml_from_element(&math).unwrap();
        assert!(
            data.mathml.contains("mlabeledtr"),
            "genuine systems survive"
        );
    }

    #[test]
    fn raw_dollar_latex_is_wrapped_only_when_a_math_library_is_present() {
        let with_lib = parse(
            r#"<body><script src="https://cdn.example/mathjax@3/tex-chtml.js"></script>
               <p>Let $x^2$ be</p></body>"#,
        );
        note_math_library(&with_lib);
        wrap_raw_latex_delimiters(&with_lib.select("body").nodes()[0]);
        let html = with_lib.html();
        assert!(html.contains(r#"data-latex="x^2""#), "{html}");
        assert!(html.contains(r#"display="inline""#), "{html}");

        let without_lib = parse(r#"<body><p>Let $x^2$ be</p></body>"#);
        note_math_library(&without_lib);
        wrap_raw_latex_delimiters(&without_lib.select("body").nodes()[0]);
        assert!(!without_lib.html().contains("<math"), "no library, no scan");
    }

    #[test]
    fn the_library_gate_survives_the_removal_pass_that_deletes_the_script() {
        // Upstream reads `this.doc`, which the removal passes never touch; here they run on the
        // same tree, and `script:not([type^="math/"])` takes the library out before
        // standardizeContent. Sampling at parse time is what keeps the two in step.
        let doc = parse(
            r#"<html><head><script src="https://cdn.example/mathjax@3/tex-chtml.js"></script>
               </head><body><article><p>Let $x^2$ be</p></article></body></html>"#,
        );
        note_math_library(&doc);
        doc.select("script").remove();

        wrap_raw_latex_delimiters(&doc.select("article").nodes()[0]);
        let html = doc.html();
        assert!(html.contains(r#"data-latex="x^2""#), "{html}");
    }

    #[test]
    fn currency_is_not_mistaken_for_math_but_backslash_delimiters_always_win() {
        let doc = parse(
            r#"<body><script src="/katex.min.js"></script>
               <p>It cost $5 and then $10 more.</p>
               <p>and \(y\) too</p></body>"#,
        );
        note_math_library(&doc);
        wrap_raw_latex_delimiters(&doc.select("body").nodes()[0]);
        let html = doc.html();
        // The span between the dollars ends in a space, which the delimiter rule forbids, and
        // it carries no command or `_^{}` structure either.
        assert!(html.contains("It cost $5 and then $10 more."), "{html}");
        // `\(...\)` needs no heuristic: a bare "y" is accepted.
        assert!(html.contains(r#"data-latex="y""#), "{html}");
    }

    #[test]
    fn block_dollars_stay_block_only_when_alone_in_their_parent() {
        let doc = parse(
            r#"<body><script src="/mathjax.js"></script>
               <p>$$\int x$$</p><p>see $$\int y$$ here</p></body>"#,
        );
        note_math_library(&doc);
        wrap_raw_latex_delimiters(&doc.select("body").nodes()[0]);
        let html = doc.html();
        assert!(
            html.contains(r#"display="block" data-latex="\int x""#),
            "{html}"
        );
        assert!(
            html.contains(r#"display="inline" data-latex="\int y""#),
            "{html}"
        );
    }

    #[test]
    fn js_trim_keeps_next_line_and_strips_the_byte_order_mark() {
        // The naive-port trap. JS `String.trim()` does not treat U+0085 (NEL) as whitespace but
        // does treat U+FEFF as whitespace; Rust's `str::trim()` is the exact opposite on both.
        // The annotation path trims, so a stray NEL has to survive into `data-latex`.
        assert_eq!(js_trim("\u{85}\\alpha\u{85}"), "\u{85}\\alpha\u{85}");
        assert_eq!(js_trim("\u{feff} \\beta \u{feff}"), "\\beta");
        assert_eq!("\u{85}\\alpha\u{85}".trim(), "\\alpha", "std disagrees");

        let doc = parse(
            "<body><span class=\"katex\"><span class=\"katex-mathml\">\
             <annotation encoding=\"application/x-tex\">\u{85}\\alpha\u{85}</annotation>\
             </span></span></body>",
        );
        let el = doc.select("span.katex").nodes()[0];
        assert_eq!(
            get_basic_latex_from_element(&el).as_deref(),
            Some("\u{85}\\alpha\u{85}")
        );
    }

    #[test]
    fn latex_is_recovered_from_rendering_service_urls() {
        // Bare query string (CodeCogs style): no named parameter to find.
        assert_eq!(
            extract_latex_from_image_src("https://s.example/png.latex?%5Cfrac%7Ba%7D%7Bb%7D"),
            Some(r"\frac{a}{b}".to_string())
        );
        // Google Charts' `chl`.
        assert_eq!(
            extract_latex_from_image_src("https://chart.example/chart?cht=tx&chl=x%5Ccdot+y"),
            Some(r"x\cdot y".to_string())
        );
        // Path segment carrying an encoded backslash, scanned from the end.
        assert_eq!(
            extract_latex_from_image_src("https://render.example/v1/%5Csum_%7Bi%7D/img.png"),
            Some(r"\sum_{i}".to_string())
        );
        // No LaTeX command anywhere: a plain image must not be mistaken for a formula.
        assert_eq!(
            extract_latex_from_image_src("https://example.com/cat.png?w=20"),
            None
        );
        // Malformed escape: decodeURIComponent throws, decodeLatex catches, we return None.
        assert_eq!(
            extract_latex_from_image_src("https://s.example/x?latex=%ZZ"),
            None
        );
    }

    #[test]
    fn wordpress_latex_images_prefer_alt_then_the_src_query() {
        let doc = parse(concat!(
            r#"<body><img class="latex" alt="\int_0^1 f" src="/latex.php?latex=ignored">"#,
            r#"<img class="latex" src="https://s.w.org/latex.php?latex=%5Cint_0%5E1+f&bg=T">"#,
            r#"<img class="latex" src="https://s.w.org/latex.php?latex=a+%2B+b">"#,
            "</body>"
        ));
        let imgs = doc.select("img.latex");
        assert_eq!(
            get_basic_latex_from_element(&imgs.nodes()[0]).as_deref(),
            Some(r"\int_0^1 f")
        );
        assert_eq!(
            get_basic_latex_from_element(&imgs.nodes()[1]).as_deref(),
            Some(r"\int_0^1 f")
        );
        // Upstream decodes *before* turning `+` into a space, so an escaped plus (`%2B`) is
        // decoded to `+` and then destroyed with the separators: "a + b" becomes "a   b".
        // Ported as written, bug included.
        assert_eq!(
            get_basic_latex_from_element(&imgs.nodes()[2]).as_deref(),
            Some("a   b")
        );
    }

    #[test]
    fn nfkc_subset_folds_the_math_alphabets() {
        assert_eq!(normalize_math_glyphs("\u{1D400}"), "A"); // bold capital A
        assert_eq!(normalize_math_glyphs("\u{1D7F3}"), "7"); // sans-serif bold digit 7
        assert_eq!(normalize_math_glyphs("\u{210E}"), "h"); // Planck constant, italic h's slot
        assert_eq!(normalize_math_glyphs("\u{1D6C2}"), "α"); // bold small alpha
        assert_eq!(normalize_math_glyphs("x\u{2062}y"), "xy"); // invisible times dropped

        // Unassigned hole in the italic alphabet: NFKC leaves it, so we must too.
        assert_eq!(normalize_math_glyphs("\u{1D455}"), "\u{1D455}");
    }

    #[test]
    fn display_mode_checks_run_in_upstream_order() {
        let doc = parse(
            r#"<body><p>intro</p><span id="after-p" class="mwe-math-element">x</span>
               <span id="inline-katex" class="katex">y</span>
               <span id="mjx" display="false">z</span>
               <span id="plain">w</span></body>"#,
        );
        // Check 4: any element whose previous element sibling is a <p> is block.
        assert!(is_block_display(&doc.select("#after-p").nodes()[0]));
        // Check 6 returns: a .katex outside .katex-display is inline, full stop.
        assert!(!is_block_display(&doc.select("#inline-katex").nodes()[0]));
        // Check 7 returns: display="false" is explicitly not block.
        assert!(!is_block_display(&doc.select("#mjx").nodes()[0]));
        assert!(!is_block_display(&doc.select("#plain").nodes()[0]));
    }

    #[test]
    fn a_class_merely_containing_block_counts_as_display() {
        // Surprising, and upstream: the check is a substring test over the whole class
        // attribute, so "inline-block" -- which means the opposite -- reads as block.
        let doc = parse(r#"<body><span class="inline-block">x</span></body>"#);
        assert!(is_block_display(&doc.select("span").nodes()[0]));
    }

    #[test]
    fn data_mathml_attributes_are_parsed_for_content_and_display() {
        let doc = parse(concat!(
            r#"<body><span data-mathml="&lt;math display=&quot;block&quot;&gt;"#,
            r#"&lt;mi&gt;q&lt;/mi&gt;&lt;/math&gt;">x</span></body>"#
        ));
        let el = doc.select("span").nodes()[0];
        let data = get_mathml_from_element(&el).expect("mathml recovered");
        assert!(data.is_block);
        assert!(data.mathml.contains("<mi>q</mi>"), "{}", data.mathml);
    }

    #[test]
    fn create_clean_math_el_escapes_latex_into_both_slots() {
        let out = create_clean_math_el(None, Some(r#"a < b & "c""#), true);
        assert!(
            out.contains(r#"data-latex="a &lt; b &amp; &quot;c&quot;""#),
            "{out}"
        );
        assert!(out.contains(r#">a &lt; b &amp; "c"<"#), "{out}");
        assert!(out.contains(r#"display="block""#), "{out}");

        // No MathML and no LaTeX still produces the element, with an empty data-latex.
        let empty = create_clean_math_el(None, None, false);
        assert!(empty.contains(r#"data-latex="">"#), "{empty}");
        assert!(empty.ends_with("></math>"), "{empty}");
    }

    #[test]
    fn no_math_means_no_work() {
        let doc = parse("<body><p>just prose, $ and all</p></body>");
        assert_eq!(apply_math_rules(&doc.select("body").nodes()[0], false), 0);
    }

    fn image(html: &str) -> Document {
        parse(&format!("<body><p>{html}</p></body>"))
    }

    fn formula_image_of(html: &str, upstream: Option<&str>) -> Option<(String, bool)> {
        let doc = image(html);
        let img = doc.select("img").nodes()[0];
        formula_image(&img, upstream.map(str::to_string))
    }

    /// A formula's own delimiters go, and say inline or display; text that is not one delimited span is left whole.
    #[test]
    fn an_alts_own_delimiters_are_stripped_and_say_its_display() {
        assert_eq!(strip_tex_delimiters("$x=y=z=0$"), Some(("x=y=z=0", false)));
        assert_eq!(
            strip_tex_delimiters(" $$ a^3 + b^3 $$ "),
            Some(("a^3 + b^3", true))
        );
        assert_eq!(
            strip_tex_delimiters(r"\[\frac{1}{2}\]"),
            Some((r"\frac{1}{2}", true))
        );
        assert_eq!(strip_tex_delimiters(r"\(a_1\)"), Some(("a_1", false)));
        assert_eq!(
            strip_tex_delimiters(r"$\$20$"),
            Some((r"\$20", false)),
            "TeX's dollar sign"
        );
        assert_eq!(
            strip_tex_delimiters(r"$$a \\ b \\$$"),
            Some((r"a \\ b \\", true)),
            "a row break"
        );
        for not_one_span in [
            "$5 and $10",
            "$x$ and $y$",
            "$$",
            "$$$$$",
            "$$ - $$$",
            "$$$x$$$",
            r"$x\$",
            r"$a\\$b$",
            r"\(x\) and \(y\)",
            r"\alpha",
        ] {
            assert_eq!(strip_tex_delimiters(not_one_span), None, "{not_one_span}");
        }
    }

    /// AoPS draws every formula as an `img.latex` (or `latexcenter`) from its own host, the TeX in its alt with the
    /// delimiters the poster typed: upstream reads one only when the alt holds a command.
    #[test]
    fn an_aops_formula_image_gives_its_alt_without_a_command() {
        let src = "https://latex.artofproblemsolving.com/8/3/e/83ef.png";
        assert_eq!(
            formula_image_of(
                &format!(r#"<img src="{src}" class="latex" alt="$x=y=z=0$">"#),
                None
            ),
            Some(("x=y=z=0".into(), false))
        );
        assert_eq!(
            formula_image_of(
                &format!(r#"<img src="{src}" class="latexcenter" alt="$$|a| = 1$$">"#),
                None
            ),
            Some(("|a| = 1".into(), true))
        );
        assert_eq!(
            formula_image_of(
                &format!(r#"<img src="{src}" class="latex" alt="$ 11 $">"#),
                None
            ),
            Some(("11".into(), false)),
            "its class says formula, whatever the spaces"
        );
        // one with a command was upstream's already: its TeX is kept, its delimiters go
        assert_eq!(
            formula_image_of(
                &format!(r#"<img src="{src}" class="latex" alt="$\frac{{1}}{{n}}$">"#),
                Some(r"$\frac{1}{n}$")
            ),
            Some((r"\frac{1}{n}".into(), false))
        );
        // AoPS's Asymptote source is a diagram's code, its labels' commands or not, and an alt of two spans would keep
        // its delimiters inside the `<math>`
        assert_eq!(
            formula_image_of(
                &format!(
                    r#"<img src="{src}" class="latexcenter" alt="[asy] draw((0,0)--(1,1)); [/asy]">"#
                ),
                None
            ),
            None
        );
        let labelled = r#"[asy] label("$\frac{1}{2}$", (0,0)); [/asy]"#;
        let labelled_img = format!(r#"<img src="{src}" class="latexcenter" alt='{labelled}'>"#);
        assert_eq!(formula_image_of(&labelled_img, Some(labelled)), None);
        for two_spans in ["$x$ and $y$", r"\[x\] and \[y\]"] {
            let img = format!(r#"<img src="{src}" class="latex" alt="{two_spans}">"#);
            assert_eq!(formula_image_of(&img, None), None, "{two_spans}");
        }
    }

    /// A rendering service's image whose alt repeats the TeX in its URL is a formula, command or not; and an alt that
    /// is one delimited span with no space inside a lone `$`, as LaTeX2HTML writes it, is one too.
    #[test]
    fn a_renderer_image_whose_alt_repeats_its_url_is_a_formula() {
        let codecogs = r#"<img src="https://latex.codecogs.com/png.latex?f%28x%29" alt="f(x)">"#;
        assert_eq!(
            formula_image_of(codecogs, None),
            Some(("f(x)".into(), false))
        );
        let mimetex = r#"<img src="/cgi-bin/mimetex.cgi?2^n" alt="2^n">"#;
        assert_eq!(formula_image_of(mimetex, None), Some(("2^n".into(), false)));
        let charts =
            r#"<img src="https://chart.googleapis.com/chart?cht=tx&chl=a+%2B+b" alt="a + b">"#;
        assert_eq!(
            formula_image_of(charts, None),
            Some(("a + b".into(), false))
        );
        // whitespace aside, CodeCogs' `&space;` among it, and a `+` read as itself as well as a space
        let spaced =
            r#"<img src="https://latex.codecogs.com/gif.latex?e%3D%28i%2Cj%29" alt="e = (i,j)">"#;
        assert_eq!(
            formula_image_of(spaced, None),
            Some(("e = (i,j)".into(), false))
        );
        let codecogs_space = r#"<img src="https://latex.codecogs.com/gif.latex?f(x)&space;=&space;2" alt="f(x) = 2">"#;
        assert_eq!(
            formula_image_of(codecogs_space, None),
            Some(("f(x) = 2".into(), false))
        );
        let plus = r#"<img src="https://latex.codecogs.com/png.latex?x^2+1" alt="x^2+1">"#;
        assert_eq!(formula_image_of(plus, None), Some(("x^2+1".into(), false)));
        // Habr flags its formula images `data-tex`, which the maths rule would read by their alt, `$` and all
        let habr = r#"<img src="https://habrastorage.org/getpro/habr/formulas/d26.svg" alt="$k^2$" data-tex="inline">"#;
        assert_eq!(formula_image_of(habr, None), Some(("k^2".into(), false)));
        let latex2html = r#"<img src="img12.png" alt="$C = N_D - N_A$">"#;
        assert_eq!(
            formula_image_of(latex2html, None),
            Some(("C = N_D - N_A".into(), false))
        );
    }

    /// The tests leave every other image an image: a photo; an alt equal to a URL's query in a `src` naming no TeX
    /// renderer (`text`, `context`, `textures`, a `math.` host) or a Google Chart that is not a TeX one; a class only
    /// starting `latex`; prices and banners written with dollars; and a WordPress `latex.php` image, which the maths
    /// rule reads, though the small-image removal counts it a formula (`is_formula_image`).
    #[test]
    fn other_images_stay_images() {
        for html in [
            r#"<img src="/cat.jpg" alt="a cat">"#,
            r#"<img src="https://cdn.test/i.png?w=20" alt="20">"#,
            r#"<img src="https://shop.test/p.png?red" alt="red">"#,
            r#"<img src="https://cdn.test/textures/wood.png?red" alt="red">"#,
            r#"<img src="/img/text-banner.png?sale" alt="sale">"#,
            r#"<img src="https://cdn.example.com/context/btn.png?Next" alt="Next">"#,
            r#"<img src="https://math.example.edu/people/photo.php?id=7&eq=Smith" alt="Smith">"#,
            r#"<img src="https://chart.googleapis.com/chart?cht=qr&chl=https%3A%2F%2Fa.test" alt="https://a.test">"#,
            r#"<img src="/eq.png" class="equation" alt="x^2">"#,
            r#"<img src="/fig.png" class="latex-figure" alt="Diagram of the apparatus">"#,
            r#"<img src="/fig.png" class="latexpage" alt="Figure 3">"#,
            r#"<img src="/a.png" alt="$5 and $10">"#,
            r#"<img src="/a.png" alt="$ SALE $">"#,
            r#"<img src="/a.png" alt="$SALE $">"#,
            r#"<img src="/a.png" alt="$&nbsp;SALE&nbsp;$">"#,
            r#"<img src="/a.png" alt="$&#9;SALE&#9;$">"#,
            r#"<img src="/a.png" alt="$$ SALE $$">"#,
            r#"<img src="https://latex.codecogs.com/png.latex?f%28x%29" alt="equation 3">"#,
            r#"<img src="https://cdn.test/thumb.png?latex" alt="latex">"#,
            r#"<img src="/a.png" alt="$$$$$">"#,
            r#"<img src="/a.png" alt="$$ - $$$">"#,
            r#"<img src="/a.png" alt="$$$ Save money $$$">"#,
            r#"<img src="/a.png" class="latex" alt=" ">"#,
        ] {
            assert_eq!(formula_image_of(html, None), None, "{html}");
            assert!(
                !is_formula_image(&image(html).select("img").nodes()[0]),
                "{html}"
            );
        }
        // the maths rule reads these ones' TeX itself, though the small-image removal counts them formulas
        let wordpress =
            r#"<img class="latex" src="https://s0.wp.com/latex.php?latex=x%5E2&bg=T" alt="x^2">"#;
        let attributed = r#"<img src="/eq.png" data-latex="x^{2}" alt="$x^2$">"#;
        for html in [wordpress, attributed] {
            assert_eq!(formula_image_of(html, None), None, "{html}");
            assert!(
                is_formula_image(&image(html).select("img").nodes()[0]),
                "{html}"
            );
        }
    }

    /// QuickLaTeX draws a formula as an image whose alt is its TeX, with no command and no TeX in the `src`: known by
    /// its classes, its cache's file names or its title. Its displayed class says display; padding in the alt goes;
    /// an alt an SEO plugin filled with the page's title is words, not TeX, and is refused.
    #[test]
    fn a_quicklatex_image_is_a_formula_by_its_class_its_cache_or_its_title() {
        let cache = "https://blog.test/wp-content/ql-cache/quicklatex.com-4391dab130ce0862282f2e6aea1d454d_l3.png";
        let inline = format!(
            r#"<img src="{cache}" class="ql-img-inline-formula quicklatex-auto-format" alt="  B   " title="Rendered by QuickLaTeX.com" height="12" width="14">"#
        );
        assert_eq!(formula_image_of(&inline, None), Some(("B".into(), false)));
        let displayed = format!(
            r#"<img src="{cache}" class="ql-img-displayed-equation quicklatex-auto-format" alt="F_B = m_{{fluid}} g" title="Rendered by QuickLaTeX.com">"#
        );
        assert_eq!(
            formula_image_of(&displayed, None),
            Some(("F_B = m_{fluid} g".into(), true))
        );
        let cache_only = format!(r#"<img src="{cache}" class="img-fluid" alt="7x^2=5">"#);
        assert_eq!(
            formula_image_of(&cache_only, None),
            Some(("7x^2=5".into(), false))
        );
        let title_only = r#"<img src="/a.png" alt="7x^2=5" title="Rendered by QuickLaTeX.com">"#;
        assert_eq!(
            formula_image_of(title_only, None),
            Some(("7x^2=5".into(), false))
        );
        // a displayed equation with a command is upstream's already; its class still says display
        let command = format!(
            r#"<img src="{cache}" class="ql-img-displayed-equation" alt="\frac{{a}}{{b}}">"#
        );
        assert_eq!(
            formula_image_of(&command, Some(r"\frac{a}{b}")),
            Some((r"\frac{a}{b}".into(), true))
        );
        for words in [
            "Составить уравнение образа окружности",
            "Prove that : (cosec θ –",
        ] {
            let seo = format!(r#"<img src="{cache}" class="ql-img-inline-formula" alt="{words}">"#);
            assert_eq!(formula_image_of(&seo, None), None, "{words}");
        }
        assert!(is_formula_image(&image(&inline).select("img").nodes()[0]));
    }

    /// The TeX in an image's `src` gives way to its alt when the two are one formula: the URL's `+` read as a space,
    /// CodeCogs' `&plus;` and `&space;`, and mathTeX's directives and colour wrapper are no difference. Otherwise the
    /// `src` is read as the page meant it.
    #[test]
    fn the_alt_wins_over_the_tex_in_the_src_when_the_two_are_one_formula() {
        let cases = [
            // a raw query, never form-encoded: its `+` a plus
            (
                r#"<img src="https://latex.example.net/latex-0.tex?p \in \mathbb{R}^+" alt="p \in \mathbb{R}^+" class="tex">"#,
                r"p \in \mathbb{R}^+",
            ),
            (
                r#"<img alt="\left(\frac{1+2}{2}\right)" src="https://latex.codecogs.com/gif.latex?%5Cleft%28%5Cfrac%7B1&amp;plus;2%7D%7B2%7D%5Cright%29">"#,
                r"\left(\frac{1+2}{2}\right)",
            ),
            (
                r#"<img src="http://latex.codecogs.com/svg.latex?12\div&amp;space;4" alt="12\div 4">"#,
                r"12\div 4",
            ),
            (
                r#"<img alt="H=\sqrt{2}" src="https://images.example.pl/cgi-bin/mathtex.cgi?\png \definecolor{mgray}{RGB}{47,47,47}\color{mgray}{H=\sqrt{2}}">"#,
                r"H=\sqrt{2}",
            ),
            (
                r#"<img src="../mimetex/?F_T(x)=F_0(x)+\sum_{t=1}^{T}\eta_t h_t(x)." alt="F_T(x)=F_0(x)+\sum_{t=1}^{T}\eta_t h_t(x).">"#,
                r"F_T(x)=F_0(x)+\sum_{t=1}^{T}\eta_t h_t(x).",
            ),
        ];
        for (html, want) in cases {
            let doc = image(html);
            let img = doc.select("img").nodes()[0];
            let upstream = extract_latex_from_image_src(&img.attr("src").unwrap());
            assert!(upstream.is_some(), "{html}");
            assert_eq!(
                formula_image(&img, upstream),
                Some((want.to_string(), false)),
                "{html}"
            );
        }
        // with no alt to give way to, the src is read as the page meant it: a raw `+` kept, references decoded,
        // directives gone; a form-encoded query's `+` is still a space
        let read = |src: &str| {
            let doc = image(&format!(r#"<img src="{src}" alt="formula">"#));
            let img = doc.select("img").nodes()[0];
            formula_image(&img, extract_latex_from_image_src(src)).map(|(tex, _)| tex)
        };
        assert_eq!(
            read(r"https://latex.example.net/latex-0.tex?\mathbb{R}^+").as_deref(),
            Some(r"\mathbb{R}^+")
        );
        assert_eq!(
            read(r"https://latex.codecogs.com/gif.latex?\dpi{150}&space;\bg_white&space;\frac{1&plus;x}{2}")
                .as_deref(),
            Some(r"\frac{1+x}{2}")
        );
        assert_eq!(
            read("https://chart.googleapis.com/chart?cht=tx&chl=%5Calpha+%5Cbeta").as_deref(),
            Some(r"\alpha \beta")
        );
        assert_eq!(
            read(r"/cgi-bin/mathtex.cgi?\gif\color{red}{\frac{a}{b}}").as_deref(),
            Some(r"\frac{a}{b}")
        );
        // the alt of another formula does not win
        let other = image(
            r#"<img src="https://latex.codecogs.com/gif.latex?\frac{a}{b}" alt="\frac{b}{a}">"#,
        );
        let img = other.select("img").nodes()[0];
        assert_eq!(
            formula_image(&img, Some(r"\frac{a}{b}".into())),
            Some((r"\frac{a}{b}".into(), false))
        );
        // upstream's reading of every `+` as a space stands without the switch
        assert_eq!(
            extract_latex_from_image_src(r"https://latex.example.net/latex-0.tex?\mathbb{R}^+")
                .as_deref(),
            Some(r"\mathbb{R}^ ")
        );
    }

    /// More formula images whose alt is bare TeX, each known by its class or its cache: Sphinx imgmath (`img.math`,
    /// `_images/math/<sha1>.png` or an inline SVG), `img.tex` (sdamgia's `formula/svg/`), Doxygen's `formulaInl` and
    /// `formulaDsp`, SPIP's `local/cache-TeX/` and its thumbnails' titled alts, Open Problem Garden's `teximage`,
    /// schullv's `mathjax-formula`, KöMaL's `keplet.cgi`, numbered `_eq` images with a titled alt; and LaTeX2HTML's
    /// spaced dollars when TeX is inside them.
    #[test]
    fn more_formula_images_give_their_alt() {
        let sha = "745e55926bd59d8dbf0550af37905b8e93e38bc4";
        let md5 = "58a2d546f6803730f6efe2b8d19092a4";
        for (html, want, display) in [
            (
                format!(r#"<img class="math" src="../_images/math/{sha}.png" alt="n_{{min}} = min(n_{{samples}}, n_{{features}})">"#),
                "n_{min} = min(n_{samples}, n_{features})",
                false,
            ),
            (
                r#"<img class="math" src="data:image/svg+xml;base64,PD94bWw=" alt="t">"#.to_string(),
                "t",
                false,
            ),
            (
                format!(r#"<img src="_images/math/{sha}.png" alt="t">"#),
                "t",
                false,
            ),
            (
                r#"<img class="tex" src="https://ege.example.ru/formula/svg/d7/d7766983.svg" alt="x^2-4x+3=0">"#.to_string(),
                "x^2-4x+3=0",
                false,
            ),
            (
                r#"<img class="formulaInl" alt="$k$" src="form_0.png">"#.to_string(),
                "k",
                false,
            ),
            (
                r#"<img class="formulaDsp" alt="$ a = b + c $" src="form_1.png">"#.to_string(),
                "a = b + c",
                true,
            ),
            (
                format!(r#"<img src="local/cache-TeX/{md5}.png" alt="C_4H_{{10}}O" title="C_4H_{{10}}O">"#),
                "C_4H_{10}O",
                false,
            ),
            (
                format!(r#"<img src="local/cache-vignettes/L71xH21/{md5}-7f71f.png" alt="1.15 C" title="1.15 C" width="71" height="21">"#),
                "1.15 C",
                false,
            ),
            (
                r#"<img class="teximage" src="/files/tex/328a9193ef68138cd913a74509c4821e1287f9e3.png" alt="$ 0-1 $">"#.to_string(),
                "0-1",
                false,
            ),
            (
                r#"<img class="teximage" src="/files/tex/318efabea08a3ce847411cec04c82b23f520b74b.png" alt="$$ a_{i}x_{i} = b.$$">"#.to_string(),
                "a_{i}x_{i} = b.",
                true,
            ),
            (
                r#"<img class="mathjax-formula" src="https://www.example.de/resources/formulas/1ee158.svg" alt="CO_2">"#.to_string(),
                "CO_2",
                false,
            ),
            (
                r#"<img src="/kep/keplet.cgi?k=64967F7DC9CBA198" alt="&#10;1&lt;t&#10;">"#.to_string(),
                "1<t",
                false,
            ),
            (
                r#"<img src="4D61_eq0218.gif" title="u=A^{-1}f" alt="u=A^{-1}f">"#.to_string(),
                "u=A^{-1}f",
                false,
            ),
            (
                r#"<img width="22" height="32" align="MIDDLE" src="img286.png" alt="$ T_1$">"#.to_string(),
                "T_1",
                false,
            ),
        ] {
            assert_eq!(
                formula_image_of(&html, None),
                Some((want.to_string(), display)),
                "{html}"
            );
            assert!(
                is_formula_image(&image(&html).select("img").nodes()[0]),
                "{html}"
            );
        }
        for html in [
            // sdamgia's spoken formulas, with soft hyphens
            "<img class=\"tex\" src=\"https://ege.example.ru/formula/svg/60/601169.svg\" alt=\"9 умно\u{ad}жить на дробь\">",
            // a photo's thumbnail, and a TeX one whose title does not repeat its alt
            r#"<img src="local/cache-vignettes/L250xH147/arton7163-0be82.jpg" alt="Le local" title="Le local">"#,
            r#"<img src="local/cache-vignettes/L71xH21/e0145ee12c11d502b40b90641a4d4c99-7f71f.png" alt="x">"#,
            r#"<img src="4D61_eq0218.gif" alt="u=A^{-1}f">"#,
            // spaced dollars with nothing of TeX inside
            r#"<img src="img12.png" alt="$ T $">"#,
            // classes that only start like a formula class
            r#"<img class="mathematics" src="/m.png" alt="x">"#,
            r#"<img class="texture" src="/t.png" alt="wood">"#,
        ] {
            assert_eq!(formula_image_of(html, None), None, "{html}");
        }
    }

    /// An alt that is a file's path is no formula under `formula_images`, though upstream's test reads a folder's name
    /// after a backslash (`\Users`) as a TeX command and converts it: a Windows path, and a name ending in an image
    /// file's extension. TeX after a colon (`f:\mathbb{R}`, `T:\ V`) is still read.
    #[test]
    fn a_file_path_alt_is_no_formula() {
        let step = |formula_images: bool| crate::standardize::elements::Externals {
            extract_latex_from_image_src: Some(extract_latex_from_image_src),
            formula_image: formula_images.then_some(formula_image as _),
            ..Default::default()
        };
        let converts = |html: &str, formula_images: bool| {
            let doc = image(html);
            let img = doc.select("img").nodes()[0];
            crate::standardize::elements::convert_formula_image(&img, &step(formula_images))
        };
        for html in [
            r#"<img src="/wp-content/uploads/2024/01/x.jpg" alt="C:\Users\gamer\Pictures\Screenshots\x.jpg">"#,
            r#"<img src="/a.png" alt=" D:\Games\Setup\readme ">"#,
            r#"<img src="/a.png" alt="\Images\logo.PNG">"#,
            r#"<img src="/a.png" class="latex" alt="C:\Users\x.png">"#,
        ] {
            assert!(converts(html, false), "upstream reads it: {html}");
            assert!(!converts(html, true), "{html}");
            let doc = image(html);
            assert!(
                !reads_as_formula_image(&doc.select("img").nodes()[0], true),
                "{html}"
            );
        }
        // a formula class's image whose alt is its file's name, which upstream's test does not read
        assert!(!converts(
            r#"<img src="/a.png" class="tex" alt="formula_12.png">"#,
            true
        ));
        for html in [
            r#"<img src="/a.png" alt="f:\mathbb{R}\to\mathbb{R}">"#,
            r#"<img src="/a.png" alt="T:\ V\to W">"#,
            r#"<img src="/a.png" alt="\frac{a}{b}">"#,
        ] {
            assert!(converts(html, true), "{html}");
        }
    }

    #[test]
    fn a_figure_command_alt_is_no_formula() {
        let step = |formula_images: bool| crate::standardize::elements::Externals {
            extract_latex_from_image_src: Some(extract_latex_from_image_src),
            formula_image: formula_images.then_some(formula_image as _),
            ..Default::default()
        };
        let converts = |html: &str, formula_images: bool| {
            let doc = image(html);
            let img = doc.select("img").nodes()[0];
            crate::standardize::elements::convert_formula_image(&img, &step(formula_images))
        };
        for html in [
            r#"<img src="img12.png" alt="$\includegraphics[width=\twidth]{eps/speechspgm}$">"#,
            r#"<img src="img3.png" alt="\epsfig{file=fig1.eps,width=8cm}">"#,
            r#"<img src="img4.png" alt="\centerline{\psfig{figure=a.ps}}">"#,
            r#"<img src="img5.png" class="latex" alt="\epsfbox{b.eps}">"#,
        ] {
            assert!(!converts(html, true), "{html}");
            let doc = image(html);
            assert!(
                !reads_as_formula_image(&doc.select("img").nodes()[0], true),
                "{html}"
            );
            assert!(
                !is_formula_image(&doc.select("img").nodes()[0]),
                "not spared by the small-image removal: {html}"
            );
        }
        assert!(
            converts(
                r#"<img src="img12.png" alt="$\includegraphics[width=\twidth]{eps/speechspgm}$">"#,
                false
            ),
            "upstream reads it"
        );
        for html in [
            r#"<img src="img6.png" alt="$\int_0^1 x\,dx$">"#,
            r#"<img src="img7.png" alt="$\includegraphicsx_1$">"#,
        ] {
            assert!(
                converts(html, true),
                "a formula, and a command that only begins with the name: {html}"
            );
        }
    }

    /// Every image the image step turns into a formula, with the switch or without, is one `formula_image_selectors`
    /// names, so a caller selecting by them sends `standardize_math` every formula image of its parse.
    #[test]
    fn the_selectors_name_every_image_the_step_converts() {
        let selectors = compile(&formula_image_selectors()).expect("the selectors compile");
        let src_pattern =
            Regex::new(&formula_image_src_pattern()).expect("the src pattern compiles");
        let step = |formula_images: bool| crate::standardize::elements::Externals {
            extract_latex_from_image_src: Some(extract_latex_from_image_src),
            formula_image: formula_images.then_some(formula_image as _),
            ..Default::default()
        };
        let images = [
            r#"<img src="https://latex.codecogs.com/png.latex?%5Calpha" alt="a">"#,
            r#"<img src="https://latex.codecogs.com/png.latex?%5calpha" alt="a">"#,
            r#"<img src="https://render.test/x?\alpha" alt="a">"#,
            r#"<img src="/a.png" alt="\alpha">"#,
            r#"<img src="/a.png" alt="$x=1$">"#,
            r#"<img src="https://latex.codecogs.com/png.latex?f%28x%29" alt="f(x)">"#,
            r#"<img src="https://www.example.org/cgi-bin/mimetex.cgi?2^n" alt="2^n">"#,
            r#"<img src="https://www.example.org/cgi-bin/MimeTex.cgi?f(x)" alt="f(x)">"#,
            r#"<img src="https://www.example.org/cgi-bin/MathTex.cgi?2^n" alt="2^n">"#,
            r#"<img src="https://chart.googleapis.com/chart?cht=tx&chl=x" alt="x">"#,
            r#"<img src="https://chart.googleapis.com/chart?cht=TX&chl=x" alt="x">"#,
            r#"<img src="/a.png" class="latex" alt="x">"#,
            r#"<img src="/q.png" class="ql-img-inline-formula" alt="x">"#,
            r#"<img src="/ql-cache/quicklatex.com-4391dab1_l3.png" alt="x">"#,
            r#"<img src="/a.png" title="Rendered by QuickLaTeX.com" alt="x">"#,
            r#"<img src="_images/math/745e55926bd59d8dbf0550af37905b8e93e38bc4.png" alt="t">"#,
            r#"<img src="/files/tex/328a9193ef68138cd913a74509c4821e1287f9e3.png" alt="t">"#,
            r#"<img src="https://ege.example.ru/formula/svg/d7/d77.svg" alt="t">"#,
            r#"<img src="local/cache-TeX/58a2d546f6803730f6efe2b8d19092a4.png" alt="t">"#,
            r#"<img src="local/cache-vignettes/L7xH2/58a2d546f6803730f6efe2b8d19092a4-7f71f.png" alt="t" title="t">"#,
            r#"<img src="keplet.cgi?k=A72D3AEA567567AC" alt="t">"#,
            r#"<img src="4D61_eq0218.gif" title="t" alt="t">"#,
            r#"<img src="form_0.png" class="formulaInl" alt="k">"#,
            r#"<img src="/s.svg" class="math" alt="k">"#,
            r#"<img src="/s.svg" class="tex" alt="k">"#,
            r#"<img src="/s.svg" class="teximage" alt="k">"#,
            r#"<img src="/s.svg" class="mathjax-formula" alt="k">"#,
        ];
        for html in images {
            let doc = image(html);
            let img = doc.select("img").nodes()[0];
            let src = img.attr("src").unwrap_or_default();
            assert!(
                img.is_match(&selectors) || src_pattern.is_match(&src),
                "not selected: {html}"
            );
            let converted = [false, true].into_iter().any(|formula_images| {
                let doc = image(html);
                let img = doc.select("img").nodes()[0];
                crate::standardize::elements::convert_formula_image(&img, &step(formula_images))
            });
            assert!(converted, "the step converts it: {html}");
        }
        for html in [
            r#"<img src="/cat.jpg" alt="a cat">"#,
            r#"<img src="https://cdn.test/i.png?w=20" alt="20">"#,
        ] {
            let doc = image(html);
            let img = doc.select("img").nodes()[0];
            assert!(!img.is_match(&selectors), "{html}");
            assert!(
                !src_pattern.is_match(&img.attr("src").unwrap_or_default()),
                "{html}"
            );
        }
    }

    /// The `src` pattern a caller finds renderer images by is the image step's renderer test: each renderer of
    /// [`TEX_RENDERERS`] that [`TEX_RENDERER_RE`] reads, in any case, before a `src`'s query and not after it, and
    /// Google's TeX chart but not its QR code. Its syntax is one Python's `re` reads too: an inline flag at its start,
    /// a class, an alternation, anchors.
    #[test]
    fn the_src_pattern_is_the_steps_renderer_test() {
        let pattern = formula_image_src_pattern();
        let compiled = Regex::new(&pattern).expect("the pattern compiles");
        // Python reads an inline flag at the start alone: every other group is a plain `(?:`
        let rest = &pattern[4..];
        assert!(
            pattern.starts_with("(?i)")
                && rest
                    .match_indices("(?")
                    .all(|(at, _)| rest[at..].starts_with("(?:")),
            "{pattern}"
        );
        let mut srcs: Vec<String> = Vec::new();
        for renderer in TEX_RENDERERS {
            assert!(TEX_RENDERER_RE.is_match(renderer), "{renderer}");
            let mixed: String = renderer
                .chars()
                .enumerate()
                .map(|(i, c)| {
                    if i % 2 == 0 {
                        c.to_ascii_uppercase()
                    } else {
                        c
                    }
                })
                .collect();
            for spelled in [renderer.to_string(), renderer.to_ascii_uppercase(), mixed] {
                srcs.push(format!("https://r.test/cgi-bin/{spelled}.cgi?f(x)"));
                srcs.push(format!("https://{spelled}.r.test/x.png"));
                srcs.push(format!("https://r.test/x.png?{spelled}=1"));
            }
        }
        srcs.extend(
            [
                "https://chart.googleapis.com/chart?cht=tx&chl=x",
                "https://chart.googleapis.com/chart?chl=x&CHT=TX",
                "https://chart.googleapis.com/chart?cht=qr&chl=x",
                "https://chart.googleapis.com/chart?cht=txt",
                "/cat.jpg",
                "/latte.png",
            ]
            .map(str::to_string),
        );
        let named = srcs.iter().filter(|src| names_tex_renderer(src)).count();
        assert_eq!(named, TEX_RENDERERS.len() * 3 * 2 + 2);
        for src in &srcs {
            assert_eq!(compiled.is_match(src), names_tex_renderer(src), "{src}");
        }
    }

    fn standardize_images(fragment: &str, formula_images: bool) -> Option<String> {
        standardize_math(&[fragment.to_string()], true, formula_images).remove(0)
    }

    /// `standardize_math` runs the image step on a fragment's images as a page's sweep does: an image whose `src` or
    /// alt holds a command becomes a formula whatever the switch says, one without a command only under
    /// `formula_images`; an image that is no formula leaves the fragment `None`; and the stand-in for a `<p>` holding
    /// nothing but the image, marked `FRAGMENT_SOLE_ATTR`, makes it a block, as the `<p>` would on a page.
    #[test]
    fn standardize_math_turns_a_formula_image_into_a_formula() {
        let alt = r#"<div data-hark-math-root=""><img src="a.png" alt="\frac{1}{2}"></div>"#;
        for formula_images in [false, true] {
            let out = standardize_images(alt, formula_images).expect("a formula");
            assert!(
                out.contains(r#"display="inline" data-latex="\frac{1}{2}""#),
                "{out}"
            );
        }
        let quicklatex = r#"<div data-hark-math-root=""><img src="/ql-cache/quicklatex.com-1f2e_l3.png" class="ql-img-inline-formula" alt="7x^2=5"></div>"#;
        assert_eq!(standardize_images(quicklatex, false), None);
        let out = standardize_images(quicklatex, true).expect("a formula");
        assert!(out.contains(r#"data-latex="7x^2=5""#), "{out}");

        assert_eq!(
            standardize_images(
                r#"<div data-hark-math-root=""><img src="/cat.jpg" alt="a cat"></div>"#,
                true
            ),
            None
        );

        let sole = r#"<div data-hark-math-root="" data-hark-math-sole=""><img src="a.png" alt="\frac{1}{2}"></div>"#;
        let out = standardize_images(sole, true).expect("a formula");
        assert!(out.contains(r#"display="block""#), "{out}");
        // a formula image beside a MathJax script in another fragment: each is standardized
        let both = standardize_math(
            &[
                quicklatex.to_string(),
                r#"<script type="math/tex">x_1</script>"#.to_string(),
            ],
            true,
            true,
        );
        assert!(both.iter().all(Option::is_some), "{both:?}");
    }

    /// Under `convert_mathml` a MathJax script whose TeX was read takes its own preview with it, the element just
    /// before it, whatever the preview shows; upstream leaves every preview, and an image in one could then take the
    /// formula's place. A preview before a script that holds nothing stays, as it is all that shows the formula.
    #[test]
    fn a_read_math_script_takes_its_preview_with_it() {
        let html = concat!(
            r#"<body><p><span style="font-size: 18pt;"><span class="MathJax_Preview"><img class="tex" "#,
            r#"src="placeholder.svg"><noscript><img src="tex_1.gif"></noscript></span>"#,
            r#"<script type="math/tex">n=-\frac{c}{b}</script></span></p>"#,
            r#"<p><span class="MathJax_Preview">\succ C</span><script type="math/tex">\succ C</script></p>"#,
            r#"<p><span class="MathJax_Preview">x</span><script type="math/tex"></script></p></body>"#,
        );
        for convert_mathml in [false, true] {
            let doc = parse(html);
            apply_math_rules(&doc.select("body").nodes()[0], convert_mathml);
            let out = doc.select("body").inner_html().to_string();
            assert!(out.contains(r#"data-latex="n=-\frac{c}{b}""#), "{out}");
            assert_eq!(out.contains("placeholder.svg"), !convert_mathml, "{out}");
            // a read script's text preview repeats its formula: under `convert_mathml` it goes with the script, where
            // upstream keeps it; a preview whose script holds no TeX is all that shows its formula, and stays
            assert_eq!(
                out.contains(r#"<span class="MathJax_Preview">\succ C</span>"#),
                !convert_mathml,
                "{out}"
            );
            assert!(
                out.contains(r#"<span class="MathJax_Preview">x</span>"#),
                "{out}"
            );
        }
    }

    /// Under `convert_mathml` the raw-TeX wrap keeps a display delimiter display with text or an element beside it
    /// (a sentence, a Sphinx equation number); upstream writes such a formula inline.
    #[test]
    fn display_delimiters_stay_display_beside_text_when_kept() {
        let html = concat!(
            r#"<body><script src="/mathjax.js"></script><p>so $$\int y$$ here</p>"#,
            r#"<p><span class="eqno">(1)</span>\[\sum_i x_i\]</p><p>and \(z\) inline</p></body>"#,
        );
        let doc = parse(html);
        note_math_library(&doc);
        wrap_raw_latex_delimiters_keeping_display(&doc.select("body").nodes()[0]);
        let out = doc.html();
        assert!(
            out.contains(r#"display="block" data-latex="\int y""#),
            "{out}"
        );
        assert!(
            out.contains(r#"display="block" data-latex="\sum_i x_i""#),
            "{out}"
        );
        assert!(out.contains(r#"display="inline" data-latex="z""#), "{out}");

        let doc = parse(html);
        note_math_library(&doc);
        wrap_raw_latex_delimiters(&doc.select("body").nodes()[0]);
        let out = doc.html();
        assert!(
            out.contains(r#"display="inline" data-latex="\int y""#),
            "{out}"
        );
        assert!(
            out.contains(r#"display="inline" data-latex="\sum_i x_i""#),
            "{out}"
        );
    }

    /// An entry of `data-semantic-attributes` is read by its whole key, up to the next entry.
    #[test]
    fn a_semantic_attribute_is_one_whole_entry() {
        let attributes = r"mylatex:q;latex:x;y_{f(x;y)};texclass:ORD";
        assert_eq!(
            semantic_attribute(attributes, "latex"),
            Some("x;y_{f(x;y)}")
        );
        assert_eq!(semantic_attribute(attributes, "texclass"), Some("ORD"));
        assert_eq!(semantic_attribute("mylatex:q", "latex"), None);
        // TeX's thin space before a word and a colon is no separator
        assert_eq!(
            semantic_attribute(r"latex:\exists\;f:X\to Y;texclass:ORD", "latex"),
            Some(r"\exists\;f:X\to Y")
        );
        // TeX's `\\` line break before the separator leaves it one
        assert_eq!(
            semantic_attribute(r"latex:a\\;texclass:ORD", "latex"),
            Some(r"a\\")
        );
        // a `;` before a word and a colon inside the TeX, no entry's name, is no separator
        assert_eq!(
            semantic_attribute(r"latex:\Gamma;x:A\vdash t:B;texclass:ORD", "latex"),
            Some(r"\Gamma;x:A\vdash t:B")
        );
    }

    /// What the list step of `removeByContentPattern` counts as a formula: raw TeX between delimiters (dollars only
    /// with a command or a script in them), a math element of any form `convert_mathml` reads, an image the image
    /// step reads.
    #[test]
    fn holds_formula_reads_raw_tex_math_elements_and_formula_images() {
        let holds = |html: &str, formula_images: bool| {
            let doc = parse(&format!("<body><ul><li>{html}</li></ul></body>"));
            holds_formula(&doc.select("li").nodes()[0], formula_images)
        };
        for html in [
            r"\(7x\equiv 8\) (mod \(15\))",
            r"\[x\]",
            r"$x_1$",
            r"$$\int f$$",
            r#"<math><mi>x</mi></math>"#,
            r#"<span class="katex">x</span>"#,
            r#"<script type="math/tex">x</script>"#,
            r#"<span class="katex-eq" data-katex-display="false">a^2+b^2=c^2</span>"#,
            r#"<svg class="mathjax"><title>x^2</title></svg>"#,
            r#"<span class="ql-formula" data-value="e^{i\pi}"></span>"#,
            r#"<svg><g data-mml-node="math"><g data-mml-node="mi"></g></g></svg>"#,
            r#"<img src="../mimetex/?\rho_A(x,y)" alt="\rho_A(x,y)">"#,
        ] {
            assert!(holds(html, false), "{html}");
        }
        let quicklatex = r#"<img src="/ql-cache/quicklatex.com-1f2e_l3.png" alt="B">"#;
        assert!(!holds(quicklatex, false));
        assert!(holds(quicklatex, true));
        for html in [
            "$5 and $10",
            "Posted by Ann",
            r#"<img src="/cat.jpg" alt="a cat">"#,
        ] {
            assert!(!holds(html, true), "{html}");
        }
    }
}
