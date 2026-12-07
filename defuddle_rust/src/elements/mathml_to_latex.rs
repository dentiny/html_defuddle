//! Port of the `mathml-to-latex` npm package (v1.8.0), the MathML -> LaTeX converter that
//! defuddle's `math.full.ts` calls when a page ships bare MathML and no TeX annotation.
//!
//! MathJax's assistive MathML is the common case: the `<math>` is there, the original TeX is
//! not, and without this module `data-latex` comes out empty. Since the pipeline emits
//! `data-latex` into the corpus as `$...$`, an empty one is a lost formula rather than a
//! cosmetic diff -- which is also why this is a transcription rather than a reimplementation.
//! Emitting *different* correct LaTeX would be as bad as emitting none, so the library's
//! spacing, bracing and outright oddities are reproduced as they are, including:
//!
//! * `<ms>` has no converter and renders as the empty string;
//! * `bevelled="bevelled"` is *not* bevelled, because the parser adapter maps an attribute
//!   whose value equals its name to the empty string;
//! * `<mspace width="1em"/>` alone in a `<math>` yields `""`, the single space having been
//!   eaten by the final trim.
//!
//! The one place this file may not guess is the operator table: those ~3,000 pairs are
//! generated into [`tables`] straight from the package (see `tools/gen_mathml_tables.mjs`).
//!
//! ## Deviations from the library, and why
//!
//! Every deviation below is one the differential harness still reports against the installed
//! package; each is a property of the parser underneath, not of a converter.
//!
//! * **Parser.** The library parses with `@xmldom/xmldom`; this uses `dom_query`, the crate's
//!   existing html5ever tree. On the path that matters the input *is* an html5ever
//!   serialization (`math::MathData::mathml`), so it round-trips. Three xmldom behaviours had
//!   to be restored by hand, all in [`hide_non_xml_entities`] and [`mathml_to_latex`]: HTML
//!   named entities XML does not define (`&nbsp;` is six literal characters to xmldom),
//!   HTML's Windows-1252 remapping of numeric references in 0x80-0x9F, and XML's line-end
//!   normalization of a literal U+0085. One gap remains: markup with *several* root elements
//!   (`<math>x</math><math>y</math>`) is not well-formed XML, so the library's parse fails and
//!   it returns nothing where this converts both. Defuddle passes one element's serialization,
//!   so the case does not arise there.
//! * **Case.** XML tag and attribute names are case-sensitive and HTML's are folded, so
//!   `<MFRAC>` is an unknown element to the library and an `mfrac` here, and
//!   `bevelled="BEVELLED"` is the empty string to the library and a truthy value here. An HTML
//!   parser produced the input on every path that reaches this module, so the names arrive
//!   folded already and the difference has nothing to bite on.
//! * **Leniency.** html5ever recovers from malformed markup -- unquoted attribute values,
//!   duplicate attributes, unbound namespace prefixes, unclosed tags -- that xmldom rejects
//!   outright or sends through the library's `ErrorHandler` re-parse, so that class is not
//!   ported. It mostly recovers formulas the library drops; where the library's re-parse
//!   *succeeds* by deleting the offending attribute (`<mi mathvariant=bold>`), it drops the
//!   attribute and this keeps it.
//! * **Recursion with a depth cap** instead of the library's explicit-stack walk. The cap
//!   ([`MAX_DEPTH`]) is applied once while building the tree, so conversion cannot outrun the
//!   stack afterwards; the library instead made every pass iterative. Past the cap the
//!   remaining nesting is dropped rather than converted, which no real document reaches.
//! * **Wrapper flags as fields.** `TableAnnotator` stamps `innerTable`/`bareTable`/`bareRow`
//!   into the element's attribute map; here they are `bool` fields on [`MathNode`], so a
//!   document that happens to carry an attribute by that name cannot fake one.

use dom_query::{Document, NodeRef};
use regex::Regex;
use std::collections::HashMap;
use std::sync::LazyLock;

use crate::dom::tag_name;
use crate::elements::math::{js_trim, JS_WS_CHARS};

#[path = "mathml_to_latex_tables.rs"]
mod tables;

/// Element nesting the tree builder will follow before it starts dropping children.
///
/// Not a library behaviour: it stands in for the library's explicit-stack walk, which cannot
/// overflow at any depth. Applying it once here bounds every later pass too, since none of them
/// can deepen a tree they did not build past what fence normalization adds (two levels a pair).
///
/// Sized by measurement rather than taste. The worst shape found -- `<mrow><mo>(</mo>`
/// repeated, which pays the fence-normalization surcharge on every level -- overflows an 8 MiB
/// stack somewhere between 800 and 1500 levels in an *unoptimized* build, and survives past
/// 4000 optimized. 512 therefore clears the debug figure with room to spare and the release one
/// by an order of magnitude, while covering nesting no real document approaches: the deepest
/// `<math>` in the fixture corpus is 15 elements.
const MAX_DEPTH: usize = 512;

/// The LaTeX accent commands that wrap their argument directly, so `<munder>`/`<mover>` apply
/// them as `\hat{x}` rather than `\overset{\hat}{x}`.
const LATEX_ACCENTS: [&str; 4] = ["\\hat", "\\bar", "\\underbrace", "\\overbrace"];

/// The glyphs MathML uses for a double-bar (norm) fence.
const DOUBLE_BAR_FENCES: [&str; 3] = ["||", "\u{2016}", "\u{2225}"];

const OPENERS: [&str; 3] = ["(", "[", "{"];
const CLOSERS: [&str; 3] = [")", "]", "}"];

/// Script elements whose base can hide the closing bar of a norm; see [`script_base_closer`].
const SCRIPT_ELEMENTS: [&str; 3] = ["msub", "msup", "msubsup"];

/// Length units LaTeX can consume directly inside a `\genfrac` thickness slot.
const TEX_LENGTH_UNITS: [&str; 10] = ["pt", "pc", "in", "cm", "mm", "em", "ex", "bp", "dd", "cc"];

/// Approximation of the default fraction rule thickness, which MathML leaves unspecified.
const DEFAULT_RULE_THICKNESS_PT: f64 = 0.4;

/// Points per CSS pixel at 96dpi (1px = 1/96in, 1pt = 1/72in).
const PT_PER_PX: f64 = 0.75;

/// A child-count mismatch, the library's `InvalidNumberOfChildrenError`.
///
/// The library throws it out of the whole conversion rather than degrading the one element, and
/// defuddle catches it around the entire call -- so a single malformed `<mfrac>` costs the
/// formula. Reproduced: the error propagates to [`mathml_to_latex`], which returns `None`.
#[derive(Debug)]
struct ConvertError;

type Converted = Result<String, ConvertError>;

// --- the element tree -------------------------------------------------------

/// The library's internal `MathMLElement`: a DOM element flattened to name, attributes, text and
/// element children, detached from the document so the normalization passes can rewrite it.
#[derive(Debug, Clone)]
struct MathNode {
    name: String,
    attrs: Vec<(String, String)>,
    /// `textContent`, but only for an element with no element children -- otherwise empty,
    /// exactly as `ElementsToMathMLAdapter` builds it.
    value: String,
    children: Vec<MathNode>,
    /// `mtable` nested inside another `mtable`.
    inner_table: bool,
    /// `mtable` that no other converter wraps in an environment.
    bare_table: bool,
    /// `mtr` with no `mtable` ancestor.
    bare_row: bool,
}

impl MathNode {
    fn new(name: &str, children: Vec<MathNode>) -> Self {
        MathNode {
            name: name.to_string(),
            attrs: Vec::new(),
            value: String::new(),
            children,
            inner_table: false,
            bare_table: false,
            bare_row: false,
        }
    }

    /// `element.attributes[name]`, which is `undefined` for an absent attribute and `''` for a
    /// present but empty one -- a distinction `<mfenced separators="">` depends on.
    fn attr(&self, name: &str) -> Option<&str> {
        self.attrs
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.as_str())
    }

    /// `!!element.attributes[name]`: present *and* non-empty.
    fn attr_truthy(&self, name: &str) -> bool {
        self.attr(name).is_some_and(|v| !v.is_empty())
    }

    /// `element.attributes[name] || fallback`.
    fn attr_or<'a>(&'a self, name: &str, fallback: &'a str) -> &'a str {
        match self.attr(name) {
            Some(v) if !v.is_empty() => v,
            _ => fallback,
        }
    }

    fn child(&self, i: usize) -> Option<&MathNode> {
        self.children.get(i)
    }
}

/// Build the library's element tree from a parsed `<math>` element.
///
/// `value` is the element's text only when it has no element children, and the children are the
/// element children alone -- text between elements is dropped, as in the library's adapter.
fn build_tree(el: &NodeRef<'_>, depth: usize) -> MathNode {
    // A comment counts as a non-text child node for the library (`nodeName !== '#text'`), so it
    // blanks the value just as an element would, and is then skipped as a child.
    let child_nodes = el.children();
    let has_element_child = child_nodes.iter().any(|c| !c.is_text());

    let mut node = MathNode::new(strip_mml_prefix(&tag_name(el)), Vec::new());
    node.attrs = el
        .attrs()
        .into_iter()
        .map(|a| {
            let name = strip_mml_prefix(a.name.local.as_ref()).to_string();
            let value = a.value.to_string();
            // `nodeValue === nodeName ? '' : nodeValue`. This is what makes
            // `bevelled="bevelled"` a *non*-bevelled fraction.
            let value = if value == name { String::new() } else { value };
            (name, value)
        })
        .collect();

    if has_element_child {
        if depth < MAX_DEPTH {
            node.children = child_nodes
                .iter()
                .filter(|c| c.is_element())
                .map(|c| build_tree(c, depth + 1))
                .collect();
        }
    } else {
        node.value = el.text().to_string();
    }
    node
}

fn strip_mml_prefix(name: &str) -> &str {
    name.strip_prefix("mml:").unwrap_or(name)
}

// --- string helpers ---------------------------------------------------------

/// `str.replace(/\s+/g, ' ')`, on JavaScript's whitespace set rather than Rust's.
///
/// The two sets differ in both directions -- JS counts U+FEFF and Rust does not, Rust counts
/// U+0085 and JS does not -- so `str::split_whitespace` would quietly disagree on real pages.
fn normalize_white_spaces(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_ws = false;
    for c in s.chars() {
        if JS_WS_CHARS.contains(&c) {
            if !in_ws {
                out.push(' ');
                in_ws = true;
            }
        } else {
            out.push(c);
            in_ws = false;
        }
    }
    out
}

/// `String.prototype.length`, i.e. UTF-16 code units -- what the library's one-character tests
/// measure. An astral glyph is two units there and would be one `char` here.
fn utf16_len(s: &str) -> usize {
    s.chars().map(char::len_utf16).sum()
}

fn lookup(table: &'static [(&'static str, &'static str)], key: &str) -> Option<&'static str> {
    table
        .binary_search_by(|(k, _)| (*k).cmp(key))
        .ok()
        .map(|i| table[i].1)
}

/// `HashUTF8ToLtXConverter.convert`.
///
/// The alphanumeric guard is `char.match(/[a-z0-9]/i)` on the *whole* string, not a single
/// character: any ASCII alphanumeric anywhere short-circuits the lookup.
fn utf8_to_latex(s: &str) -> String {
    if s.chars().any(|c| c.is_ascii_alphanumeric()) {
        return s.to_string();
    }
    lookup(tables::UTF8_TO_LATEX, s)
        .map(str::to_string)
        .unwrap_or_else(|| s.to_string())
}

/// `Character.apply`: the `<mi>` resolution order.
fn character_apply(value: &str) -> String {
    // `??`, not `||`: a table entry mapped to the empty string (the invisible operators
    // U+2061-U+2064) is a hit, not a miss.
    lookup(tables::SYMBOLS_BY_CHAR, value)
        .or_else(|| lookup(tables::SYMBOLS_BY_GLYPH, value))
        .or_else(|| lookup(tables::NUMBER_BY_GLYPH, value))
        .map(str::to_string)
        .unwrap_or_else(|| utf8_to_latex(value))
}

/// `Operator.operate`: the `<mo>` resolution order.
fn operator_operate(value: &str) -> String {
    lookup(tables::OPERATORS_BY_CHAR, value)
        .or_else(|| lookup(tables::OPERATORS_BY_GLYPH, value))
        .or_else(|| lookup(tables::NUMBER_BY_GLYPH, value))
        .map(str::to_string)
        .unwrap_or_else(|| utf8_to_latex(value))
}

/// `ParenthesisWrapper.wrapIfMoreThanOneChar`.
fn wrap_if_more_than_one_char(s: &str) -> String {
    if utf16_len(s) <= 1 {
        s.to_string()
    } else {
        format!("\\left({s}\\right)")
    }
}

/// `GenericWrapper`: `\left`/`\right` around a fence pair, translating the delimiters LaTeX
/// cannot take verbatim (braces need escaping, the double-bar family is `\|`).
fn generic_wrap(open: &str, close: &str, content: &str) -> String {
    format!(
        "\\left{}{content}\\right{}",
        latex_delimiter(open),
        latex_delimiter(close)
    )
}

fn latex_delimiter(delimiter: &str) -> &str {
    match delimiter {
        "{" => "\\{",
        "}" => "\\}",
        d if DOUBLE_BAR_FENCES.contains(&d) => "\\|",
        d => d,
    }
}

/// `JoinWithManySeparators.join`.
///
/// The gap separators are indexed, with the *last* separator reused both past the end of the
/// list and -- because the library's guard is a falsiness test -- wherever a separator is the
/// empty string.
fn join_with_many_separators(items: &[String], separators: &[String], default: &str) -> String {
    let owned_default;
    let effective: &[String] = if !separators.is_empty() {
        separators
    } else {
        owned_default = [default.to_string()];
        &owned_default
    };
    let mut out = String::new();
    for (i, item) in items.iter().enumerate() {
        out.push_str(item);
        if i == items.len() - 1 {
            continue;
        }
        let sep = match effective.get(i) {
            Some(s) if !s.is_empty() => s,
            _ => effective.last().map(String::as_str).unwrap_or(""),
        };
        out.push_str(sep);
    }
    out
}

// --- <mfrac> line thickness -------------------------------------------------

/// `formatPoints`: round to four decimals, then format as JavaScript would.
///
/// `Math.round` is floor(x + 0.5), which is not `f64::round` (half away from zero) for negative
/// halves; Rust's `Display` for `f64` is the same shortest-round-trip repr JS uses over the
/// range a rule thickness can occupy.
fn format_points(value_pt: f64) -> String {
    let rounded = (value_pt * 10000.0 + 0.5).floor() / 10000.0;
    format!("{rounded}pt")
}

/// `LineThickness.toLaTeX`: the `\genfrac` bar thickness, or `None` to keep a plain `\frac`.
fn line_thickness_to_latex(raw: Option<&str>) -> Option<String> {
    let raw = raw.filter(|r| !r.is_empty())?;
    let value = js_trim(raw).to_lowercase();

    match value.as_str() {
        // `medium` is the default bar; `thin`/`thick` are renderer-defined, so approximated.
        "medium" => return None,
        "thin" => return Some(format_points(DEFAULT_RULE_THICKNESS_PT * 0.5)),
        "thick" => return Some(format_points(DEFAULT_RULE_THICKNESS_PT * 2.0)),
        _ => {}
    }

    let (number, unit) = split_length(&value)?;
    let amount: f64 = number.parse().ok()?;
    if amount == 0.0 {
        return Some("0pt".to_string());
    }
    if unit.is_empty() {
        // A bare number is a multiplier of the default rule thickness.
        return if amount == 1.0 {
            None
        } else {
            Some(format_points(amount * DEFAULT_RULE_THICKNESS_PT))
        };
    }
    if unit == "px" {
        return Some(format_points(amount * PT_PER_PX));
    }
    if unit == "%" {
        return Some(format_points((amount / 100.0) * DEFAULT_RULE_THICKNESS_PT));
    }
    if TEX_LENGTH_UNITS.contains(&unit) {
        return Some(format!("{amount}{unit}"));
    }
    None
}

/// `/^(-?\d*\.?\d+)\s*([a-z%]*)$/` against an already lowercased, trimmed value.
///
/// Hand-rolled rather than a `Regex`: the crate builds its regexes in `LazyLock` statics and one
/// more of those for a pattern this small is not worth the static.
fn split_length(value: &str) -> Option<(&str, &str)> {
    let bytes = value.as_bytes();
    let mut i = 0;
    if bytes.first() == Some(&b'-') {
        i = 1;
    }
    let digits_start = i;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i < bytes.len() && bytes[i] == b'.' {
        i += 1;
        let frac_start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        // `\d*\.?\d+` needs at least one digit after a dot, since the dot consumed the `\d*`.
        if i == frac_start {
            return None;
        }
    } else if i == digits_start {
        return None;
    }
    let number = &value[..i];
    let rest = &value[i..];
    // `\s*` is JavaScript's whitespace class, which is not `char::is_whitespace`; a
    // non-breaking space between the number and its unit really does match there.
    let unit = rest.trim_start_matches(|c| JS_WS_CHARS.contains(&c));
    if !unit.bytes().all(|b| b.is_ascii_lowercase() || b == b'%') {
        return None;
    }
    Some((number, unit))
}

// --- normalization passes ---------------------------------------------------

/// `FenceNormalizer`: rewrite sibling fence operators into `<mfenced>` elements, in place.
///
/// Converted in isolation a lone `<mo>(</mo>` becomes the self-balanced `\left(\right.`, which
/// litters the output with `\right.`/`\left.` fillers. Pairing the siblings first lets the
/// existing `<mfenced>` converter emit one stretchy `\left( ... \right)`, and lets a
/// parenthesized `<mtable>` become a `pmatrix`.
fn normalize_fences(node: &mut MathNode) {
    if node.children.is_empty() {
        return;
    }
    let children = std::mem::take(&mut node.children);
    node.children = pair_fences(children);
    for child in &mut node.children {
        normalize_fences(child);
    }
}

/// One open fence and everything collected after it, until its closer arrives.
struct Frame {
    opener: MathNode,
    content: Vec<MathNode>,
}

/// `FencePairing.pair`: a single left-to-right pass over one list of siblings.
fn pair_fences(children: Vec<MathNode>) -> Vec<MathNode> {
    let mut root: Vec<MathNode> = Vec::new();
    let mut frames: Vec<Frame> = Vec::new();

    for child in children {
        let top = frames.last();
        // The depth bound belongs here and not only in `build_tree`, because this is where
        // breadth becomes depth: n sibling `<mo>(</mo>` pairs produce an n-deep tree from an
        // input whose own nesting is ~2, so `build_tree`'s cap never sees them. The later
        // passes recurse over what this builds, and 20,000 flat pairs overflowed the stack --
        // a SIGSEGV that aborts the process, from 392 KB of HTML. Past the cap the opener is
        // kept as an ordinary child, which is what an unpaired fence already becomes.
        if opens_frame(&child, top) && frames.len() < MAX_DEPTH {
            frames.push(Frame {
                opener: child,
                content: Vec::new(),
            });
            continue;
        }
        if closes_frame(&child, top) {
            let frame = frames.pop().expect("closes_frame implies an open frame");
            let fence = make_fence(&frame.opener, &child, frame.content);
            current(&mut frames, &mut root).push(fence);
            continue;
        }
        if let Some(bar) = script_base_closer(&child, top) {
            let frame = frames
                .pop()
                .expect("script_base_closer implies an open frame");
            let fence = make_fence_from_values(&frame.opener, &bar, frame.content);
            let mut child = child;
            child.children[0] = fence;
            current(&mut frames, &mut root).push(child);
            continue;
        }
        current(&mut frames, &mut root).push(child);
    }

    // An opener that never matched spills back in source order, staying a plain self-balanced
    // delimiter. (The library short-circuits to the original list when nothing paired; spilling
    // reproduces that list exactly, so the special case is not needed here.)
    for frame in frames {
        root.push(frame.opener);
        root.extend(frame.content);
    }
    root
}

fn current<'a>(frames: &'a mut [Frame], root: &'a mut Vec<MathNode>) -> &'a mut Vec<MathNode> {
    match frames.last_mut() {
        Some(frame) => &mut frame.content,
        None => root,
    }
}

fn make_fence(opener: &MathNode, closer: &MathNode, content: Vec<MathNode>) -> MathNode {
    make_fence_from_values(opener, &closer.value, content)
}

fn make_fence_from_values(opener: &MathNode, closer: &str, content: Vec<MathNode>) -> MathNode {
    // A lone child is passed straight through so a wrapped `<mtable>` still reaches the matrix
    // branch of the `<mfenced>` converter; several children get an `<mrow>` so `<mfenced>` does
    // not insert separators between them.
    let inner = if content.len() == 1 {
        content.into_iter().next().expect("len checked")
    } else {
        MathNode::new("mrow", content)
    };
    let mut fence = MathNode::new("mfenced", vec![inner]);
    fence.attrs = vec![
        ("open".to_string(), js_trim(&opener.value).to_string()),
        ("close".to_string(), js_trim(closer).to_string()),
    ];
    fence
}

fn is_mo_in(node: &MathNode, set: &[&str]) -> bool {
    node.name == "mo" && set.contains(&js_trim(&node.value))
}

fn is_bar(node: &MathNode) -> bool {
    node.name == "mo" && {
        let v = js_trim(&node.value);
        v == "|" || DOUBLE_BAR_FENCES.contains(&v)
    }
}

/// A bar that closes `top`, i.e. `top` is a bar frame opened by the same glyph.
fn closes_bar(child: &MathNode, top: Option<&Frame>) -> bool {
    let Some(top) = top else { return false };
    is_bar(child) && is_bar(&top.opener) && js_trim(&top.opener.value) == js_trim(&child.value)
}

fn opens_frame(child: &MathNode, top: Option<&Frame>) -> bool {
    is_mo_in(child, &OPENERS) || (is_bar(child) && !closes_bar(child, top))
}

fn closes_frame(child: &MathNode, top: Option<&Frame>) -> bool {
    let Some(top) = top else { return false };
    (is_mo_in(child, &CLOSERS) && is_mo_in(&top.opener, &OPENERS)) || closes_bar(child, Some(top))
}

/// The closing bar of a scripted norm, the shape editors emit for `‖P‖_F^2`: a script element
/// whose base holds only the bar matching the open bar frame. Without this the closer is
/// invisible to the sibling pass and the opener would fence the wrong span.
fn script_base_closer(child: &MathNode, top: Option<&Frame>) -> Option<String> {
    let top = top?;
    if !is_bar(&top.opener) {
        return None;
    }
    if !SCRIPT_ELEMENTS.contains(&child.name.as_str()) || child.children.is_empty() {
        return None;
    }
    let base = child.child(0)?;
    let bar = if base.name == "mrow" && base.children.len() == 1 {
        base.child(0)?
    } else {
        base
    };
    if bar.name != "mo" || js_trim(&bar.value) != js_trim(&top.opener.value) {
        return None;
    }
    Some(bar.value.clone())
}

/// `LinearSystemPattern`: an `<mrow>` holding `<mo>{</mo>` and an `<mtable>`, optionally closed
/// by an empty `<mo>`. The `<mrow>` converter renders it as a `cases` environment, so the inner
/// table must not pick up an environment of its own.
fn is_linear_system(node: &MathNode) -> bool {
    if node.name != "mrow" {
        return false;
    }
    if node.children.len() != 2 && node.children.len() != 3 {
        return false;
    }
    let opens = node.child(0).is_some_and(|c| is_mo_in(c, &["{"]));
    let table = node.child(1).is_some_and(|c| c.name == "mtable");
    let closes = match node.child(2) {
        None => true,
        Some(c) => c.name == "mo" && js_trim(&c.value).is_empty(),
    };
    opens && table && closes
}

/// `TableAnnotator`: flag the tables and rows whose converters must supply their own
/// environment, so `&`/`\\` alignment markers never escape one.
fn annotate_tables(node: &mut MathNode, inside_mtable: bool, wrapped: bool) {
    if node.name == "mtable" {
        if inside_mtable {
            node.inner_table = true;
        } else if !wrapped {
            node.bare_table = true;
        }
    }
    if node.name == "mtr" && !inside_mtable {
        node.bare_row = true;
    }

    let child_inside = inside_mtable || node.name == "mtable";
    let child_wrapped = wrapped || node.name == "mfenced";
    let linear_system_table = if is_linear_system(node) {
        Some(1)
    } else {
        None
    };
    for (i, child) in node.children.iter_mut().enumerate() {
        annotate_tables(
            child,
            child_inside,
            child_wrapped || linear_system_table == Some(i),
        );
    }
}

// --- converters -------------------------------------------------------------

/// Every element's conversion, computed once and read back wherever a converter reaches past
/// its own children.
///
/// The library memoizes its post-order walk; reproducing that is not an optimization here, it is
/// load-bearing. [`convert_mrow`]'s `cases` branch converts its `<mtable>`'s rows, and
/// [`convert_node`] has already converted that same `<mtable>` as one of its children -- so
/// without a memo the subtree below every linear system is converted twice, and the work doubles
/// at each nesting level. Measured on nested `\begin{cases}`: 4.7 KB of MathML took 49s before
/// this and ~10ms after, against the real library's 1ms. [`MAX_DEPTH`] is no defence, because
/// the cost is exponential in a depth far below the cap.
///
/// Keyed by node address. That is sound because the tree is built in full before conversion
/// starts and is borrowed immutably throughout: nothing is inserted, removed or moved while
/// these keys are live, so no address can be reused for a different node.
type Memo = HashMap<*const MathNode, String>;

fn convert_children(node: &MathNode, memo: &mut Memo) -> Result<Vec<String>, ConvertError> {
    node.children
        .iter()
        .map(|child| convert_node(child, memo))
        .collect()
}

/// `MathMLElementToLatexConverterAdapter`: dispatch on the tag name, with the generic
/// children-joining wrapper for everything unregistered (`mstyle`, `mtd`, `semantics`, `ms`...).
fn convert_node(node: &MathNode, memo: &mut Memo) -> Converted {
    let key: *const MathNode = node;
    if let Some(done) = memo.get(&key) {
        return Ok(done.clone());
    }
    // Every element is converted, even one whose parent then discards the result (`<mphantom>`,
    // a non-toggle `<maction>`): the library memoizes a post-order walk over the whole tree, so
    // a malformed descendant costs the formula wherever it hides. Converting the children up
    // front, unconditionally, is what reproduces that.
    let kids = convert_children(node, memo)?;
    let converted = match node.name.as_str() {
        "math" => Ok(normalize_white_spaces(&kids.join(" "))),
        "mi" => Ok(convert_mi(&node.value, node.attr("mathvariant"))),
        "mo" => Ok(operator_operate(js_trim(&normalize_white_spaces(
            &node.value,
        )))),
        "mn" => Ok(convert_mn(&node.value)),
        "msqrt" => Ok(format!("\\sqrt{{{}}}", kids.join(" "))),
        "mfenced" => Ok(convert_mfenced(node, &kids)),
        "mfrac" => convert_mfrac(node, &kids),
        "mroot" => convert_mroot(&kids),
        "maction" => Ok(convert_maction(node, &kids)),
        "menclose" => Ok(convert_menclose(node, &kids)),
        "merror" => Ok(format!("\\color{{red}}{{{}}}", kids.join(" "))),
        "mphantom" => Ok(String::new()),
        "msup" => convert_script(node, &kids, ScriptKind::Sup),
        "msub" => convert_script(node, &kids, ScriptKind::Sub),
        "msubsup" => convert_script(node, &kids, ScriptKind::SubSup),
        "mmultiscripts" => convert_mmultiscripts(node, &kids),
        "mtext" => Ok(convert_mtext(node)),
        "munderover" => convert_munderover(&kids),
        "mtable" => Ok(convert_mtable(node, &kids)),
        "mtr" => Ok(convert_mtr(node, &kids)),
        "mover" | "munder" => convert_under_over(node, &kids),
        "mrow" => convert_mrow(node, &kids, memo),
        "mspace" => Ok(convert_mspace(node)),
        "mpadded" => Ok(kids.join(" ")),
        "void" => Ok(String::new()),
        _ => Ok(kids.join(" ")),
    }?;
    memo.insert(key, converted.clone());
    Ok(converted)
}

/// `MI.convert`. Also reused verbatim for the individual symbols `<mtext>` splits out.
fn convert_mi(value: &str, mathvariant: Option<&str>) -> String {
    let normalized = normalize_white_spaces(value);
    // A value that normalizes to exactly one space is a deliberate space, not padding.
    if normalized == " " {
        return character_apply(" ");
    }
    let converted = character_apply(js_trim(&normalized));
    let parsed = utf8_to_latex(&converted);
    if parsed != converted {
        return parsed;
    }
    wrap_in_math_variant(&converted, mathvariant)
}

fn wrap_in_math_variant(value: &str, math_variant: Option<&str>) -> String {
    match math_variant.unwrap_or("") {
        "bold" => format!("\\mathbf{{{value}}}"),
        "italic" => format!("\\mathit{{{value}}}"),
        "bold-italic" => format!("\\mathbf{{\\mathit{{{value}}}}}"),
        "double-struck" => format!("\\mathbb{{{value}}}"),
        "bold-fraktur" => format!("\\mathbf{{\\mathfrak{{{value}}}}}"),
        "script" => format!("\\mathcal{{{value}}}"),
        "bold-script" => format!("\\mathbf{{\\mathcal{{{value}}}}}"),
        "fraktur" => format!("\\mathfrak{{{value}}}"),
        "sans-serif" => format!("\\mathsf{{{value}}}"),
        "bold-sans-serif" => format!("\\mathbf{{\\mathsf{{{value}}}}}"),
        "sans-serif-italic" => format!("\\mathsf{{\\mathit{{{value}}}}}"),
        "sans-serif-bold-italic" => format!("\\mathbf{{\\mathsf{{\\mathit{{{value}}}}}}}"),
        "monospace" => format!("\\mathtt{{{value}}}"),
        _ => value.to_string(),
    }
}

fn convert_mn(value: &str) -> String {
    let normalized = js_trim(&normalize_white_spaces(value)).to_string();
    // `convertedValue || normalizedValue`: a mapping to the empty string is treated as a miss.
    match lookup(tables::NUMBER_BY_GLYPH, &normalized) {
        Some(v) if !v.is_empty() => v.to_string(),
        _ => normalized,
    }
}

fn convert_mfenced(node: &MathNode, kids: &[String]) -> String {
    let open = node.attr_or("open", "");
    let close = node.attr_or("close", "");

    if node.children.iter().any(has_mtable_descendant_or_self) {
        return matrix_apply(open, close, kids);
    }

    let separators_attr = node.attr("separators");
    let separators: Vec<String> = match separators_attr {
        Some(s) if !s.is_empty() => s.chars().map(|c| c.to_string()).collect(),
        _ => Vec::new(),
    };
    // The comma default applies only when the attribute is absent entirely; an explicit
    // `separators=""` means "no separator".
    let default = if separators_attr.is_none() { "," } else { "" };

    let vector_open = if open.is_empty() { "(" } else { open };
    let vector_close = if close.is_empty() { ")" } else { close };
    generic_wrap(
        vector_open,
        vector_close,
        &join_with_many_separators(kids, &separators, default),
    )
}

fn has_mtable_descendant_or_self(node: &MathNode) -> bool {
    node.name == "mtable" || node.children.iter().any(has_mtable_descendant_or_self)
}

/// `Matrix.apply`: pick the environment from the fence pair, and wrap the generic `matrix` in
/// the fences it could not express.
fn matrix_apply(open: &str, close: &str, contents: &[String]) -> String {
    let command = if open == "(" && close == ")" {
        "pmatrix"
    } else if open == "[" && close == "]" {
        "bmatrix"
    } else if open == "{" && close == "}" {
        "Bmatrix"
    } else if open == "|" && close == "|" {
        "vmatrix"
    } else if open == close && DOUBLE_BAR_FENCES.contains(&open) {
        "Vmatrix"
    } else if open != close {
        "matrix"
    } else {
        "bmatrix"
    };
    let matrix = format!(
        "\\begin{{{command}}}\n{}\n\\end{{{command}}}",
        contents.concat()
    );
    if command == "matrix" {
        generic_wrap(open, close, &matrix)
    } else {
        matrix
    }
}

fn convert_mfrac(node: &MathNode, kids: &[String]) -> Converted {
    let [num, den] = kids else {
        return Err(ConvertError);
    };

    if node.attr_truthy("bevelled") {
        return Ok(format!(
            "{}/{}",
            wrap_if_more_than_one_char(num),
            wrap_if_more_than_one_char(den)
        ));
    }
    match line_thickness_to_latex(node.attr("linethickness")) {
        Some(thickness) => Ok(format!(
            "\\genfrac{{}}{{}}{{{thickness}}}{{}}{{{num}}}{{{den}}}"
        )),
        None => Ok(format!("\\frac{{{num}}}{{{den}}}")),
    }
}

fn convert_mroot(kids: &[String]) -> Converted {
    let [content, index] = kids else {
        return Err(ConvertError);
    };
    Ok(format!("\\sqrt[{index}]{{{content}}}"))
}

fn convert_maction(node: &MathNode, kids: &[String]) -> String {
    let actiontype = node.attr("actiontype").unwrap_or("");
    if actiontype == "toggle" || actiontype.is_empty() {
        return kids.join(" \\Longrightarrow ");
    }
    // `children[0]` on an empty list is `undefined`, which the adapter turns into the void
    // element and its empty-string converter.
    kids.first().cloned().unwrap_or_default()
}

fn convert_menclose(node: &MathNode, kids: &[String]) -> String {
    let children = kids.join(" ");
    let notation = node.attr_or("notation", "longdiv");
    match notation {
        "actuarial" => format!("\\overline{{\\left.{children}\\right|}}"),
        "radical" => format!("\\sqrt{{{children}}}"),
        "box" | "roundedbox" | "circle" => format!("\\boxed{{{children}}}"),
        "left" => format!("\\left|{children}"),
        "right" => format!("{children}\\right|"),
        "top" => format!("\\overline{{{children}}}"),
        "bottom" => format!("\\underline{{{children}}}"),
        "updiagonalstrike" => format!("\\cancel{{{children}}}"),
        "downdiagonalstrike" => format!("\\bcancel{{{children}}}"),
        "updiagonalarrow" => format!("\\cancelto{{}}{{{children}}}"),
        "verticalstrike" | "horizontalstrike" => format!("\\hcancel{{{children}}}"),
        "madruwb" => format!("\\underline{{{children}\\right|}}"),
        "phasorangle" => format!("{{\\angle \\underline{{{children}}}}}"),
        _ => format!("\\overline{{\\left.\\right){children}}}"),
    }
}

enum ScriptKind {
    Sub,
    Sup,
    SubSup,
}

/// `MSub`/`MSup`/`MSubsup`, which differ only in arity and in the markers they emit.
fn convert_script(node: &MathNode, kids: &[String], kind: ScriptKind) -> Converted {
    let expected = match kind {
        ScriptKind::SubSup => 3,
        _ => 2,
    };
    if kids.len() != expected {
        return Err(ConvertError);
    }
    let base = script_base(&node.children[0], &kids[0]);
    let first = &kids[1];
    Ok(match kind {
        ScriptKind::Sub => format!("{base}_{{{first}}}"),
        ScriptKind::Sup => format!("{base}^{{{first}}}"),
        ScriptKind::SubSup => {
            let second = &kids[2];
            format!("{base}_{{{first}}}^{{{second}}}")
        }
    })
}

/// The base is parenthesized only when it *groups* more than one child -- a single-child
/// `<mrow>` stays bare however long its LaTeX is.
fn script_base(base: &MathNode, latex: &str) -> String {
    if base.children.len() <= 1 {
        latex.to_string()
    } else {
        wrap_if_more_than_one_char(latex)
    }
}

/// `MMultiscripts`: `base (sub sup)* [mprescripts (presub presup)*]`, with the marker accepted
/// at any position.
fn convert_mmultiscripts(node: &MathNode, kids: &[String]) -> Converted {
    if node.children.is_empty() {
        return Err(ConvertError);
    }
    let base = {
        let latex = &kids[0];
        if latex.is_empty() {
            // An empty base still needs an atom for the scripts to attach to.
            "{}".to_string()
        } else if utf16_len(latex) == 1 {
            latex.clone()
        } else {
            format!("{{{latex}}}")
        }
    };

    // `<none/>` placeholders have no LaTeX of their own; a missing trailing script is the same.
    let scripts: Vec<&str> = node.children[1..]
        .iter()
        .zip(&kids[1..])
        .map(|(node, latex)| {
            if node.name == "none" {
                ""
            } else {
                latex.as_str()
            }
        })
        .collect();
    let marker = node.children[1..]
        .iter()
        .position(|c| c.name == "mprescripts");
    let (post, pre): (&[&str], &[&str]) = match marker {
        Some(i) => (&scripts[..i], &scripts[i + 1..]),
        None => (&scripts, &[]),
    };
    Ok(format!(
        "{}{base}{}",
        script_pairs(pre, true),
        script_pairs(post, false)
    ))
}

/// Renders script pairs. Prescript pairs always hang off their own `{}` atom; the first
/// postscript pair attaches to the base and every following pair gets a `{}`, which is what
/// keeps multiple pairs from becoming a LaTeX double-subscript error.
fn script_pairs(scripts: &[&str], is_prescript: bool) -> String {
    let mut latex = String::new();
    let mut attaches_to_base = !is_prescript;
    for pair in scripts.chunks(2) {
        let sub = pair[0];
        let sup = pair.get(1).copied().unwrap_or("");
        let mut rendered = String::new();
        if !sub.is_empty() {
            rendered.push_str(&format!("_{{{sub}}}"));
        }
        if !sup.is_empty() {
            rendered.push_str(&format!("^{{{sup}}}"));
        }
        // A fully empty pair has no LaTeX representation at all.
        if rendered.is_empty() {
            continue;
        }
        if !attaches_to_base {
            latex.push_str("{}");
        }
        latex.push_str(&rendered);
        attaches_to_base = false;
    }
    latex
}

/// `MText`: alphanumeric-and-space runs go through the `mathvariant` text command, every other
/// character is handed to the `<mi>` converter one at a time.
fn convert_mtext(node: &MathNode) -> String {
    let mathvariant = node.attr("mathvariant");
    let mut out = String::new();
    let mut run = String::new();
    for ch in node.value.chars() {
        if ch.is_ascii_alphanumeric() || ch == ' ' {
            run.push(ch);
            continue;
        }
        if !run.is_empty() {
            out.push_str(&text_command(&run, mathvariant));
            run.clear();
        }
        out.push_str(&convert_mi(&ch.to_string(), None));
    }
    if !run.is_empty() {
        out.push_str(&text_command(&run, mathvariant));
    }
    out
}

fn text_command(value: &str, mathvariant: Option<&str>) -> String {
    let commands: &[&str] = match mathvariant.unwrap_or("normal") {
        "bold" => &["\\textbf"],
        "italic" => &["\\textit"],
        "bold-italic" => &["\\textit", "\\textbf"],
        "double-struck" => &["\\mathbb"],
        "monospace" => &["\\mathtt"],
        "bold-fraktur" | "fraktur" => &["\\mathfrak"],
        _ => &["\\text"],
    };
    let mut acc = String::new();
    for (i, command) in commands.iter().enumerate() {
        acc = if i == 0 {
            format!("{command}{{{value}}}")
        } else {
            format!("{command}{{{acc}}}")
        };
    }
    acc
}

fn convert_munderover(kids: &[String]) -> Converted {
    let [base, under, over] = kids else {
        return Err(ConvertError);
    };
    Ok(format!("{base}_{{{under}}}^{{{over}}}"))
}

fn convert_under_over(node: &MathNode, kids: &[String]) -> Converted {
    let [content, accent] = kids else {
        return Err(ConvertError);
    };
    if LATEX_ACCENTS.contains(&accent.as_str()) {
        return Ok(format!("{accent}{{{content}}}"));
    }
    // `munderover` is handled elsewhere, so a name merely *containing* "under" is enough here.
    let command = if node.name.contains("under") {
        "\\underset"
    } else {
        "\\overset"
    };
    Ok(format!("{command}{{{accent}}}{{{content}}}"))
}

fn convert_mtable(node: &MathNode, kids: &[String]) -> String {
    let content = kids.join(" \\\\\n");
    if node.inner_table {
        return format!("\\begin{{matrix}}{content}\\end{{matrix}}");
    }
    if node.bare_table {
        let environment = if is_equation_alignment(node) {
            "aligned"
        } else {
            "matrix"
        };
        return format!("\\begin{{{environment}}}{content}\\end{{{environment}}}");
    }
    content
}

/// The `columnalign` shape that LaTeX-to-MathML emitters produce for `align`: right and left
/// columns mixed. Deliberately reads formatting metadata only, never cell content.
fn is_equation_alignment(table: &MathNode) -> bool {
    let mut has_right = false;
    let mut has_left = false;
    let rows = table.children.iter().filter(|c| c.name == "mtr");
    let cells = rows
        .clone()
        .flat_map(|r| r.children.iter().filter(|c| c.name == "mtd"));
    for element in std::iter::once(table).chain(rows).chain(cells) {
        let Some(value) = element.attr("columnalign").filter(|v| !v.is_empty()) else {
            continue;
        };
        for token in js_trim(value).split(|c| JS_WS_CHARS.contains(&c)) {
            has_right |= token == "right";
            has_left |= token == "left";
        }
    }
    has_right && has_left
}

fn convert_mtr(node: &MathNode, kids: &[String]) -> String {
    let row = kids.join(" & ");
    if node.bare_row {
        return format!("\\begin{{matrix}}{row}\\end{{matrix}}");
    }
    row
}

fn convert_mrow(node: &MathNode, kids: &[String], memo: &mut Memo) -> Converted {
    if is_linear_system(node) {
        // The `cases` rows are the inner table's rows, a level below this element's own
        // children -- the one place a converter reaches past its immediate children. They were
        // all converted already, as descendants of `kids[1]`; the memo is what makes reading
        // them back free instead of doubling the subtree's cost. See [`Memo`].
        let rows = convert_children(&node.children[1], memo)?.join(" \\\\ ");
        return Ok(format!("\\begin{{cases}} {rows} \\end{{cases}}"));
    }
    Ok(kids.join(" "))
}

fn convert_mspace(node: &MathNode) -> String {
    if node.attr("linebreak") == Some("newline") {
        " \\\\ ".to_string()
    } else {
        " ".to_string()
    }
}

// --- public API -------------------------------------------------------------

/// Converts MathML markup to LaTeX, as `MathMLToLaTeX.convert` does.
///
/// Every `<math>` element in `mathml` is converted and the results concatenated, then trimmed --
/// so a document with no `<math>` at all yields `None` rather than an empty string, and a
/// `<math>` the library would throw on (an `<mfrac>` without exactly two children, say) also
/// yields `None`, matching the `try`/`catch` defuddle wraps the call in.
///
/// # Arguments
///
/// * `mathml` - MathML markup, typically `math::MathData::mathml`.
///
/// # Returns
///
/// The LaTeX for the markup, or `None` when it holds no `<math>` or cannot be converted. The
/// string can legitimately be empty (`<mphantom>`, an invisible operator).
pub fn mathml_to_latex(mathml: &str) -> Option<String> {
    // `_removeLineBreaks` then `_removeMsWordPrefixes`, both applied to the whole document --
    // including text content, which is why `<mtext>a\nb</mtext>` converts to `\text{ab}`.
    //
    // U+0085 survives that filter and is then line-end-normalized to U+000A by the XML parser,
    // one step too late to be deleted -- so it ends up a space. Neither html5ever nor JS's `\s`
    // treats it as whitespace, so the substitution has to be made here by hand.
    let cleaned: String = mathml
        .chars()
        .filter(|c| *c != '\n' && *c != '\r')
        .map(|c| if c == '\u{85}' { '\n' } else { c })
        .collect();
    let cleaned = cleaned.replace("mml:", "");
    let cleaned = hide_non_xml_entities(&cleaned);

    let document = Document::from(cleaned.as_str());
    let math_elements = document.select("math");
    let math_elements = math_elements.nodes();
    if math_elements.is_empty() {
        return None;
    }
    let mut out = String::new();
    for el in math_elements {
        // No tree-level line-break strip here: `_removeLineBreaks` ran on the markup above, and
        // running it again after parsing would also eat the newlines an `&#xA;` decodes to --
        // which the library, stripping only the raw string, keeps.
        out.push_str(&convert_math_element(el)?);
    }
    Some(js_trim(&out).to_string())
}

fn convert_math_element(el: &NodeRef<'_>) -> Option<String> {
    let mut tree = build_tree(el, 0);
    normalize_fences(&mut tree);
    annotate_tables(&mut tree, false, false);
    convert_node(&tree, &mut Memo::new()).ok()
}

/// Named character references XML defines; everything else is literal text to an XML parser.
static NON_XML_ENTITY: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"&([A-Za-z][A-Za-z0-9]*);").unwrap());

/// Numeric character references, decimal and hexadecimal.
static NUMERIC_CHAR_REF: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"&#(?:[xX]([0-9A-Fa-f]+)|([0-9]+));").unwrap());

/// Rewrite the two entity forms html5ever reads differently from an XML parser.
///
/// **Named references.** This is not cosmetic. A MathJax `<mtext>` routinely carries `&nbsp;`,
/// which html5ever decodes to U+00A0 (rendering `\textrm{ }`) while xmldom leaves the six
/// characters alone (rendering `\&\text{nbsp};`). Ugly as the second is, it is what upstream
/// writes into `data-latex`, and two fixtures compare against it. Turning `&nbsp;` into
/// `&amp;nbsp;` before parsing makes html5ever produce exactly the text xmldom would.
///
/// **C1 numeric references.** The HTML parsing spec remaps numeric references in 0x80-0x9F to
/// the Windows-1252 character at that byte, so html5ever reads `&#x85;` as U+2026 and the
/// operator table then turns it into `\ldots`; XML has no such rule and xmldom yields U+0085
/// unchanged. Substituting the literal codepoint before parsing puts the remap out of reach.
fn hide_non_xml_entities(xml: &str) -> String {
    let named = NON_XML_ENTITY.replace_all(xml, |caps: &regex::Captures<'_>| match &caps[1] {
        "amp" | "lt" | "gt" | "quot" | "apos" => caps[0].to_string(),
        name => format!("&amp;{name};"),
    });
    NUMERIC_CHAR_REF
        .replace_all(&named, |caps: &regex::Captures<'_>| {
            let value = match (caps.get(1), caps.get(2)) {
                (Some(hex), _) => u32::from_str_radix(hex.as_str(), 16).ok(),
                (_, Some(dec)) => dec.as_str().parse::<u32>().ok(),
                _ => None,
            };
            match value.filter(|v| (0x80..=0x9F).contains(v)) {
                Some(v) => char::from_u32(v).map(String::from).unwrap_or_default(),
                None => caps[0].to_string(),
            }
        })
        .into_owned()
}

#[cfg(test)]
mod tests {
    /// Nested `\begin{cases}` must cost what its size says, not two raisings to its depth.
    ///
    /// `convert_mrow` reaches past its own children to the inner `<mtable>`'s rows, which
    /// [`convert_node`] has already converted as part of `kids`. Without the [`Memo`] the
    /// subtree below every linear system is converted twice and the work doubles per level:
    /// measured at 3.0s for 20 levels, 49s for 24, and over two minutes for 26 -- from a
    /// document of 4.7 KB. The real library is flat at 1ms, so this was a porting regression,
    /// not inherited behaviour.
    ///
    /// The runtime is the assertion. 64 levels is 2^64 conversions unmemoized, so a regression
    /// does not make this test fail, it makes it never finish; the elapsed-time check turns
    /// that into a clean failure instead, with a margin wide enough (a few ms against 60s) that
    /// a loaded CI box cannot trip it.
    /// Flat sibling fences must not become unbounded depth.
    ///
    /// `pair_fences` is where breadth turns into nesting: n sibling `<mo>(</mo>` produce an
    /// n-deep tree, and the passes that walk it recurse. The input's own nesting is ~2, so
    /// `build_tree`'s cap never sees this shape -- 20,000 pairs, 392 KB of HTML, used to
    /// SIGSEGV and abort the process. A depth guard on the document cannot catch it either,
    /// for the same reason: there is no depth in the bytes.
    ///
    /// Reaching the assertion at all is the result. A stack overflow is a SIGSEGV, so a
    /// regression does not fail this test, it kills the test binary -- which cargo reports.
    /// Note the cap bounds the *tree* `pair_fences` builds, not the operator count: an
    /// unpaired `<mo>(` still converts to `\left(` on its own, so all 20,000 appear in the
    /// output and only the nesting is bounded.
    #[test]
    fn flat_sibling_fences_cannot_manufacture_unbounded_depth() {
        let n = 20_000;
        let mathml = format!(
            "<math><mrow>{}<mi>x</mi>{}</mrow></math>",
            "<mo>(</mo>".repeat(n),
            "<mo>)</mo>".repeat(n)
        );
        let latex = super::mathml_to_latex(&mathml).expect("should convert, not overflow");
        assert!(latex.contains("x"), "content lost");
    }

    #[test]
    fn nested_linear_systems_do_not_double_per_level() {
        use std::time::Instant;

        let mut inner = "<mi>x</mi>".to_string();
        for _ in 0..64 {
            inner = format!(
                "<mrow><mo>{{</mo><mtable><mtr><mtd>{inner}</mtd><mtd><mtext>if</mtext></mtd>\
                 </mtr><mtr><mtd><mi>y</mi></mtd><mtd><mtext>else</mtext></mtd></mtr>\
                 </mtable></mrow>"
            );
        }
        let started = Instant::now();
        let latex = super::mathml_to_latex(&format!("<math>{inner}</math>"))
            .expect("64 nested linear systems should convert");
        let elapsed = started.elapsed();

        assert_eq!(latex.matches("\\begin{cases}").count(), 64);
        assert_eq!(latex.matches("\\end{cases}").count(), 64);
        assert!(
            latex.contains("x & \\text{if}"),
            "innermost row lost: {latex:.120}"
        );
        assert!(
            elapsed.as_secs() < 60,
            "took {elapsed:?}; the per-level doubling is back"
        );
    }

    use super::*;

    /// Every expectation here is the literal output of
    /// `MathMLToLaTeX.convert(...)` from the installed package -- see the module docs. A test
    /// that "looks wrong" is the library looking wrong, and that is the point.
    fn check(mathml: &str, expected: &str) {
        assert_eq!(
            mathml_to_latex(mathml).as_deref(),
            Some(expected),
            "input: {mathml}"
        );
    }

    #[test]
    fn tokens_and_operator_macros() {
        check(
            "<math><mi>a</mi><mo>&#x2260;</mo><mn>0</mn></math>",
            "a \\neq 0",
        );
        check("<math><mi>&#x3B1;</mi></math>", "\\alpha");
        check("<math><mo>&#x2211;</mo></math>", "\\sum");
        check("<math><mi>sin</mi></math>", "sin");
        // The invisible operators map to the empty string, which is a hit and not a miss.
        check("<math><mo>&#x2061;</mo></math>", "");
        check("<math><mn>42</mn></math>", "42");
        check("<math><mn>&#xBD;</mn></math>", "\\dfrac{1}{2}");
        check("<math><mi>&#xE1;</mi></math>", "\\acute{a}");
        check("<math><mi> </mi></math>", "\\textrm{ }");
        check("<math><mi></mi></math>", "");
    }

    #[test]
    fn math_variants_wrap_identifiers_and_text() {
        check(
            "<math><mi mathvariant=\"bold\">x</mi></math>",
            "\\mathbf{x}",
        );
        check(
            "<math><mi mathvariant=\"sans-serif-bold-italic\">x</mi></math>",
            "\\mathbf{\\mathsf{\\mathit{x}}}",
        );
        check(
            "<math><mtext mathvariant=\"bold\">hi there</mtext></math>",
            "\\textbf{hi there}",
        );
        // bold-italic nests the two commands, outermost last.
        check(
            "<math><mtext mathvariant=\"bold-italic\">hi</mtext></math>",
            "\\textbf{\\textit{hi}}",
        );
    }

    #[test]
    fn mtext_splits_symbols_out_of_alphanumeric_runs() {
        check(
            "<math><mtext>a b, c</mtext></math>",
            "\\text{a b},\\text{ c}",
        );
        check("<math><mtext>&#x3B1;x</mtext></math>", "\\alpha\\text{x}");
    }

    #[test]
    fn fractions_roots_and_line_thickness() {
        check(
            "<math><mfrac><mn>1</mn><mn>2</mn></mfrac></math>",
            "\\frac{1}{2}",
        );
        check(
            "<math><mroot><mn>8</mn><mn>3</mn></mroot></math>",
            "\\sqrt[3]{8}",
        );
        check(
            "<math><msqrt><mn>2</mn><mo>+</mo><mn>3</mn></msqrt></math>",
            "\\sqrt{2 + 3}",
        );
        check(
            "<math><mfrac bevelled=\"true\"><mn>12</mn><mn>2</mn></mfrac></math>",
            "\\left(12\\right)/2",
        );
        // An attribute whose value equals its name is read as empty, so this is *not* bevelled.
        check(
            "<math><mfrac bevelled=\"bevelled\"><mn>1</mn><mn>2</mn></mfrac></math>",
            "\\frac{1}{2}",
        );
        check(
            "<math><mfrac linethickness=\"0\"><mi>n</mi><mi>k</mi></mfrac></math>",
            "\\genfrac{}{}{0pt}{}{n}{k}",
        );
        check(
            "<math><mfrac linethickness=\"2\"><mi>n</mi><mi>k</mi></mfrac></math>",
            "\\genfrac{}{}{0.8pt}{}{n}{k}",
        );
        check(
            "<math><mfrac linethickness=\"thin\"><mi>n</mi><mi>k</mi></mfrac></math>",
            "\\genfrac{}{}{0.2pt}{}{n}{k}",
        );
        check(
            "<math><mfrac linethickness=\"2.5pt\"><mi>n</mi><mi>k</mi></mfrac></math>",
            "\\genfrac{}{}{2.5pt}{}{n}{k}",
        );
        // `medium`, a bare `1` and an unknown unit all mean the default bar.
        check(
            "<math><mfrac linethickness=\"medium\"><mi>n</mi><mi>k</mi></mfrac></math>",
            "\\frac{n}{k}",
        );
        check(
            "<math><mfrac linethickness=\"1\"><mi>n</mi><mi>k</mi></mfrac></math>",
            "\\frac{n}{k}",
        );
        check(
            "<math><mfrac linethickness=\"3furlong\"><mi>n</mi><mi>k</mi></mfrac></math>",
            "\\frac{n}{k}",
        );
    }

    #[test]
    fn scripts() {
        check("<math><msup><mi>x</mi><mn>2</mn></msup></math>", "x^{2}");
        check("<math><msub><mi>x</mi><mn>1</mn></msub></math>", "x_{1}");
        check(
            "<math><msubsup><mi>x</mi><mn>1</mn><mn>2</mn></msubsup></math>",
            "x_{1}^{2}",
        );
        check(
            "<math><msup><mrow><mi>x</mi><mo>+</mo><mi>y</mi></mrow><mn>2</mn></msup></math>",
            "\\left(x + y\\right)^{2}",
        );
        check(
            "<math><munderover><mo>&#x2211;</mo><mi>i</mi><mi>n</mi></munderover></math>",
            "\\sum_{i}^{n}",
        );
        check(
            "<math><munder><mi>x</mi><mo>+</mo></munder></math>",
            "\\underset{+}{x}",
        );
        check(
            "<math><mover><mi>x</mi><mo>^</mo></mover></math>",
            "\\hat{x}",
        );
    }

    #[test]
    fn multiscripts() {
        check(
            "<math><mmultiscripts><mi>X</mi><mprescripts/><mn>1</mn><mn>2</mn></mmultiscripts></math>",
            "{}_{1}^{2}X",
        );
        check(
            "<math><mmultiscripts><mi>F</mi><mn>1</mn><mn>2</mn><mn>3</mn><mn>4</mn></mmultiscripts></math>",
            "F_{1}^{2}{}_{3}^{4}",
        );
        check(
            "<math><mmultiscripts><mi>X</mi><none/><mn>2</mn></mmultiscripts></math>",
            "X^{2}",
        );
    }

    #[test]
    fn fences_pair_across_siblings() {
        check(
            "<math><mo>(</mo><mi>x</mi><mo>)</mo></math>",
            "\\left(x\\right)",
        );
        check(
            "<math><mrow><mo>(</mo><mi>x</mi><mo>+</mo><mi>y</mi><mo>)</mo></mrow></math>",
            "\\left(x + y\\right)",
        );
        check(
            "<math><mo>|</mo><mi>x</mi><mo>|</mo></math>",
            "\\left|x\\right|",
        );
        check(
            "<math><mo>\u{2225}</mo><mi>x</mi><mo>\u{2225}</mo></math>",
            "\\left\\|x\\right\\|",
        );
        // An opener with no partner spills back and stays a self-balanced delimiter.
        check("<math><mo>(</mo><mi>x</mi></math>", "\\left(\\right. x");
    }

    #[test]
    fn mfenced_separators_and_matrices() {
        check(
            "<math><mfenced open=\"(\" close=\")\"><mi>a</mi><mi>b</mi></mfenced></math>",
            "\\left(a,b\\right)",
        );
        check(
            "<math><mfenced open=\"[\" close=\"]\" separators=\";\"><mi>a</mi><mi>b</mi><mi>c</mi></mfenced></math>",
            "\\left[a;b;c\\right]",
        );
        check(
            "<math><mfenced open=\"{\" close=\"}\"><mi>a</mi></mfenced></math>",
            "\\left\\{a\\right\\}",
        );
    }

    #[test]
    fn tables_get_an_environment_they_would_otherwise_lack() {
        check(
            "<math><mtable><mtr><mtd><mn>1</mn></mtd><mtd><mn>2</mn></mtd></mtr></mtable></math>",
            "\\begin{matrix}1 & 2\\end{matrix}",
        );
        // A bare row, with no table above it, wraps itself.
        check(
            "<math><mtr><mtd><mn>1</mn></mtd><mtd><mn>2</mn></mtd></mtr></math>",
            "\\begin{matrix}1 & 2\\end{matrix}",
        );
        check(
            "<math><mrow><mo>{</mo><mtable><mtr><mtd><mi>a</mi></mtd></mtr><mtr><mtd><mi>b</mi></mtd></mtr></mtable><mo></mo></mrow></math>",
            "\\begin{cases} a \\\\ b \\end{cases}",
        );
    }

    #[test]
    fn containers_and_annotations() {
        check(
            "<math><mstyle displaystyle=\"true\"><mi>x</mi></mstyle></math>",
            "x",
        );
        check("<math><mpadded><mi>x</mi></mpadded></math>", "x");
        check("<math><mphantom><mi>x</mi></mphantom></math>", "");
        check(
            "<math><merror><mi>x</mi></merror></math>",
            "\\color{red}{x}",
        );
        check(
            "<math><menclose notation=\"box\"><mi>x</mi></menclose></math>",
            "\\boxed{x}",
        );
        check(
            "<math><menclose><mi>x</mi></menclose></math>",
            "\\overline{\\left.\\right)x}",
        );
        check(
            "<math><maction actiontype=\"toggle\"><mi>a</mi><mi>b</mi></maction></math>",
            "a \\Longrightarrow b",
        );
        // `<ms>` has no converter, so a string literal renders as nothing at all.
        check("<math><ms>hi</ms></math>", "");
    }

    #[test]
    fn spaces_and_line_breaks() {
        // The lone space an `<mspace>` emits is eaten by the final trim.
        check("<math><mspace width=\"1em\"/></math>", "");
        check("<math><mspace linebreak=\"newline\"/></math>", "\\\\");
        check("<math><mi>x</mi>\n<mo>=</mo>\n<mn>1</mn></math>", "x = 1");
        // Newlines are stripped document-wide before parsing, text content included.
        check("<math><mtext>a\nb</mtext></math>", "\\text{ab}");
    }

    #[test]
    fn the_mathjax_assistive_mathml_case_this_module_exists_for() {
        check(
            concat!(
                "<math xmlns=\"http://www.w3.org/1998/Math/MathML\">",
                "<mi>a</mi><mo>&#x2260;</mo><mn>0</mn></math>"
            ),
            "a \\neq 0",
        );
        check(
            concat!(
                "<math><mrow><mi>x</mi><mo>=</mo><mfrac>",
                "<mrow><mo>&#x2212;</mo><mi>b</mi><mo>&#xB1;</mo><msqrt><mrow>",
                "<msup><mi>b</mi><mn>2</mn></msup><mo>&#x2212;</mo><mn>4</mn>",
                "<mi>a</mi><mi>c</mi></mrow></msqrt></mrow>",
                "<mrow><mn>2</mn><mi>a</mi></mrow></mfrac></mrow></math>"
            ),
            "x = \\frac{- b \\pm \\sqrt{b^{2} - 4 a c}}{2 a}",
        );
    }

    #[test]
    fn named_entities_xml_does_not_define_stay_literal() {
        // xmldom leaves `&nbsp;` as six characters, and the library then renders it as an
        // escaped ampersand plus a text run -- which is what a fixture diff compares against.
        check(
            "<math><mtext>a&nbsp;b</mtext></math>",
            "\\text{a}\\&\\text{nbsp};\\text{b}",
        );
        check("<math><mi>&alpha;</mi></math>", "&alpha;");
        // The five XML entities still decode, as do numeric references.
        check("<math><mi>a&amp;b</mi></math>", "a&b");
        check("<math><mi>&#x3B1;</mi></math>", "\\alpha");
    }

    #[test]
    fn ms_word_prefixes_are_dropped() {
        check("<math><mml:mi>x</mml:mi></math>", "x");
    }

    #[test]
    fn a_malformed_element_loses_the_whole_formula() {
        // The library throws `InvalidNumberOfChildrenError` out of the entire conversion.
        assert_eq!(
            mathml_to_latex("<math><mfrac><mn>1</mn></mfrac></math>"),
            None
        );
    }

    #[test]
    fn a_malformed_element_fails_even_where_its_output_is_discarded() {
        // `<mphantom>` throws away its children's LaTeX, but the library still converts them,
        // so the bad `<mroot>` costs the whole formula rather than just the phantom.
        assert_eq!(
            mathml_to_latex(
                "<math><mi>x</mi><mphantom><mroot><mn>8</mn></mroot></mphantom></math>"
            ),
            None
        );
    }

    #[test]
    fn several_root_elements_are_a_documented_deviation() {
        // Not well-formed XML, so the library's parse fails and it returns `''`. html5ever
        // recovers and this converts both; defuddle only ever passes one element, so the
        // difference is unreachable from the pipeline. Pinned so a parser change is noticed.
        assert_eq!(
            mathml_to_latex("<math><mi>x</mi></math><math><mi>y</mi></math>").as_deref(),
            Some("xy")
        );
    }

    #[test]
    fn markup_with_no_math_element_converts_to_nothing() {
        assert_eq!(mathml_to_latex("no math here"), None);
        assert_eq!(mathml_to_latex("<p>x</p>"), None);
    }

    /// The three places html5ever reads a character reference differently from an XML parser.
    /// Each expectation is the library's own output; see [`hide_non_xml_entities`].
    #[test]
    fn character_references_are_read_as_xml_reads_them() {
        // Windows-1252 remapping applies to HTML numeric references in 0x80-0x9F, not to XML
        // ones -- U+0085 must not become U+2026 and then `\ldots`.
        check("<math><mo>&#x85;</mo></math>", "\u{85}");
        check("<math><mo>&#133;</mo></math>", "\u{85}");
        check("<math><mo>&#x80;</mo></math>", "\u{80}");
        // `_removeLineBreaks` runs on the markup, so a newline *written as a reference* is not
        // one yet when it runs and survives into the text, where it normalizes to a space.
        check(
            "<math><mtext>a&#xA;b</mtext></math>",
            "\\text{a}\\textrm{ }\\text{b}",
        );
        check("<math><mtext>a\nb</mtext></math>", "\\text{ab}");
        // A literal U+0085 is the mirror case: the line-end normalization that turns it into a
        // newline happens at parse time, one step after the strip that would have removed it.
        check("<math><mi>a\u{85}b</mi></math>", "a b");
        // A named reference XML does not define is six literal characters, not U+00A0.
        check("<math><mtext>&nbsp;</mtext></math>", "\\&\\text{nbsp};");
    }

    #[test]
    fn deep_nesting_is_bounded_rather_than_overflowing() {
        let depth = MAX_DEPTH * 4;
        let mathml = format!(
            "<math>{}<mi>x</mi>{}</math>",
            "<mrow>".repeat(depth),
            "</mrow>".repeat(depth)
        );
        // The content past the cap is dropped, but the call returns instead of blowing the stack.
        assert!(mathml_to_latex(&mathml).is_some());
    }

    #[test]
    fn the_generated_tables_stay_sorted_for_binary_search() {
        for table in [
            tables::OPERATORS_BY_CHAR,
            tables::OPERATORS_BY_GLYPH,
            tables::SYMBOLS_BY_CHAR,
            tables::SYMBOLS_BY_GLYPH,
            tables::NUMBER_BY_GLYPH,
            tables::UTF8_TO_LATEX,
        ] {
            assert!(table.windows(2).all(|w| w[0].0 < w[1].0));
        }
    }
}
