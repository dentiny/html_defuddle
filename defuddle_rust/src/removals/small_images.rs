//! Port of `src/removals/small-images.ts` -- `getElementIdentifier`, `findSmallImages`,
//! `removeSmallImages` (lines 1-166).
//!
//! Small `<img>` and `<svg>` elements are icons, spacers and share buttons rather than content.
//! Upstream measures them on the *original* document and removes them from a clone
//! (`defuddle.ts:868` and `:967`), so a verdict has to survive the crossing between two trees.
//! That is why [`find_small_images`] returns a set of identifier *strings* rather than nodes and
//! why [`remove_small_images`] re-derives an identifier for every candidate it visits; this port
//! keeps that split rather than collapsing it into one pass.
//!
//! **What layout would add, and does not here.** Upstream consults `getComputedStyle` and
//! `getBoundingClientRect` (lines 70-83), but only when `doc.defaultView === window` -- i.e. in a
//! real browser. Under Node it takes the same branch this port takes. There is no layout engine
//! here, so `computedWidth`/`computedHeight` are permanently 0, and an icon sized only by a
//! stylesheet (`.avatar { width: 24px }`, with no `width` attribute and no inline style) is
//! undecidable from markup and survives. The gap is one-directional: both values only ever join
//! the `Math.min` candidate lists, so their absence can only *raise* an effective dimension, or
//! leave an element with no dimensions at all and skip it. This port removes a subset of what
//! browser-hosted defuddle removes, never something browser-hosted defuddle would have kept.
//!
//! A consequence worth knowing: the srcset width-hint fallback (lines 88-98) runs only when
//! nothing else produced a dimension, which in a browser is nearly never -- off-browser it is the
//! main way a CDN-sized icon is still caught.
//!
//! `logDebug` has no counterpart here; as in `hidden.rs`, the passes return their counts instead.

use dom_query::{Document, NodeRef};
use regex::Regex;
use std::collections::HashSet;
use std::sync::LazyLock;

use crate::dom::{class_name, closest, tag_name};

/// ECMAScript's `\s`, as the body of a regex character class.
///
/// Deliberately not the regex crate's `\s`, which is the Unicode `White_Space` property: that
/// *includes* U+0085 NEL and *excludes* U+FEFF, and ECMAScript's set is the other way round.
/// Same trap as `str::trim` versus `String.prototype.trim`, and it decides real cases -- see
/// `is_js_whitespace` and the NEL test below.
const JS_WS: &str = concat!(
    r"\t\n\x0B\x0C\r \u{a0}\u{1680}\u{2000}-\u{200a}",
    r"\u{2028}\u{2029}\u{202f}\u{205f}\u{3000}\u{feff}"
);

/// The lazy-load attributes that count as an alternative source in `removeSmallImages`.
const ALT_SRC_ATTRIBUTES: [&str; 5] = [
    "srcset",
    "data-src",
    "data-srcset",
    "data-lazy-src",
    "data-original",
];

// Upstream's `\d` is ASCII-only (no `u` flag); the regex crate's `\d` is Unicode and would also
// match e.g. Arabic-Indic digits, which `parseInt` then rejects. Spelled `[0-9]` throughout.
static STYLE_WIDTH_PATTERN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(&format!(r"width[{JS_WS}]*:[{JS_WS}]*([0-9]+)")).unwrap());
static STYLE_HEIGHT_PATTERN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(&format!(r"height[{JS_WS}]*:[{JS_WS}]*([0-9]+)")).unwrap());

/// Width hints in CDN image URLs: `?w=48`, `&width=48`, `/w:48/`, `/width:48/`.
static URL_WIDTH_PATTERN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?:width[=:/]|[/,?&]w[_:=])([0-9]+)").unwrap());

/// The `1x` descriptor entry of a srcset, upstream's `/(\S+)\s+1x/`.
static SRCSET_ONE_X: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(&format!(r"([^{JS_WS}]+)[{JS_WS}]+1x")).unwrap());

/// Upstream's `viewBox.split(/[\s,]+/)`.
static VIEW_BOX_SEPARATOR: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(&format!(r"[{JS_WS},]+")).unwrap());

/// `LOOKS_LIKE_LATEX_RE` from `elements/math.base.ts:475`.
static LOOKS_LIKE_LATEX: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\\[a-zA-Z]{2,}").unwrap());

/// `b64DataUrlRegex` from `elements/images.ts:10`.
static B64_DATA_URL: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^data:image/([^;]+);base64,").unwrap());

/// ECMAScript's `StrWhiteSpace`, which drives `parseInt`/`parseFloat`'s leading trim.
///
/// U+0085 NEL is absent on purpose: JS does not treat it as whitespace, while Rust's
/// `char::is_whitespace` and `str::trim` do. U+FEFF is present for the mirror-image reason.
fn is_js_whitespace(c: char) -> bool {
    // U+0009..U+000D is TAB, LF, VT, FF, CR -- the five ASCII members of the set.
    matches!(c, '\u{9}'..='\u{d}' | '\u{2000}'..='\u{200a}')
        || matches!(
            c,
            ' ' | '\u{a0}'
                | '\u{1680}'
                | '\u{2028}'
                | '\u{2029}'
                | '\u{202f}'
                | '\u{205f}'
                | '\u{3000}'
                | '\u{feff}'
        )
}

/// The leading trim both `parseInt` and `parseFloat` perform before parsing.
fn trim_js_whitespace_start(s: &str) -> &str {
    s.trim_start_matches(is_js_whitespace)
}

/// `parseInt(s)` with no radix argument, returning `NaN` where JS would.
///
/// Not interchangeable with `str::parse`: `parseInt` skips leading whitespace, stops at the first
/// character that is not a digit, and understands a `0x` prefix. `width="100%"` is 100 and
/// `width="33.9"` is 33 -- both ordinary in real markup, both a parse *error* to Rust. `NaN` is
/// the right sentinel rather than `0` because the only consumer is a `> 0` filter and
/// `NaN > 0.0` is false in Rust exactly as it is in JS.
fn js_parse_int(s: &str) -> f64 {
    let s = trim_js_whitespace_start(s);
    let (negative, s) = match s.as_bytes().first() {
        Some(b'-') => (true, &s[1..]),
        Some(b'+') => (false, &s[1..]),
        _ => (false, s),
    };
    let (radix, digits) = match s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        Some(rest) => (16u32, rest),
        None => (10u32, s),
    };

    let end = digits
        .find(|c: char| !c.is_digit(radix))
        .unwrap_or(digits.len());
    if end == 0 {
        return f64::NAN;
    }

    // Accumulating in `f64` can differ from JS in the last ulp past 2^53. Dimension attributes
    // never come near that, and the alternative (exact decimal parsing) buys nothing here.
    let magnitude = digits[..end].chars().fold(0.0f64, |acc, c| {
        acc * f64::from(radix) + f64::from(c.to_digit(radix).unwrap())
    });
    if negative {
        -magnitude
    } else {
        magnitude
    }
}

/// `parseFloat(s)`, returning `NaN` where JS would.
///
/// Same reason as [`js_parse_int`]: it consumes the longest valid prefix rather than demanding
/// that the whole string be a number, so `parseFloat("24px")` is 24.
fn js_parse_float(s: &str) -> f64 {
    let s = trim_js_whitespace_start(s);
    let b = s.as_bytes();
    let mut i = 0usize;
    if matches!(b.first(), Some(b'+' | b'-')) {
        i = 1;
    }
    if s[i..].starts_with("Infinity") {
        return if b.first() == Some(&b'-') {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    }

    let integer_start = i;
    while i < b.len() && b[i].is_ascii_digit() {
        i += 1;
    }
    let mut has_digits = i > integer_start;
    if i < b.len() && b[i] == b'.' {
        i += 1;
        let fraction_start = i;
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
        }
        has_digits |= i > fraction_start;
    }
    if !has_digits {
        return f64::NAN;
    }

    // An exponent counts only if it actually carries digits: `parseFloat("1e")` is 1, not NaN.
    if i < b.len() && (b[i] == b'e' || b[i] == b'E') {
        let mut j = i + 1;
        if matches!(b.get(j), Some(b'+' | b'-')) {
            j += 1;
        }
        let exponent_start = j;
        while j < b.len() && b[j].is_ascii_digit() {
            j += 1;
        }
        if j > exponent_start {
            i = j;
        }
    }
    s[..i].parse::<f64>().unwrap_or(f64::NAN)
}

/// JS `x || 0`, whose falsy numbers are `NaN`, `0` and `-0`.
fn js_or_zero(value: f64) -> f64 {
    if value.is_nan() || value == 0.0 {
        0.0
    } else {
        value
    }
}

/// `getAttribute(name) || ''`.
fn attr_or_empty(node: &NodeRef<'_>, name: &str) -> String {
    node.attr(name).map(|v| v.to_string()).unwrap_or_default()
}

/// JS truthiness of `getAttribute(name)`: present *and* not the empty string.
fn attr_truthy(node: &NodeRef<'_>, name: &str) -> bool {
    node.attr(name).is_some_and(|v| !v.is_empty())
}

/// The `viewBox` attribute, in whichever spelling the parser left behind.
///
/// html5ever's foreign-content fixup rewrites `viewbox` to `viewBox` on SVG elements exactly as a
/// browser's parser does (`adjust_svg_attributes`), so document-parsed HTML carries only the
/// camelCase spelling and `attr("viewBox")` is the faithful reading of `getAttribute('viewBox')`.
/// The lowercase probe is a guard for trees assembled some other way; it cannot change behaviour
/// for any input a browser could have produced, since there only one spelling ever exists.
fn view_box_attr(node: &NodeRef<'_>) -> String {
    node.attr("viewBox")
        .or_else(|| node.attr("viewbox"))
        .map(|v| v.to_string())
        .unwrap_or_default()
}

/// `Math.min(...values)`, which is `Infinity` over an empty list.
///
/// `f64::min` ignores `NaN` where `Math.min` propagates it. Unreachable: every value here has
/// already passed a `> 0` filter, which `NaN` cannot.
fn min_or_infinity(values: &[f64]) -> f64 {
    values.iter().copied().fold(f64::INFINITY, f64::min)
}

/// True when `src` is a base64 data URL too short to be anything but a placeholder.
///
/// Port of `isBase64Placeholder` (`elements/images.ts:358`). Copied rather than imported because
/// `elements/images.ts` has no Rust module yet; when it lands, this should become a call to it.
/// Note the threshold is on the *encoded* length -- 133 base64 characters is about 100 bytes --
/// and that SVG data URLs are exempt, because a small SVG can still be real content.
fn is_base64_placeholder(src: &str) -> bool {
    let Some(captures) = B64_DATA_URL.captures(src) else {
        return false;
    };
    if &captures[1] == "svg+xml" {
        return false;
    }

    // Upstream measures `src.length - match[0].length` in UTF-16 code units. Counting units of
    // the remainder is the same number; `take(133)` keeps it O(1)-ish on multi-megabyte data URLs
    // without changing the comparison, since `min(n, 133) < 133` iff `n < 133`.
    let payload = &src[captures.get(0).unwrap().end()..];
    payload.encode_utf16().take(133).count() < 133
}

/// Build a stable identifier for an image-like element, or `None` if nothing distinguishes it.
///
/// The identifier is what lets a verdict reached on one document be applied to another (see the
/// module docs). Order is load-bearing and matches upstream exactly: for an `<img>`, `data-src`
/// wins over `src` -- a lazy-loaded image's `src` is a shared placeholder that would collide
/// across every image on the page, while its `data-src` is unique. Only then do the generic
/// `id` / `viewBox` / `class` fallbacks apply, in that order.
///
/// # Arguments
///
/// * `element` - the element to identify; expected to be an `<img>` or `<svg>`.
///
/// # Returns
///
/// `Some(identifier)` such as `src:hero.jpg` or `class:icon`, or `None` when the element carries
/// no source, id, viewBox or class at all.
pub fn get_element_identifier(element: &NodeRef<'_>) -> Option<String> {
    let tag = tag_name(element);

    if tag == "img" {
        let data_src = attr_or_empty(element, "data-src");
        if !data_src.is_empty() {
            return Some(format!("src:{data_src}"));
        }

        let src = attr_or_empty(element, "src");
        let srcset = attr_or_empty(element, "srcset");
        let data_srcset = attr_or_empty(element, "data-srcset");

        if !src.is_empty() {
            return Some(format!("src:{src}"));
        }
        if !srcset.is_empty() {
            return Some(format!("srcset:{srcset}"));
        }
        if !data_srcset.is_empty() {
            return Some(format!("srcset:{data_srcset}"));
        }
    }

    // `element.id` upstream, not `getAttribute('id')`; the two agree for every parsed element,
    // including SVG, where only `className` needs the `getClassName` workaround.
    let id = attr_or_empty(element, "id");
    let class = class_name(element);
    let view_box = if tag == "svg" {
        view_box_attr(element)
    } else {
        String::new()
    };

    if !id.is_empty() {
        return Some(format!("id:{id}"));
    }
    if !view_box.is_empty() {
        return Some(format!("viewBox:{view_box}"));
    }
    if !class.is_empty() {
        return Some(format!("class:{class}"));
    }

    None
}

/// Collect identifiers for every `<img>` and `<svg>` smaller than 33px in either dimension.
///
/// Evidence is gathered from four sources and reduced with `Math.min`, so the *smallest* claim
/// about an element wins: `width`/`height` attributes, inline `style`, an SVG `viewBox`, and (in
/// a browser only, hence never here) computed layout. An element with no evidence at all is left
/// alone. Math images are exempt: an `alt` that looks like LaTeX, a `latex`/`tex` class, or a
/// `data-latex`/`data-math` attribute all veto removal, because rendered equations are routinely
/// tiny inline images that carry real content.
///
/// # Arguments
///
/// * `doc` - the document to measure. Upstream measures the original, pre-clone document.
/// * `formula_images` - `Divergences::formula_images`: an image that is a formula by
///   `elements::math::is_formula_image` is spared too, as one whose alt holds a TeX command is, since the image step
///   turns it into a `<math>`.
/// * `formula_svgs` - `Divergences::convert_mathml`: an `<svg>` the maths rule reads (`elements::math::is_formula_svg`:
///   MathJax's, sized in `ex`, which reads as a few pixels here) is spared.
///
/// # Returns
///
/// The set of identifiers to feed to [`remove_small_images`]. Upstream also logs a count that
/// double-counts duplicate identifiers; it is debug output only and is not reproduced.
pub fn find_small_images(
    doc: &Document,
    formula_images: bool,
    formula_svgs: bool,
) -> HashSet<String> {
    const MIN_DIMENSION: f64 = 33.0;
    let mut small_images = HashSet::new();

    for element in doc.select("img, svg").nodes() {
        let tag = tag_name(element);
        // Upstream's `parseInt(getAttribute('width') || '0')` turns a missing attribute into 0;
        // here it becomes `parseInt("")`, i.e. NaN. Interchangeable: the `> 0` filter below
        // rejects both.
        let attr_width = js_parse_int(&attr_or_empty(element, "width"));
        let attr_height = js_parse_int(&attr_or_empty(element, "height"));

        // For SVGs, viewBox dimensions stand in for absent width/height attributes.
        let (mut view_box_width, mut view_box_height) = (0.0f64, 0.0f64);
        if tag == "svg" {
            let view_box = view_box_attr(element);
            if !view_box.is_empty() {
                // JS `split` keeps the empty string a leading separator produces, so a viewBox
                // with leading whitespace yields *five* parts and fails the length check below.
                // Rust's `Regex::split` agrees; `split_whitespace` would not, and would quietly
                // start removing icons upstream keeps.
                let parts: Vec<&str> = VIEW_BOX_SEPARATOR.split(&view_box).collect();
                if parts.len() == 4 {
                    view_box_width = js_or_zero(js_parse_float(parts[2]));
                    view_box_height = js_or_zero(js_parse_float(parts[3]));
                }
            }
        }

        // Upstream's patterns are unanchored, so `max-width: 20px` and `min-height: 4px` are read
        // as a width and a height. Surprising, frequently wrong on responsive images, ported as
        // found -- `/width\s*:\s*(\d+)/` simply has no word boundary.
        let style = attr_or_empty(element, "style");
        let style_width = capture_int(&STYLE_WIDTH_PATTERN, &style);
        let style_height = capture_int(&STYLE_HEIGHT_PATTERN, &style);

        // The browser-only branch (lines 70-83). Kept as named zeros so the candidate lists below
        // line up one-for-one with upstream's; see the module docs for what this costs.
        let (computed_width, computed_height) = (0.0f64, 0.0f64);

        let mut widths: Vec<f64> = [attr_width, style_width, computed_width, view_box_width]
            .into_iter()
            .filter(|d| *d > 0.0)
            .collect();
        let heights: Vec<f64> = [attr_height, style_height, computed_height, view_box_height]
            .into_iter()
            .filter(|d| *d > 0.0)
            .collect();

        // Fallback: with no explicit dimensions, a srcset 1x URL serving <=32px is an icon.
        if widths.is_empty() && heights.is_empty() && tag == "img" {
            let srcset = attr_or_empty(element, "srcset");
            if let Some(one_x) = SRCSET_ONE_X.captures(&srcset) {
                let url_width = capture_int(&URL_WIDTH_PATTERN, &one_x[1]);
                if url_width > 0.0 {
                    widths.push(url_width);
                }
            }
        }

        if widths.is_empty() && heights.is_empty() {
            continue;
        }

        let effective_width = min_or_infinity(&widths);
        let effective_height = min_or_infinity(&heights);
        if !(effective_width < MIN_DIMENSION || effective_height < MIN_DIMENSION) {
            continue;
        }

        if tag == "img" {
            let alt = attr_or_empty(element, "alt");
            if LOOKS_LIKE_LATEX.is_match(&alt) {
                continue;
            }
            // `classList.contains` is an exact, case-sensitive token match, which is what
            // `NodeRef::has_class` does.
            if element.has_class("latex") || element.has_class("tex") {
                continue;
            }
            if attr_truthy(element, "data-latex") || attr_truthy(element, "data-math") {
                continue;
            }
            if formula_images && crate::elements::math::is_formula_image(element) {
                continue;
            }
        }

        if tag == "svg" && formula_svgs && crate::elements::math::is_formula_svg(element) {
            continue;
        }

        if let Some(identifier) = get_element_identifier(element) {
            small_images.insert(identifier);
        }
    }

    small_images
}

/// First capture group of `pattern` in `text` as a JS integer, or 0 when there is no match.
///
/// Upstream writes `parseInt(text.match(P)?.[1] || '0')`, and `parseInt('0')` is 0 -- not `NaN`.
/// The distinction matters because 0 survives to the `> 0` filter, where it is dropped anyway.
fn capture_int(pattern: &Regex, text: &str) -> f64 {
    pattern
        .captures(text)
        .map_or(0.0, |c| js_parse_int(c.get(1).unwrap().as_str()))
}

/// Remove the images identified by [`find_small_images`], plus images with no usable source.
///
/// Two removals happen here that have nothing to do with size, and they run first: an `<img>`
/// with no `src` and no lazy-load alternative is broken, and an `<img>` whose `src` is a tiny
/// base64 placeholder with no alternative source is a lazy-load stub whose real URL was to be
/// injected by JavaScript that never ran. Placeholders inside a `<picture>` are spared, since
/// the picture transform can still resolve them from a `<source>` srcset.
///
/// # Arguments
///
/// * `doc` - the document to prune. Upstream prunes the clone, not the measured original.
/// * `small_images` - identifiers from [`find_small_images`], possibly from another document.
///
/// # Returns
///
/// The number of elements removed.
pub fn remove_small_images(doc: &Document, small_images: &HashSet<String>) -> usize {
    let mut removed_count = 0usize;

    // `<img>` before `<svg>`, as upstream. `Selection::nodes()` is a snapshot of matching nodes,
    // which is exactly what upstream's `Array.from(getElementsByTagName(tag))` makes of a live
    // HTMLCollection -- so removing inside the loop is safe in both, and nodes are not skipped.
    for tag in ["img", "svg"] {
        for element in doc.select(tag).nodes() {
            if tag == "img" {
                let src = attr_or_empty(element, "src");
                let has_alt_src = ALT_SRC_ATTRIBUTES
                    .iter()
                    .any(|name| attr_truthy(element, name));

                if src.is_empty() && !has_alt_src {
                    element.remove_from_parent();
                    removed_count += 1;
                    continue;
                }
                if !has_alt_src
                    && closest(element, "picture").is_none()
                    && is_base64_placeholder(&src)
                {
                    element.remove_from_parent();
                    removed_count += 1;
                    continue;
                }
            }

            if let Some(identifier) = get_element_identifier(element) {
                if small_images.contains(&identifier) {
                    element.remove_from_parent();
                    removed_count += 1;
                }
            }
        }
    }

    removed_count
}

#[cfg(test)]
mod tests {
    use super::*;

    fn small_of(html: &str) -> HashSet<String> {
        find_small_images(&Document::from(html), false, false)
    }

    /// Identifier of the first `<img>` or `<svg>` in `html`.
    fn ident(html: &str) -> Option<String> {
        let doc = Document::from(html);
        let node = doc.select("img, svg").nodes()[0];
        get_element_identifier(&node)
    }

    #[test]
    fn identifier_prefers_data_src_then_src_then_srcset() {
        // An id is present throughout: for an <img> with any source it must never win, even
        // though it heads the generic fallback list.
        let with = |attrs: &str| ident(&format!(r#"<img id="x" class="c" {attrs}>"#));
        assert_eq!(
            with(r#"src="s.png" srcset="t.png 1x" data-src="lazy.png""#).unwrap(),
            "src:lazy.png"
        );
        assert_eq!(
            with(r#"src="s.png" srcset="t.png 1x""#).unwrap(),
            "src:s.png"
        );
        assert_eq!(with(r#"srcset="t.png 1x""#).unwrap(), "srcset:t.png 1x");
        assert_eq!(
            with(r#"data-srcset="u.png 1x""#).unwrap(),
            "srcset:u.png 1x"
        );
        // Empty is falsy in JS, so an empty src falls through instead of yielding "src:".
        assert_eq!(
            with(r#"src="" srcset="t.png 1x""#).unwrap(),
            "srcset:t.png 1x"
        );
    }

    #[test]
    fn identifier_falls_back_to_id_then_view_box_then_class() {
        assert_eq!(
            ident(r#"<svg id="i" viewBox="0 0 8 8" class="c"></svg>"#).unwrap(),
            "id:i"
        );
        assert_eq!(
            ident(r#"<svg viewBox="0 0 8 8" class="c"></svg>"#).unwrap(),
            "viewBox:0 0 8 8"
        );
        assert_eq!(ident(r#"<svg class="c"></svg>"#).unwrap(), "class:c");
        assert_eq!(ident("<svg></svg>"), None);
        assert_eq!(ident(r#"<img alt="x">"#), None);
    }

    #[test]
    fn a_view_box_is_only_consulted_for_svg_elements() {
        // The attribute is meaningless on an <img>, and upstream gates on the tag name.
        let doc = Document::from(r#"<img alt="x" viewBox="0 0 8 8">"#);
        assert_eq!(get_element_identifier(&doc.select("img").nodes()[0]), None);
    }

    #[test]
    fn the_threshold_is_strictly_below_thirty_three() {
        let small = small_of(
            r#"<img src="a.png" width="32" height="32">
               <img src="b.png" width="33" height="33">"#,
        );
        assert!(small.contains("src:a.png"));
        assert!(!small.contains("src:b.png"));
    }

    #[test]
    fn one_small_dimension_is_enough() {
        let small = small_of(r#"<img src="banner.png" width="900" height="20">"#);
        assert!(small.contains("src:banner.png"));
    }

    #[test]
    fn percentage_and_fractional_widths_parse_the_way_parse_int_does() {
        // `parseInt("20%")` is 20 and `parseInt("28.9px")` is 28, so both of those are small.
        // A port built on `str::parse` would see two parse errors, find no dimensions at all,
        // and keep both images -- this is the test a naive transcription fails.
        let small = small_of(
            r#"<img src="a.png" width="20%">
               <img src="b.png" width="28.9px">
               <img src="c.png" width="80%">"#,
        );
        assert!(small.contains("src:a.png"));
        assert!(small.contains("src:b.png"));
        // The unit-blindness cuts both ways, and upstream lives with it: `80%` of a wide
        // container reads as 80 pixels and clears the threshold, while `20%` of the same
        // container reads as 20 and is removed however large it actually renders.
        assert!(!small.contains("src:c.png"));
    }

    #[test]
    fn a_next_line_character_is_not_whitespace_to_parse_int() {
        // U+0085 is whitespace to `str::trim` but not to JS, so `parseInt("\u{85}20")` is NaN and
        // upstream finds no dimension at all. A port that trimmed with Rust's rules would read 20
        // and remove an image upstream keeps.
        let small = small_of("<img src=\"a.png\" width=\"\u{85}20\">");
        assert!(small.is_empty(), "got {small:?}");
        // The ordinary-whitespace case both agree on.
        assert!(small_of("<img src=\"a.png\" width=\" 20\">").contains("src:a.png"));
    }

    #[test]
    fn max_width_in_a_style_attribute_is_read_as_a_width() {
        // Upstream's /width\s*:\s*(\d+)/ has no word boundary, so it matches inside `max-width`
        // and takes the first match in the string. Surprising and ported as-is.
        let small = small_of(r#"<img src="a.png" style="max-width: 20px; width: 100%">"#);
        assert!(small.contains("src:a.png"));
        // Case-sensitive, as in JS without the `i` flag.
        assert!(!small_of(r#"<img src="b.png" style="WIDTH: 20px">"#).contains("src:b.png"));
    }

    #[test]
    fn a_view_box_needs_exactly_four_parts() {
        // `" 0 0 24 24".split(/[\s,]+/)` is ["", "0", "0", "24", "24"] -- five parts, so the
        // `length === 4` guard fails and the icon keeps no dimensions. `split_whitespace` would
        // return four and remove it.
        let small = small_of(
            r#"<svg id="lead" viewBox=" 0 0 24 24"></svg>
               <svg id="plain" viewBox="0 0 24 24"></svg>
               <svg id="commas" viewBox="0,0,24,24"></svg>
               <svg id="big" viewBox="0 0 800 600"></svg>"#,
        );
        assert!(!small.contains("id:lead"));
        assert!(small.contains("id:plain"));
        assert!(small.contains("id:commas"));
        assert!(!small.contains("id:big"));
    }

    #[test]
    fn falls_back_to_a_srcset_one_x_width_hint() {
        let small = small_of(
            r#"<img src="a.png" srcset="https://cdn.test/i.png?w=24 1x, https://c/i.png?w=48 2x">
               <img src="b.png" srcset="https://cdn.test/j.png?w=640 1x">
               <img src="c.png" srcset="https://cdn.test/k.png?w=24 1x" width="600">"#,
        );
        assert!(small.contains("src:a.png"));
        assert!(!small.contains("src:b.png"));
        // The hint is a last resort: an explicit dimension suppresses it entirely.
        assert!(!small.contains("src:c.png"));
    }

    #[test]
    fn math_images_are_exempt_even_when_tiny() {
        let small = small_of(
            r#"<img src="eq.png" width="16" alt="\alpha + \beta">
               <img src="tex.png" width="16" class="post latex">
               <img src="dl.png" width="16" data-latex="x^2">
               <img src="dm.png" width="16" data-math="x^2">
               <img src="plain.png" width="16" alt="a logo">
               <img src="bs.png" width="16" alt="C:\a path">"#,
        );
        assert!(!small.contains("src:eq.png"));
        assert!(!small.contains("src:tex.png"));
        assert!(!small.contains("src:dl.png"));
        assert!(!small.contains("src:dm.png"));
        assert!(small.contains("src:plain.png"));
        // `\a` is a single letter after the backslash; the pattern needs two or more.
        assert!(small.contains("src:bs.png"));
    }

    /// Under `formula_images` a formula image without a command is spared too: AoPS's `$x$`, a CodeCogs `f(x)`.
    #[test]
    fn formula_images_are_exempt_under_the_switch() {
        let html = r#"<img src="https://latex.artofproblemsolving.com/a.png" width="16" class="latexcenter" alt="$x$">
               <img src="https://latex.codecogs.com/png.latex?f%28x%29" width="16" alt="f(x)">
               <img src="plain.png" width="16" alt="a logo">"#;
        let upstream = small_of(html);
        assert!(upstream.contains("src:https://latex.artofproblemsolving.com/a.png"));
        assert!(upstream.contains("src:https://latex.codecogs.com/png.latex?f%28x%29"));
        let spared = find_small_images(&Document::from(html), true, false);
        assert!(!spared.contains("src:https://latex.artofproblemsolving.com/a.png"));
        assert!(!spared.contains("src:https://latex.codecogs.com/png.latex?f%28x%29"));
        assert!(spared.contains("src:plain.png"));
    }

    #[test]
    fn an_element_with_no_dimension_evidence_is_left_alone() {
        // The shape of the layout gap: without a CSS engine there is nothing to measure here.
        assert!(small_of(r#"<img src="a.png" class="avatar"><svg class="icon"></svg>"#).is_empty());
    }

    #[test]
    fn removes_images_with_no_source_at_all() {
        let doc =
            Document::from(r#"<img alt="broken"><img src="keep.png"><img srcset="s.png 1x">"#);
        assert_eq!(remove_small_images(&doc, &HashSet::new()), 1);
        assert!(doc.html().contains("keep.png") && doc.html().contains("s.png"));
        assert!(!doc.html().contains("broken"));
    }

    #[test]
    fn removes_unresolvable_base64_placeholders_only() {
        let tiny = format!("data:image/png;base64,{}", "A".repeat(64));
        let real = format!("data:image/png;base64,{}", "A".repeat(200));
        let svg = format!("data:image/svg+xml;base64,{}", "A".repeat(64));
        let html = format!(
            r#"<img id="bare" src="{tiny}">
               <picture><img id="inpic" src="{tiny}"></picture>
               <img id="lazy" src="{tiny}" data-src="real.png">
               <img id="big" src="{real}"><img id="vector" src="{svg}">"#
        );
        let doc = Document::from(html.as_str());
        assert_eq!(remove_small_images(&doc, &HashSet::new()), 1);
        let out = doc.html();
        assert!(!out.contains(r#"id="bare""#));
        // Inside a <picture> the real URL can still arrive from a <source>; a lazy image has its
        // real URL in data-src; 200 base64 chars is a real (if small) image; SVG is exempt.
        assert!(out.contains(r#"id="inpic""#));
        assert!(out.contains(r#"id="lazy""#));
        assert!(out.contains(r#"id="big""#));
        assert!(out.contains(r#"id="vector""#));
    }

    #[test]
    fn identifiers_carry_a_verdict_from_one_document_to_another() {
        // Upstream measures the original document and prunes a clone (defuddle.ts:868 and :967),
        // so the identifier strings are the only bridge between the two trees. The second
        // document deliberately carries no dimensions at all: the removal pass never re-measures
        // anything, it only re-derives identifiers and looks them up.
        let measured = Document::from(
            r#"<img src="icon.png" width="16"><img src="hero.jpg" width="800">
               <svg id="sprite" viewBox="0 0 16 16"></svg>"#,
        );
        let small = find_small_images(&measured, false, false);
        // `id` outranks `viewBox`, which is why dropping the viewBox below still matches.
        assert!(small.contains("id:sprite"));

        let clone = Document::from(
            r#"<p>keep me</p><img src="icon.png"><img src="hero.jpg">
               <svg id="sprite"></svg>"#,
        );
        assert_eq!(remove_small_images(&clone, &small), 2);
        let out = clone.html();
        assert!(out.contains("hero.jpg") && out.contains("keep me"));
        assert!(!out.contains("icon.png") && !out.contains("sprite"));
    }

    #[test]
    fn js_number_parsing_matches_the_cases_that_reach_it() {
        assert_eq!(js_parse_int("33"), 33.0);
        assert_eq!(js_parse_int("33.9"), 33.0);
        assert_eq!(js_parse_int("  \t42px"), 42.0);
        assert_eq!(js_parse_int("-5"), -5.0);
        assert_eq!(js_parse_int("0x10"), 16.0); // parseInt's radix sniffing, ported.
        assert!(js_parse_int("").is_nan());
        assert!(js_parse_int("auto").is_nan());
        assert!(js_parse_int("\u{85}20").is_nan());
        assert_eq!(js_parse_float("24.5px"), 24.5);
        assert_eq!(js_parse_float("1e3"), 1000.0);
        assert_eq!(js_parse_float(".5"), 0.5);
        assert!(js_parse_float("px").is_nan());
        assert_eq!(js_or_zero(f64::NAN), 0.0);
    }
}
