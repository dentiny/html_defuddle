//! Port of `standardize.ts` -- resolveSvgColors, hasStyleProp, applySvgFallbackStyles,
//! resolveTailwindClasses (lines 737-955).
//!
//! An `<svg>` lifted out of its page loses the stylesheet that coloured it: `fill="var(--brand)"`
//! resolves to nothing and `class="fill-slate-700"` has no Tailwind build behind it any more, so
//! the figure renders black-on-black or not at all. These passes bake the colours back into plain
//! presentation attributes while the surrounding document is still there to reason about.
//!
//! Upstream branches on `typeof window !== 'undefined' && doc.defaultView === window` and, in a
//! real browser, resolves each `var()` by appending a probe `<div>`, reading `getComputedStyle`
//! and caching the answer. There is no CSS engine here, so -- exactly as in `removals/hidden.rs`
//! -- the non-browser branch *is* the reference semantics and this port is complete rather than
//! degraded: the name-inference ladder below is what upstream runs under Node and in workers. The
//! probe div, the `resolveCache`, the `svgParent` anchor it would be measured against and
//! `resolveSvgColors`'s `doc` parameter (whose only uses were `defaultView` and `documentElement`)
//! all belong to the browser branch and are not ported.

use dom_query::{Matcher, NodeRef, Selection};
use regex::{Captures, Regex};
use std::sync::LazyLock;

use crate::dom::{closest_match, tag_name};

// Literal selectors, so `Matcher::new` cannot fail for reasons outside this file -- but they are
// still compiled once per process rather than once per element.
static SVG: LazyLock<Matcher> =
    LazyLock::new(|| Matcher::new("svg").expect("`svg` is a valid selector"));
static ALL_ELEMENTS: LazyLock<Matcher> =
    LazyLock::new(|| Matcher::new("*").expect("`*` is a valid selector"));
static STYLE_ELEMENT: LazyLock<Matcher> =
    LazyLock::new(|| Matcher::new("style").expect("`style` is a valid selector"));

/// Upstream's `SVG_NON_RENDERED_ANCESTOR`. The mixed case of `clipPath` is load-bearing: type
/// selectors are matched case-sensitively against foreign-content elements, in this engine as in
/// a browser, and html5ever restores the camel case the tokenizer lowercased.
static NON_RENDERED: LazyLock<Matcher> = LazyLock::new(|| {
    Matcher::new("defs, clipPath, mask, pattern, marker").expect("a valid selector list")
});

/// Upstream's `LIGHT_DARK_RE`, applied globally as the `g` flag there implies.
static LIGHT_DARK: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"light-dark\(\s*([^,]+?)\s*,\s*[^)]+?\)").unwrap());

/// Upstream's `CSS_VAR_RE`. Deliberately *not* global: only the first `var()` of a value is
/// inspected, so a value holding two of them resolves entirely from the first one's name.
static CSS_VAR: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"var\(--([^,)]+)(?:,\s*([^)]+))?\)").unwrap());

/// The inline-`var()` scanner upstream writes out in the `style` rewrite. Same shape as
/// [`CSS_VAR`] with the captures dropped, since only the whole match is used there.
static STYLE_VAR: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"var\(--[^,)]+(?:,\s*[^)]+)?\)").unwrap());

/// Upstream's `/(?:^|-)([a-z]+)-(\d{2,3})$/`, which matches `--color-amber-600` and friends.
///
/// `\d` is spelled `[0-9]`: Rust's `\d` is Unicode-aware and would also accept Devanagari or
/// fullwidth digits, where JavaScript's is ASCII-only.
static VAR_PALETTE_SUFFIX: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?:^|-)([a-z]+)-([0-9]{2,3})$").unwrap());

/// Upstream's `TW_COLOR_CLASS_RE`, with `\d` spelled out as above.
static TW_COLOR_CLASS: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^(fill|stroke)-([a-z]+)-([0-9]{2,3})(?:/([0-9]+))?$").unwrap());

/// Upstream's `TW_SPECIAL_CLASS_RE`.
static TW_SPECIAL_CLASS: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^(fill|stroke)-(black|white|transparent|current)$").unwrap());

/// Upstream's `TW_ARBITRARY_RE`.
static TW_ARBITRARY: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^text-\[(.+)\]$").unwrap());

/// Upstream's `/Z\s*$/i`, tested against an already-trimmed `d`.
///
/// Rust's `$` matches only at the end of the haystack, as JavaScript's does without the `m` flag.
static D_CLOSED: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)Z\s*$").unwrap());

/// The separator of JavaScript's `className.split(/\s+/)`.
///
/// Not `str::split_whitespace`, which is a different function: JS keeps the empty leading and
/// trailing fields that a boundary separator produces, and [`resolve_tailwind_classes`] compares
/// field counts to decide whether it changed anything. `Regex::split` keeps them too. Rust's `\s`
/// is Unicode `White_Space` where JavaScript's also admits U+FEFF; a byte-order mark inside a
/// class attribute is not a case that occurs.
static WHITESPACE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\s+").unwrap());

/// Upstream's `SVG_COLOR_ATTRS`.
const SVG_COLOR_ATTRS: [&str; 6] = [
    "fill",
    "stroke",
    "color",
    "stop-color",
    "flood-color",
    "lighting-color",
];

/// Upstream's `SVG_FILLED_TAGS`.
const SVG_FILLED_TAGS: [&str; 5] = ["path", "rect", "circle", "ellipse", "polygon"];
/// Upstream's `SVG_STROKE_TAGS`.
const SVG_STROKE_TAGS: [&str; 2] = ["line", "polyline"];
/// Upstream's `SVG_TEXT_TAGS`.
const SVG_TEXT_TAGS: [&str; 2] = ["text", "tspan"];
/// Upstream's `GRIDLINE_STROKE_OPACITY`.
const GRIDLINE_STROKE_OPACITY: &str = "0.2";

/// The shade keys every family in [`TAILWIND_COLORS`] shares.
static TAILWIND_SHADES: [&str; 11] = [
    "50", "100", "200", "300", "400", "500", "600", "700", "800", "900", "950",
];

/// Tailwind's default palette, transcribed from `constants.ts`.
///
/// `constants.rs` is generated from upstream's *selector* tables and does not carry the palette;
/// this pass is its only consumer, so it lives here. `static` rather than `const` because
/// [`tailwind_color`] borrows into it, and a `const` would be a fresh temporary at each use.
#[rustfmt::skip]
static TAILWIND_COLORS: [(&str, [&str; 11]); 22] = [
    ("slate",   ["#f8fafc", "#f1f5f9", "#e2e8f0", "#cbd5e1", "#94a3b8", "#64748b", "#475569",
                 "#334155", "#1e293b", "#0f172a", "#020617"]),
    ("gray",    ["#f9fafb", "#f3f4f6", "#e5e7eb", "#d1d5db", "#9ca3af", "#6b7280", "#4b5563",
                 "#374151", "#1f2937", "#111827", "#030712"]),
    ("zinc",    ["#fafafa", "#f4f4f5", "#e4e4e7", "#d4d4d8", "#a1a1aa", "#71717a", "#52525b",
                 "#3f3f46", "#27272a", "#18181b", "#09090b"]),
    ("neutral", ["#fafafa", "#f5f5f5", "#e5e5e5", "#d4d4d4", "#a3a3a3", "#737373", "#525252",
                 "#404040", "#262626", "#171717", "#0a0a0a"]),
    ("stone",   ["#fafaf9", "#f5f5f4", "#e7e5e4", "#d6d3d1", "#a8a29e", "#78716c", "#57534e",
                 "#44403c", "#292524", "#1c1917", "#0c0a09"]),
    ("red",     ["#fef2f2", "#fee2e2", "#fecaca", "#fca5a5", "#f87171", "#ef4444", "#dc2626",
                 "#b91c1c", "#991b1b", "#7f1d1d", "#450a0a"]),
    ("orange",  ["#fff7ed", "#ffedd5", "#fed7aa", "#fdba74", "#fb923c", "#f97316", "#ea580c",
                 "#c2410c", "#9a3412", "#7c2d12", "#431407"]),
    ("amber",   ["#fffbeb", "#fef3c7", "#fde68a", "#fcd34d", "#fbbf24", "#f59e0b", "#d97706",
                 "#b45309", "#92400e", "#78350f", "#451a03"]),
    ("yellow",  ["#fefce8", "#fef9c3", "#fef08a", "#fde047", "#facc15", "#eab308", "#ca8a04",
                 "#a16207", "#854d0e", "#713f12", "#422006"]),
    ("lime",    ["#f7fee7", "#ecfccb", "#d9f99d", "#bef264", "#a3e635", "#84cc16", "#65a30d",
                 "#4d7c0f", "#3f6212", "#365314", "#1a2e05"]),
    ("green",   ["#f0fdf4", "#dcfce7", "#bbf7d0", "#86efac", "#4ade80", "#22c55e", "#16a34a",
                 "#15803d", "#166534", "#14532d", "#052e16"]),
    ("emerald", ["#ecfdf5", "#d1fae5", "#a7f3d0", "#6ee7b7", "#34d399", "#10b981", "#059669",
                 "#047857", "#065f46", "#064e3b", "#022c22"]),
    ("teal",    ["#f0fdfa", "#ccfbf1", "#99f6e4", "#5eead4", "#2dd4bf", "#14b8a6", "#0d9488",
                 "#0f766e", "#115e59", "#134e4a", "#042f2e"]),
    ("cyan",    ["#ecfeff", "#cffafe", "#a5f3fc", "#67e8f9", "#22d3ee", "#06b6d4", "#0891b2",
                 "#0e7490", "#155e75", "#164e63", "#083344"]),
    ("sky",     ["#f0f9ff", "#e0f2fe", "#bae6fd", "#7dd3fc", "#38bdf8", "#0ea5e9", "#0284c7",
                 "#0369a1", "#075985", "#0c4a6e", "#082f49"]),
    ("blue",    ["#eff6ff", "#dbeafe", "#bfdbfe", "#93c5fd", "#60a5fa", "#3b82f6", "#2563eb",
                 "#1d4ed8", "#1e40af", "#1e3a8a", "#172554"]),
    ("indigo",  ["#eef2ff", "#e0e7ff", "#c7d2fe", "#a5b4fc", "#818cf8", "#6366f1", "#4f46e5",
                 "#4338ca", "#3730a3", "#312e81", "#1e1b4b"]),
    ("violet",  ["#f5f3ff", "#ede9fe", "#ddd6fe", "#c4b5fd", "#a78bfa", "#8b5cf6", "#7c3aed",
                 "#6d28d9", "#5b21b6", "#4c1d95", "#2e1065"]),
    ("purple",  ["#faf5ff", "#f3e8ff", "#e9d5ff", "#d8b4fe", "#c084fc", "#a855f7", "#9333ea",
                 "#7e22ce", "#6b21a8", "#581c87", "#3b0764"]),
    ("fuchsia", ["#fdf4ff", "#fae8ff", "#f5d0fe", "#f0abfc", "#e879f9", "#d946ef", "#c026d3",
                 "#a21caf", "#86198f", "#701a75", "#4a044e"]),
    ("pink",    ["#fdf2f8", "#fce7f3", "#fbcfe8", "#f9a8d4", "#f472b6", "#ec4899", "#db2777",
                 "#be185d", "#9d174d", "#831843", "#500724"]),
    ("rose",    ["#fff1f2", "#ffe4e6", "#fecdd3", "#fda4af", "#fb7185", "#f43f5e", "#e11d48",
                 "#be123c", "#9f1239", "#881337", "#4c0519"]),
];

/// The palette entry for a family and shade, or `None` for a pair the palette does not hold.
///
/// Stands in for upstream's `TAILWIND_COLORS[family]?.[shade]`, the shade being a *string* key
/// there too: `050` is three digits the regexes accept and no object key upstream has either.
fn tailwind_color(family: &str, shade: &str) -> Option<&'static str> {
    let (_, hexes) = TAILWIND_COLORS.iter().find(|(name, _)| *name == family)?;
    let index = TAILWIND_SHADES.iter().position(|s| *s == shade)?;
    Some(hexes[index])
}

/// Upstream's `TAILWIND_SPECIAL`.
fn tailwind_special(keyword: &str) -> &'static str {
    match keyword {
        "black" => "#000",
        "white" => "#fff",
        "transparent" => "transparent",
        // The regex feeding this admits only the four keys, so the arm is unreachable; it maps to
        // `current` rather than panicking, because a colour is not worth aborting an extraction.
        _ => "currentColor",
    }
}

/// The three channels of a `#rrggbb` palette entry.
fn hex_channels(hex: &str) -> (u8, u8, u8) {
    let channel = |range: std::ops::Range<usize>| {
        u8::from_str_radix(&hex[range], 16).expect("palette entries are #rrggbb")
    };
    (channel(1..3), channel(3..5), channel(5..7))
}

/// Resolve one CSS value containing `var()` or `light-dark()` to a concrete colour.
///
/// `light-dark()` collapses to its light-mode argument. A `var()` resolves to its CSS fallback
/// when it has a usable one, otherwise to a colour inferred from the variable's *name* -- the
/// Tailwind palette first, then `-black`/`-white`, then the semantic buckets. Anything still
/// unresolved becomes `currentColor`, so the shape at least inherits a legible colour.
fn resolve_var(value: &str) -> String {
    let value = LIGHT_DARK.replace_all(value, |caps: &Captures| caps[1].trim().to_string());

    if !value.contains("var(") {
        return value.into_owned();
    }

    // Upstream falls through to `currentColor` when the value holds a `var(` this regex cannot
    // parse (`var( --x)`, say) just as it does when nothing below matches.
    let Some(caps) = CSS_VAR.captures(&value) else {
        return "currentColor".to_string();
    };

    if let Some(raw) = caps.get(2) {
        let fallback = raw.as_str().trim();
        // `if (fallback && ...)`: a fallback that trims away to nothing is falsy upstream. A
        // nested `var()` is rejected too -- resolving it needs a recursion upstream does not do.
        if !fallback.is_empty() && !fallback.contains("var(") {
            return fallback.to_string();
        }
    }

    let name = caps[1].to_lowercase();

    if let Some(palette) = VAR_PALETTE_SUFFIX.captures(&name) {
        if let Some(hex) = tailwind_color(&palette[1], &palette[2]) {
            return hex.to_string();
        }
    }
    if name.ends_with("-black") {
        return "#000".to_string();
    }
    if name.ends_with("-white") {
        return "#fff".to_string();
    }

    // The order of the buckets is upstream's and it decides real cases: `--card-border` is a
    // surface, not a border, because the background bucket is tested first. `bg` is a substring
    // test, so it also fires on `--debug-colour`; ported as-is.
    if name.contains("background")
        || name.contains("card")
        || name.contains("surface")
        || name.contains("bg")
    {
        return "Canvas".to_string();
    }
    if name.contains("border") || name.contains("divider") || name.contains("separator") {
        return "#ccc".to_string();
    }
    if name.contains("muted")
        || name.contains("subtle")
        || name.contains("secondary")
        || name.contains("placeholder")
    {
        return "#888".to_string();
    }

    "currentColor".to_string()
}

/// Resolve CSS variables in the SVG attributes and styles under `element` to concrete colours.
///
/// Every `<svg>` in the subtree is visited; within each, the `<svg>` element *itself* and all of
/// its descendants have their colour attributes, their inline `style` and their Tailwind colour
/// classes rewritten, and the fallback pass of [`apply_svg_fallback_styles`] is then run over the
/// figure. Elements with nothing to resolve are left exactly as they are.
pub fn resolve_svg_colors(element: &NodeRef<'_>) {
    // Upstream's `if (svgs.length === 0) return` guarded the browser-detection setup that
    // followed it; with that gone the loop below is the same no-op, so the guard is dropped.
    let svgs = Selection::from(*element)
        .select_matcher(&SVG)
        .nodes()
        .to_vec();

    for svg in svgs {
        // A nested `<svg>` is visited once in its own right and once as a descendant of the outer
        // figure, so its attributes are resolved twice. Idempotent, and upstream's behaviour.
        let mut all_els = vec![svg];
        all_els.extend(
            Selection::from(svg)
                .select_matcher(&ALL_ELEMENTS)
                .nodes()
                .iter()
                .copied(),
        );

        for el in &all_els {
            for attr_name in SVG_COLOR_ATTRS {
                let Some(val) = el.attr(attr_name) else {
                    continue;
                };
                if !val.contains("var(") && !val.contains("light-dark(") {
                    continue;
                }
                el.set_attr(attr_name, &resolve_var(&val));
            }

            let style = el.attr("style").unwrap_or_default();
            if style.contains("var(") || style.contains("light-dark(") {
                let unwrapped =
                    LIGHT_DARK.replace_all(&style, |caps: &Captures| caps[1].trim().to_string());
                // Every `var()` in the declaration block is resolved on its own here, unlike the
                // attribute path above, which resolves a whole value from its first `var()`.
                let resolved =
                    STYLE_VAR.replace_all(&unwrapped, |caps: &Captures| resolve_var(&caps[0]));
                el.set_attr("style", &resolved);
            }

            resolve_tailwind_classes(el);
        }

        apply_svg_fallback_styles(&svg);
    }
}

/// True when the element's inline `style` sets `prop`.
///
/// Matches `fill:` but not `fill-opacity:` or `fill-rule:`, which is the whole point of the test:
/// those are the declarations that sit next to a *missing* fill.
///
/// Upstream builds a fresh `RegExp` per call, inside a loop over every element of every SVG.
/// Splitting on `;` is the same predicate: each field begins exactly where upstream's `(?:^|;)`
/// can match, and the rest of the pattern is leading space, the literal property (case-sensitive,
/// as upstream) and a colon. Compiling a `regex::Regex` per call would cost far more than the JS
/// engine's cached literal does.
pub fn has_style_prop(el: &NodeRef<'_>, prop: &str) -> bool {
    let Some(style) = el.attr("style") else {
        return false;
    };
    style.split(';').any(|declaration| {
        declaration
            .trim_start()
            .strip_prefix(prop)
            .is_some_and(|rest| rest.trim_start().starts_with(':'))
    })
}

/// True when the element has a non-empty `class` attribute.
///
/// Upstream tests `el.getAttribute('class')` for truthiness, so `class=""` counts as no class.
fn has_class_attr(el: &NodeRef<'_>) -> bool {
    el.attr("class").is_some_and(|c| !c.is_empty())
}

/// Give classed SVG shapes a fallback fill and stroke when their CSS was left behind.
///
/// Does nothing unless at least one filled shape carries a class but no fill, which is the signal
/// that the styling came from a stylesheet that is no longer present -- and nothing at all when
/// the figure ships its own `<style>`. Text gets `currentColor`; gridline shapes get a faint
/// `currentColor` stroke; filled shapes get `fill="none"` plus, for open paths, a stroke.
pub fn apply_svg_fallback_styles(svg: &NodeRef<'_>) {
    if !Selection::from(*svg)
        .select_single_matcher(&STYLE_ELEMENT)
        .is_empty()
    {
        return;
    }

    // Descendants only, unlike the list `resolve_svg_colors` builds: the `<svg>` element itself
    // never gets a fallback fill, even when it carries a class.
    let all_els = Selection::from(*svg)
        .select_matcher(&ALL_ELEMENTS)
        .nodes()
        .to_vec();

    let has_unstyled = all_els.iter().any(|el| {
        SVG_FILLED_TAGS.contains(&tag_name(el).as_str())
            && has_class_attr(el)
            && closest_match(el, &NON_RENDERED).is_none()
            && !el.has_attr("fill")
            && !has_style_prop(el, "fill")
    });
    if !has_unstyled {
        return;
    }

    for el in &all_els {
        let tag = tag_name(el);
        let is_filled = SVG_FILLED_TAGS.contains(&tag.as_str());
        let is_stroke = SVG_STROKE_TAGS.contains(&tag.as_str());
        let is_text = SVG_TEXT_TAGS.contains(&tag.as_str());
        if !is_filled && !is_stroke && !is_text {
            continue;
        }
        if !has_class_attr(el) {
            continue;
        }
        // `closest` tests the element itself first, here as in the browser -- so a shape that
        // *is* a `<pattern>` would be skipped too. None of the tag sets above contains one.
        if closest_match(el, &NON_RENDERED).is_some() {
            continue;
        }

        if is_text {
            if !el.has_attr("fill") && !has_style_prop(el, "fill") {
                el.set_attr("fill", "currentColor");
            }
            continue;
        }

        // Both are read before anything is written, as upstream: `has_fill` must describe the
        // element as it arrived, not as the `fill="none"` below leaves it.
        let has_fill = el.attr("fill").is_some_and(|f| &*f != "none");
        let has_stroke_attr = el.has_attr("stroke") || has_style_prop(el, "stroke");

        if is_filled && !el.has_attr("fill") && !has_style_prop(el, "fill") {
            el.set_attr("fill", "none");
        }

        if !has_stroke_attr {
            if is_stroke {
                el.set_attr("stroke", "currentColor");
                if !el.has_attr("stroke-opacity") {
                    el.set_attr("stroke-opacity", GRIDLINE_STROKE_OPACITY);
                }
            } else if is_filled && !has_fill {
                // An unfilled shape is only visible if it is stroked, but a *closed* path that
                // was meant to be filled would gain an outline it never had, so `Z` opts out.
                // Note the test reads `d`, which only `<path>` has: an unfilled `<rect>` or
                // `<circle>` therefore always takes the stroke.
                let d = el.attr("d").unwrap_or_default();
                let is_closed = D_CLOSED.is_match(d.trim());
                if !is_closed {
                    el.set_attr("stroke", "currentColor");
                }
            }
        }
    }
}

/// Bake an element's Tailwind colour and typography classes into attributes and inline style.
///
/// `fill-*`/`stroke-*` become the matching presentation attribute, `text-[13px]` and the `font-*`
/// weights become inline style, and every token consumed is dropped from `class`. The attribute
/// is left exactly as it was, spacing included, when no token is recognised.
pub fn resolve_tailwind_classes(el: &NodeRef<'_>) {
    let Some(class_attr) = el.attr("class") else {
        return;
    };
    if class_attr.is_empty() {
        return;
    }

    let tokens: Vec<&str> = WHITESPACE.split(&class_attr).collect();
    let mut keep: Vec<&str> = Vec::new();
    let mut styles: Vec<String> = Vec::new();

    for &token in &tokens {
        if let Some(caps) = TW_COLOR_CLASS.captures(token) {
            // A colour outside the palette (`fill-brand-500`) falls through to the matchers below
            // and is ultimately kept, rather than being dropped as unresolvable.
            if let Some(hex) = tailwind_color(&caps[2], &caps[3]) {
                match caps.get(4) {
                    Some(opacity) => {
                        // The `[0-9]+` capture guarantees the parse; JavaScript's `parseInt`
                        // yields the same f64 for an all-digit string, and both languages print
                        // a float in shortest round-trip form (`1`, `0.5`, `0.05`).
                        let alpha = opacity.as_str().parse::<f64>().unwrap_or(f64::NAN) / 100.0;
                        let (r, g, b) = hex_channels(hex);
                        el.set_attr(&caps[1], &format!("rgba({r},{g},{b},{alpha})"));
                    }
                    None => el.set_attr(&caps[1], hex),
                }
                continue;
            }
        }

        if let Some(caps) = TW_SPECIAL_CLASS.captures(token) {
            el.set_attr(&caps[1], tailwind_special(&caps[2]));
            continue;
        }

        if let Some(caps) = TW_ARBITRARY.captures(token) {
            let value = &caps[1];
            // `text-[...]` is a font size *unless* it holds a colour, in which case upstream
            // keeps the class rather than emitting `font-size:#fff`.
            if !value.starts_with('#') && !value.starts_with("rgb") && !value.starts_with("hsl") {
                styles.push(format!("font-size:{value}"));
                continue;
            }
        }

        match token {
            "font-semibold" => {
                styles.push("font-weight:600".to_string());
                continue;
            }
            "font-bold" => {
                styles.push("font-weight:700".to_string());
                continue;
            }
            "font-medium" => {
                styles.push("font-weight:500".to_string());
                continue;
            }
            "font-mono" => {
                styles.push("font-family:monospace".to_string());
                continue;
            }
            _ => {}
        }

        keep.push(token);
    }

    // Nothing consumed means nothing was written above either, so the attribute is left alone.
    if keep.len() == tokens.len() {
        return;
    }

    if !keep.is_empty() {
        el.set_attr("class", &keep.join(" "));
    } else {
        el.remove_attr("class");
    }

    if !styles.is_empty() {
        let existing = el.attr("style").map(|s| s.to_string()).unwrap_or_default();
        let separator = if !existing.is_empty() && !existing.ends_with(';') {
            ";"
        } else {
            ""
        };
        el.set_attr(
            "style",
            &format!("{existing}{separator}{}", styles.join(";")),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dom_query::Document;

    /// Runs the whole pass over `<body>` and returns the serialized document.
    fn resolved(html: &str) -> String {
        let doc = Document::from(html);
        resolve_svg_colors(&doc.body().expect("body"));
        doc.html().to_string()
    }

    #[test]
    fn resolves_palette_variables_from_the_variable_name() {
        let html = resolved(
            r#"<body><svg><path fill="var(--color-amber-600)" stroke="var(--tw-sky-50)"/>
               </svg></body>"#,
        );
        assert!(html.contains(r##"fill="#d97706""##), "{html}");
        assert!(html.contains(r##"stroke="#f0f9ff""##), "{html}");
    }

    #[test]
    fn prefers_the_css_fallback_over_name_inference() {
        let html = resolved(
            r#"<body><svg><path fill="var(--color-amber-600, #123456)"/>
               <rect fill="var(--a, var(--b, red))"/></svg></body>"#,
        );
        assert!(
            html.contains(r##"fill="#123456""##),
            "the fallback wins: {html}"
        );
        // A nested fallback is rejected -- upstream does not recurse -- so the *name* `a` decides,
        // and it matches no bucket: the value degrades to currentColor rather than to `red`.
        assert!(html.contains(r#"fill="currentColor""#), "{html}");
    }

    #[test]
    fn semantic_buckets_are_tried_in_upstreams_order() {
        let html = resolved(
            r#"<body><svg><rect fill="var(--card-border)"/><line stroke="var(--divider)"/>
               <text fill="var(--text-muted)">t</text><circle fill="var(--sprocket)"/>
               <ellipse fill="var(--panel-white)"/></svg></body>"#,
        );
        // `--card-border` holds both keywords, and the background bucket is tested first, so it
        // is a surface. A port that tested borders first would answer `#ccc`.
        assert!(html.contains(r#"fill="Canvas""#), "{html}");
        assert!(html.contains(r##"stroke="#ccc""##), "{html}");
        assert!(html.contains(r##"fill="#888""##), "{html}");
        assert!(html.contains(r#"fill="currentColor""#), "{html}");
        assert!(html.contains(r##"fill="#fff""##), "{html}");
    }

    #[test]
    fn unwraps_light_dark_to_its_light_value() {
        let html = resolved(
            r#"<body><svg><path fill="light-dark(#fff, #000)"
               style="stroke: light-dark( red , blue )"/></svg></body>"#,
        );
        assert!(html.contains(r##"fill="#fff""##), "{html}");
        assert!(html.contains(r#"style="stroke: red""#), "{html}");
    }

    #[test]
    fn resolves_the_svg_element_itself_and_leaves_plain_colours_alone() {
        // Upstream prepends the `<svg>` to its descendant list here, unlike in the fallback pass.
        // A port built on `querySelectorAll('*')` alone would miss a root-level `fill`.
        let html = resolved(
            r##"<body><svg fill="var(--color-red-500)"><path fill="#abcdef" stroke="red"/>
               </svg></body>"##,
        );
        assert!(html.contains(r##"<svg fill="#ef4444""##), "{html}");
        assert!(html.contains(r##"fill="#abcdef""##), "untouched: {html}");
        assert!(html.contains(r#"stroke="red""#), "untouched: {html}");
    }

    #[test]
    fn resolves_every_variable_in_an_inline_style() {
        let html = resolved(
            r#"<body><svg><path style="fill:var(--color-blue-600);stroke:var(--x-white)"/>
               </svg></body>"#,
        );
        assert!(
            html.contains(r#"style="fill:#2563eb;stroke:#fff""#),
            "{html}"
        );
    }

    #[test]
    fn bakes_tailwind_colour_classes_into_attributes() {
        let html = resolved(
            r#"<body><svg><path class="fill-blue-500/50"/><rect class="stroke-black"/>
               <circle class="fill-current chart-dot"/><line class="fill-brand-500"/>
               </svg></body>"#,
        );
        assert!(html.contains(r#"fill="rgba(59,130,246,0.5)""#), "{html}");
        assert!(html.contains(r##"stroke="#000""##), "{html}");
        assert!(html.contains(r#"fill="currentColor""#), "{html}");
        assert!(
            html.contains(r#"class="chart-dot""#),
            "other tokens stay: {html}"
        );
        // Outside the palette, so no attribute is written and the class is kept verbatim.
        assert!(html.contains(r#"class="fill-brand-500""#), "{html}");
    }

    #[test]
    fn an_empty_field_from_the_split_keeps_an_empty_class_attribute() {
        // The case a naive port fails. JavaScript's `split(/\s+/)` on a leading space yields an
        // empty first field, which is kept, so `keep` is non-empty and upstream writes `class=""`
        // back instead of removing the attribute. `split_whitespace()` would drop the empty
        // field, take the `keep.is_empty()` branch and remove `class` outright -- and the empty
        // class then changes what the fallback pass below sees.
        let doc = Document::from(r#"<body><svg><path class=" fill-red-500"/></svg></body>"#);
        resolve_svg_colors(&doc.body().expect("body"));
        let html = doc.html().to_string();
        assert!(html.contains(r##"fill="#ef4444""##), "{html}");
        assert!(
            html.contains("class=\"\""),
            "the empty field survives: {html}"
        );
    }

    #[test]
    fn arbitrary_text_values_become_font_size_unless_they_are_colours() {
        let html = resolved(
            r#"<body><svg><text class="text-[13px] font-semibold" style="fill:red">a</text>
               <tspan class="text-[#fff]">b</tspan></svg></body>"#,
        );
        // The existing style has no trailing `;`, so upstream inserts one before appending.
        assert!(
            html.contains(r#"style="fill:red;font-size:13px;font-weight:600""#),
            "{html}"
        );
        assert!(
            html.contains(r#"class="text-[#fff]""#),
            "a colour is kept: {html}"
        );
    }

    #[test]
    fn applies_fallback_styles_once_a_classed_shape_has_lost_its_fill() {
        let html = resolved(
            r##"<body><svg><path class="area" d="M0 0 L10 10"/>
               <polyline class="grid" points="0,0 10,10"/><text class="label">hi</text>
               <circle class="dot" fill="#f00"/><rect d="M0 0"/></svg></body>"##,
        );
        assert!(
            html.contains(r#"d="M0 0 L10 10" fill="none" stroke="currentColor""#),
            "{html}"
        );
        assert!(
            html.contains(r#"stroke="currentColor" stroke-opacity="0.2""#),
            "gridlines are faint: {html}"
        );
        assert!(
            html.contains(r#"<text class="label" fill="currentColor""#),
            "{html}"
        );
        assert!(
            html.contains(r##"<circle class="dot" fill="#f00">"##),
            "as-is: {html}"
        );
        assert!(
            html.contains(r#"<rect d="M0 0">"#),
            "no class, no fallback: {html}"
        );
    }

    #[test]
    fn a_closed_path_is_filled_but_never_outlined() {
        let html = resolved(
            r#"<body><svg><path class="wedge" d="M0 0 L10 10 z "/>
               <path class="open" d="M0 0 L10 10"/></svg></body>"#,
        );
        assert!(
            html.contains(r#"d="M0 0 L10 10 z " fill="none">"#),
            "no stroke: {html}"
        );
        assert!(
            html.contains(r#"d="M0 0 L10 10" fill="none" stroke="currentColor""#),
            "{html}"
        );
    }

    #[test]
    fn fill_opacity_is_not_a_fill_declaration() {
        // `hasStyleProp` exists precisely to tell `fill:` from `fill-opacity:`. A port that
        // searched the style for `fill` would read this shape as already styled, which also means
        // the `hasUnstyled` gate would never open and the whole figure would go untouched.
        let html = resolved(
            r#"<body><svg><path class="a" style="fill-opacity:0.5;fill-rule:evenodd"
               d="M0 0"/></svg></body>"#,
        );
        assert!(html.contains(r#"fill="none""#), "{html}");
        assert!(html.contains(r#"stroke="currentColor""#), "{html}");
    }

    #[test]
    fn an_svg_with_its_own_style_element_is_left_alone() {
        let html = resolved(
            r#"<body><svg><style>.a{fill:red}</style><path class="a" d="M0 0"/></svg></body>"#,
        );
        assert!(!html.contains("fill="), "its own CSS still works: {html}");
    }

    #[test]
    fn shapes_inside_non_rendered_containers_are_skipped() {
        let html = resolved(
            r#"<body><svg><defs><path class="template" d="M0 0"/></defs>
               <clipPath id="c"><rect class="clip"/></clipPath>
               <path class="real" d="M0 0"/></svg></body>"#,
        );
        assert!(
            html.contains(r#"<path class="template" d="M0 0">"#),
            "{html}"
        );
        assert!(
            html.contains(r#"<rect class="clip">"#),
            "clipPath matches: {html}"
        );
        assert!(
            html.contains(r#"<path class="real" d="M0 0" fill="none""#),
            "{html}"
        );
    }

    #[test]
    fn the_gate_stays_shut_without_an_unstyled_filled_shape() {
        // Text and gridlines alone are not evidence that a stylesheet went missing, so nothing is
        // written -- not even the `<text>` fill that is unconditional once the gate does open.
        let html = resolved(
            r##"<body><svg><text class="label">hi</text><polyline class="grid" points="0,0"/>
               <path class="a" fill="#fff" d="M0 0"/></svg></body>"##,
        );
        assert!(!html.contains("currentColor"), "{html}");
        assert!(!html.contains("stroke-opacity"), "{html}");
    }

    #[test]
    fn has_style_prop_matches_upstreams_regex_field_for_field() {
        // The split stands in for `(?:^|;)\s*prop\s*:`, so it is worth pinning to the cases that
        // regex accepts and rejects: space before the property and before the colon are allowed,
        // a longer property name is not, and the match is case-sensitive as upstream's is.
        let doc = Document::from(
            r#"<body><p id="a" style="fill-opacity:0.5;fill-rule:evenodd"></p>
               <p id="b" style="color:red; fill :blue"></p><p id="c" style="FILL:red"></p>
               <p id="d"></p></body>"#,
        );
        let p = |id: &str| doc.select(id).nodes()[0];
        assert!(
            !has_style_prop(&p("#a"), "fill"),
            "fill-opacity is not fill"
        );
        assert!(has_style_prop(&p("#b"), "fill"));
        assert!(
            !has_style_prop(&p("#c"), "fill"),
            "upstream is case-sensitive"
        );
        assert!(
            !has_style_prop(&p("#d"), "fill"),
            "no style attribute at all"
        );
    }

    #[test]
    fn the_selectors_compile() {
        // The same guard the other passes carry: a selector this engine cannot parse would make
        // the pass silently inert, which is far harder to spot in extraction output than here.
        let bad =
            crate::dom::unsupported(["svg", "*", "style", "defs, clipPath, mask, pattern, marker"]);
        assert!(bad.is_empty(), "selectors that failed to compile: {bad:?}");
    }
}
