//! MathML rebuilt from a formula's rendering, for a page that carries no TeX and no MathML for it.
//!
//! Not upstream: [`crate::core::Divergences::convert_mathml`]'s maths rule reads these after the TeX the page wrote
//! and the MathML it shipped (`elements::math::get_latex_from_element`), and the MathML they return goes through the
//! same conversion as a page's own (`mathml_to_latex`). Four renderings are read:
//!
//! * KaTeX's HTML-only output (`output: 'html'`): `.katex-html` with no `.katex-mathml` beside it. Atoms carry their
//!   class (`mord`, `mbin`, `mrel`, `mop`, `mopen`, `mclose`, `mpunct`), glyphs their font (`mathnormal`, `mathbf`,
//!   `mathrm`, ...), and every stacked layout -- a fraction, a script, a root's index, an accent, limits -- is a
//!   `vlist` whose rows sit at a `top:` offset from a `pstrut`: KaTeX writes a fraction's denominator first, so the
//!   order the rows are read in is the offset's, never the markup's ([`katex_mathml`]).
//! * MathJax 3's SVG output with no assistive MathML: a `g[data-mml-node]` tree mirroring the MathML, each glyph a
//!   `use` or `path` whose `data-c` is its code point in hex ([`mathjax_svg_mathml`]).
//! * MathJax 2's HTML-CSS output (`span.math` under `span.MathJax`, every node a span classed by its MathML name, a
//!   script's place given by the `top:` of the span positioning it) and CommonHTML output (`span.mjx-math`, nodes
//!   classed `mjx-<name>`, a script's role by its `mjx-sub`/`mjx-sup` wrapper) ([`mathjax2_mathml`]).
//! * MathJax 3's CHTML glyphs, whose `mjx-c` is empty and draws its character from CSS: the code point is in its
//!   class (`mjx-c1D465`), decoded by [`mjx_c_char`] for `elements::math`'s own `mjx-*` rebuild.
//!
//! A rebuild is all or nothing: one holding no glyph, or a fraction, root, script or limit with an empty slot, is no
//! rebuild ([`Mml::complete`]), so the rule never writes `\frac{}{}` for a rendering it could not read; the formula
//! is then left as it came, its glyphs read as text.

use dom_query::NodeRef;
use regex::Regex;
use std::sync::LazyLock;

use crate::dom::{class_name, tag_name};

/// Nesting the walks below follow before they give up on a formula: real formulas nest an order of magnitude less,
/// and crawl markup that nests deeper must not reach the stack's end.
const MAX_DEPTH: usize = 256;

static TOP_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?:^|;)\s*top\s*:\s*(-?[0-9]*\.?[0-9]+)\s*em").unwrap());
static HEIGHT_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?:^|;)\s*height\s*:\s*(-?[0-9]*\.?[0-9]+)\s*em").unwrap());
static TRANSLATE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"translate\(\s*(-?[0-9]*\.?[0-9]+(?:e-?[0-9]+)?)(?:[\s,]+(-?[0-9]*\.?[0-9]+(?:e-?[0-9]+)?))?\s*\)")
        .unwrap()
});
static MATRIX_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"matrix\(([^)]*)\)").unwrap());

// --- the MathML a rebuild writes ------------------------------------------------------------------------------------

/// MathML being rebuilt: a token with its text, or an element with its children.
#[derive(Debug, Clone)]
pub(crate) enum Mml {
    Token {
        name: &'static str,
        text: String,
        variant: Option<&'static str>,
    },
    Node {
        name: &'static str,
        attrs: Vec<(&'static str, &'static str)>,
        kids: Vec<Mml>,
    },
}

impl Mml {
    fn node(name: &'static str, kids: Vec<Mml>) -> Mml {
        Mml::Node {
            name,
            attrs: Vec::new(),
            kids,
        }
    }

    /// One node for a slot that takes one: the node itself, or an `mrow` around several (or none).
    fn row(mut kids: Vec<Mml>) -> Mml {
        if kids.len() == 1 {
            kids.pop().unwrap()
        } else {
            Mml::node("mrow", kids)
        }
    }

    /// Whether a node named `name` is anywhere in the tree.
    fn holds(&self, name: &str) -> bool {
        match self {
            Mml::Token { name: own, .. } => *own == name,
            Mml::Node {
                name: own, kids, ..
            } => *own == name || kids.iter().any(|k| k.holds(name)),
        }
    }

    fn has_text(&self) -> bool {
        match self {
            Mml::Token { text, .. } => !text.trim().is_empty(),
            Mml::Node { kids, .. } => kids.iter().any(Mml::has_text),
        }
    }

    /// Whether every slot a structure needs holds a glyph: a fraction's two, a root's two, a square root's radicand,
    /// a script's script (its base may be empty, as `{}_{2.5}` is), limits and their base.
    pub(crate) fn complete(&self) -> bool {
        let Mml::Node { name, kids, .. } = self else {
            return true;
        };
        let filled = |i: usize| kids.get(i).is_some_and(Mml::has_text);
        let slots = match *name {
            "mfrac" | "mroot" | "munder" | "mover" => filled(0) && filled(1),
            "msqrt" => kids.iter().any(Mml::has_text),
            "msub" | "msup" => filled(1),
            "msubsup" => filled(1) && filled(2),
            "munderover" => filled(0) && filled(1) && filled(2),
            _ => true,
        };
        slots && kids.iter().all(Mml::complete)
    }

    fn write(&self, out: &mut String) {
        match self {
            Mml::Token {
                name,
                text,
                variant,
            } => {
                out.push('<');
                out.push_str(name);
                if let Some(variant) = variant {
                    out.push_str(" mathvariant=\"");
                    out.push_str(variant);
                    out.push('"');
                }
                out.push('>');
                out.push_str(&escape(text));
                out.push_str("</");
                out.push_str(name);
                out.push('>');
            }
            Mml::Node { name, attrs, kids } => {
                out.push('<');
                out.push_str(name);
                for (attr, value) in attrs {
                    out.push(' ');
                    out.push_str(attr);
                    out.push_str("=\"");
                    out.push_str(value);
                    out.push('"');
                }
                out.push('>');
                for kid in kids {
                    kid.write(out);
                }
                out.push_str("</");
                out.push_str(name);
                out.push('>');
            }
        }
    }
}

fn escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

/// A rebuilt formula as a `<math>`, or `None` when it holds no glyph or a structure misses a slot.
fn math_markup(kids: Vec<Mml>) -> Option<String> {
    let root = Mml::node("mrow", kids);
    if !root.has_text() || !root.complete() {
        return None;
    }
    let mut out = String::from(r#"<math xmlns="http://www.w3.org/1998/Math/MathML">"#);
    if let Mml::Node { kids, .. } = &root {
        for kid in kids {
            kid.write(&mut out);
        }
    }
    out.push_str("</math>");
    Some(out)
}

/// Whether rebuilt MathML markup holds a glyph and fills every slot its structures need, as [`Mml::complete`] asks
/// of a rebuild made here: for the `mjx-*` rebuild in `elements::math`, which writes markup directly.
pub(crate) fn mathml_complete(mathml: &str) -> bool {
    let doc = dom_query::Document::fragment(mathml);
    let root = doc.root();
    if root.text().trim().is_empty() {
        return false;
    }
    let complete = root.descendants_it().filter(|d| d.is_element()).all(|el| {
        let kids = el.element_children();
        let filled = |i: usize| kids.get(i).is_some_and(|k| !k.text().trim().is_empty());
        match tag_name(&el).as_str() {
            "mfrac" | "mroot" | "munder" | "mover" => filled(0) && filled(1),
            "msqrt" => !el.text().trim().is_empty(),
            "msub" | "msup" => filled(1),
            "msubsup" => filled(1) && filled(2),
            "munderover" => filled(0) && filled(1) && filled(2),
            _ => true,
        }
    });
    complete
}

/// The token a glyph run is: a number, an identifier (letters), an operator otherwise.
fn token_for(text: &str, variant: Option<&'static str>) -> Mml {
    let number = text
        .chars()
        .all(|c| c.is_ascii_digit() || c == '.' || c == ',')
        && text.chars().any(|c| c.is_ascii_digit());
    let name = if number {
        "mn"
    } else if text.chars().all(char::is_alphabetic) {
        "mi"
    } else {
        "mo"
    };
    Mml::Token {
        name,
        text: text.to_string(),
        variant: if name == "mi" { variant } else { None },
    }
}

/// The pieces a tall delimiter is drawn from (`⎛ ⎜ ⎝`), as the delimiter; a run of one delimiter as that one.
fn fold_stretchy(text: &str) -> String {
    let mapped: String = text
        .chars()
        .map(|c| match c {
            '⎛' | '⎜' | '⎝' => '(',
            '⎞' | '⎟' | '⎠' => ')',
            '⎡' | '⎢' | '⎣' => '[',
            '⎤' | '⎥' | '⎦' => ']',
            '⎧' | '⎨' | '⎩' | '⎪' => '{',
            '⎫' | '⎬' | '⎭' => '}',
            '∣' | '⏐' => '|',
            '‖' => '‖',
            _ => c,
        })
        .collect();
    let mut chars = mapped.chars();
    match chars.next() {
        Some(first)
            if "()[]{}|‖".contains(first)
                && mapped.chars().count() > 1
                && chars.all(|c| c == first) =>
        {
            first.to_string()
        }
        _ => mapped,
    }
}

/// A glyph run as text: the math alphabets folded, invisible operators dropped, tall-delimiter pieces joined, and
/// zero-width spaces gone.
fn glyph_text(raw: &str) -> String {
    let folded = crate::elements::math::normalize_math_glyphs(raw);
    let kept: String = folded
        .chars()
        .filter(|c| !matches!(*c, '\u{200b}' | '\u{200c}' | '\u{200d}' | '\u{feff}'))
        .collect();
    fold_stretchy(kept.trim())
}

fn classes(node: &NodeRef<'_>) -> Vec<String> {
    class_name(node)
        .split_ascii_whitespace()
        .map(str::to_string)
        .collect()
}

fn has(classes: &[String], name: &str) -> bool {
    classes.iter().any(|c| c == name)
}

fn em(re: &Regex, style: &str) -> Option<f64> {
    re.captures(style)
        .and_then(|caps| caps.get(1))
        .and_then(|m| m.as_str().parse().ok())
}

// --- MathJax 3 CHTML glyphs ---------------------------------------------------------------------------------------

/// The character a MathJax 3 CHTML `mjx-c` draws from CSS, read from its class: `mjx-c1D465` is U+1D465, `mjx-c2E`
/// a full stop. `None` when no class names a code point.
pub(crate) fn mjx_c_char(node: &NodeRef<'_>) -> Option<char> {
    class_name(node).split_ascii_whitespace().find_map(|token| {
        let hex = token.strip_prefix("mjx-c")?;
        if hex.is_empty() || hex.len() > 6 || !hex.chars().all(|c| c.is_ascii_hexdigit()) {
            return None;
        }
        char::from_u32(u32::from_str_radix(hex, 16).ok()?)
    })
}

// --- KaTeX's HTML ---------------------------------------------------------------------------------------------------

/// Atom classes, which decide a glyph's token.
const KATEX_ATOMS: [&str; 8] = [
    "mord", "mop", "mbin", "mrel", "mopen", "mclose", "mpunct", "minner",
];

/// Parts of KaTeX's layout that hold no glyph of the formula.
const KATEX_SKIP: [&str; 15] = [
    "strut",
    "pstrut",
    "vlist-s",
    "nulldelimiter",
    "mspace",
    "frac-line",
    "hide-tail",
    "tag",
    "newline",
    "katex-mathml",
    "overline-line",
    "underline-line",
    "rule",
    "vertical-separator",
    "arraycolsep",
];

/// A glyph's font class, as the `mathvariant` the converter writes as a command.
fn katex_variant(classes: &[String]) -> Option<Option<&'static str>> {
    for class in classes {
        let variant = match class.as_str() {
            "mathbf" | "textbf" => Some("bold"),
            "boldsymbol" => Some("bold-italic"),
            "mathbb" => Some("double-struck"),
            "mathcal" | "mathscr" => Some("script"),
            "mathfrak" => Some("fraktur"),
            "mathsf" | "textsf" => Some("sans-serif"),
            "mathtt" | "texttt" => Some("monospace"),
            "mathnormal" | "mathit" | "mathrm" | "textrm" | "mainrm" => None,
            _ => continue,
        };
        return Some(variant);
    }
    None
}

#[derive(Clone, Copy)]
struct KatexContext {
    atom: Option<&'static str>,
    variant: Option<&'static str>,
}

/// One row of a KaTeX `vlist`: where it sits (its `top:`, in em, more negative is higher; `None` for markup that
/// carries no `style`, as KaTeX's HTML copied without its styles does), its strut's height, and the row.
struct Row<'a> {
    top: Option<f64>,
    strut: f64,
    node: NodeRef<'a>,
}

impl Row<'_> {
    /// The row's height over the baseline: positive above it, negative below; `None` for a row not placed.
    fn rise(&self) -> Option<f64> {
        self.top.map(|top| -top - self.strut)
    }

    fn holds(&self, class: &str) -> bool {
        self.node.has_class(class)
            || self
                .node
                .descendants_it()
                .any(|d| d.is_element() && d.has_class(class))
    }
}

/// Whether every row is placed: else the readers fall back on KaTeX's markup order, which `makeVList` writes bottom to
/// top for a fraction, scripts, limits and accents, and top to bottom for an array's column.
fn placed<'r, 'a: 'r>(rows: impl IntoIterator<Item = &'r Row<'a>>) -> bool {
    let mut any = false;
    for row in rows {
        if row.top.is_none() {
            return false;
        }
        any = true;
    }
    any
}

/// The `vlist-t` directly under `node`.
fn vlist_table<'a>(node: &NodeRef<'a>) -> Option<NodeRef<'a>> {
    node.element_children()
        .into_iter()
        .find(|c| c.has_class("vlist-t"))
}

/// The rows of the `vlist` directly under `node`, in markup order.
fn vlist_rows<'a>(node: &NodeRef<'a>) -> Vec<Row<'a>> {
    let Some(table) = vlist_table(node) else {
        return Vec::new();
    };
    let Some(first) = table
        .element_children()
        .into_iter()
        .find(|c| c.has_class("vlist-r"))
    else {
        return Vec::new();
    };
    let Some(list) = first
        .element_children()
        .into_iter()
        .find(|c| c.has_class("vlist"))
    else {
        return Vec::new();
    };
    list.element_children()
        .into_iter()
        .map(|row| {
            let style = row.attr("style").map(|s| s.to_string()).unwrap_or_default();
            let strut = row
                .element_children()
                .into_iter()
                .find(|c| c.has_class("pstrut"))
                .and_then(|p| p.attr("style").and_then(|s| em(&HEIGHT_RE, &s)))
                .unwrap_or(0.0);
            Row {
                top: em(&TOP_RE, &style),
                strut,
                node: row,
            }
        })
        .collect()
}

/// The formula a row holds, its strut left out.
fn katex_row(row: &Row<'_>, ctx: KatexContext, depth: usize) -> Mml {
    Mml::row(katex_children(&row.node, ctx, depth))
}

/// A row holding a glyph of the formula, with the formula it holds.
struct GlyphRow<'a> {
    row: Row<'a>,
    formula: Mml,
}

/// The rows holding a glyph of the formula, each with the formula it holds, built once: a script's, a limit's or a
/// stack's rows are read for their glyphs and then placed, and building a row's formula for each read built every
/// script nested in it twice at each level above it (2^k builds for a tower of k exponents, 3^k for k stacks).
fn glyph_rows<'a>(node: &NodeRef<'a>, ctx: KatexContext, depth: usize) -> Vec<GlyphRow<'a>> {
    vlist_rows(node)
        .into_iter()
        .filter_map(|row| {
            let kids = katex_children(&row.node, ctx, depth);
            (!kids.is_empty()).then(|| GlyphRow {
                row,
                formula: Mml::row(kids),
            })
        })
        .collect()
}

/// The formulas of `rows` at the indices asked for, in the order asked; an index asked twice is `None` the second
/// time.
fn take_formulas<const N: usize>(
    rows: Vec<GlyphRow<'_>>,
    at: [Option<usize>; N],
) -> [Option<Mml>; N] {
    let mut formulas: Vec<Option<Mml>> = rows.into_iter().map(|g| Some(g.formula)).collect();
    at.map(|i| i.and_then(|i| formulas.get_mut(i).and_then(Option::take)))
}

/// MathML for KaTeX's HTML-only rendering of a formula: `el` is the `.katex-html`, or a `.katex` or wrapper holding
/// one. `None` when `el` holds no `.katex-html`, when KaTeX also wrote MathML (`.katex-mathml`, read elsewhere), when a
/// glyph sits outside every atom class (no KaTeX this reads), or when the rebuild is empty or misses a slot.
pub(crate) fn katex_mathml(el: &NodeRef<'_>) -> Option<String> {
    let html = if el.has_class("katex-html") {
        *el
    } else {
        el.descendants_it()
            .find(|d| d.is_element() && d.has_class("katex-html"))?
    };
    let katex = html
        .ancestors_it(None)
        .find(|a| a.has_class("katex"))
        .unwrap_or(html);
    if katex
        .descendants_it()
        .any(|d| d.is_element() && d.has_class("katex-mathml"))
    {
        return None;
    }
    let ctx = KatexContext {
        atom: None,
        variant: None,
    };
    let kids = katex_children(&html, ctx, 0);
    if kids.iter().any(|k| k.holds(UNREAD)) {
        return None;
    }
    math_markup(kids)
}

/// The node a KaTeX glyph outside every atom class becomes, which makes the rebuild none.
const UNREAD: &str = "merror";

/// The formula `parent`'s children make, in order: a `msupsub` takes the node before it as its base.
fn katex_children(parent: &NodeRef<'_>, ctx: KatexContext, depth: usize) -> Vec<Mml> {
    if depth > MAX_DEPTH {
        return Vec::new();
    }
    let mut out: Vec<Mml> = Vec::new();
    for child in parent.children() {
        if child.is_text() {
            let text = glyph_text(&child.text());
            if !text.is_empty() {
                out.push(match ctx.atom {
                    Some(_) => katex_token(&text, ctx),
                    None => Mml::node(UNREAD, Vec::new()),
                });
            }
            continue;
        }
        if !child.is_element() {
            continue;
        }
        if child.has_class("msupsub") {
            let base = out.pop().unwrap_or_else(|| Mml::node("mrow", Vec::new()));
            let scripted = katex_scripts(&child, base, ctx, depth);
            push_joining_digits(&mut out, scripted);
            continue;
        }
        if child.has_class("base") {
            // KaTeX breaks a formula into `.base` runs where a line may break, after a relation or a binary
            // operator: one formula, whose fences can open in one run and close in the next
            for node in katex_children(&child, ctx, depth + 1) {
                push_joining_digits(&mut out, node);
            }
            continue;
        }
        if let Some(node) = katex_node(&child, ctx, depth + 1) {
            push_joining_digits(&mut out, node);
        }
    }
    out
}

/// Push `node`, joining it to a number just before it: KaTeX writes `10^{-21}` as `1` and then `0` under the
/// script, and `12` beside a grouped digit as two runs, which the converter would write `1 0^{- 21}`.
fn push_joining_digits(out: &mut Vec<Mml>, node: Mml) {
    let Some(Mml::Token {
        name: "mn",
        text: before,
        ..
    }) = out.last()
    else {
        out.push(node);
        return;
    };
    let before = before.clone();
    match node {
        Mml::Token {
            name: "mn", text, ..
        } => {
            out.pop();
            out.push(Mml::Token {
                name: "mn",
                text: before + &text,
                variant: None,
            });
        }
        Mml::Node {
            name: name @ ("msup" | "msub" | "msubsup"),
            attrs,
            mut kids,
        } if matches!(kids.first(), Some(Mml::Token { name: "mn", .. })) => {
            out.pop();
            if let Some(Mml::Token { text, .. }) = kids.first_mut() {
                *text = before + text;
            }
            out.push(Mml::Node { name, attrs, kids });
        }
        other => out.push(other),
    }
}

fn katex_token(text: &str, ctx: KatexContext) -> Mml {
    match ctx.atom {
        Some("mbin" | "mrel" | "mopen" | "mclose" | "mpunct") => Mml::Token {
            name: "mo",
            text: text.to_string(),
            variant: None,
        },
        Some("mop") if !text.chars().all(char::is_alphabetic) => Mml::Token {
            name: "mo",
            text: text.to_string(),
            variant: None,
        },
        _ => token_for(text, ctx.variant),
    }
}

/// One element of KaTeX's rendering as one node, or `None` for layout.
fn katex_node(node: &NodeRef<'_>, ctx: KatexContext, depth: usize) -> Option<Mml> {
    if depth > MAX_DEPTH || tag_name(node) == "svg" {
        return None;
    }
    let names = classes(node);
    if names.iter().any(|c| KATEX_SKIP.contains(&c.as_str())) {
        return None;
    }
    let ctx = KatexContext {
        atom: KATEX_ATOMS
            .iter()
            .copied()
            .find(|atom| has(&names, atom))
            .or(ctx.atom),
        variant: katex_variant(&names).unwrap_or(ctx.variant),
    };
    if has(&names, "text") {
        let text = crate::elements::math::normalize_math_glyphs(&node.text());
        let text = text.trim();
        return (!text.is_empty()).then(|| Mml::Token {
            name: "mtext",
            text: text.to_string(),
            variant: None,
        });
    }
    if has(&names, "delimsizing") {
        // a tall delimiter, drawn whole or in pieces (`⎛ ⎜ ⎝`); one drawn as an SVG has no glyph
        let text = glyph_text(&node.text());
        if text.is_empty() {
            return None;
        }
        return Some(Mml::Token {
            name: "mo",
            text,
            variant: None,
        });
    }
    if has(&names, "mfrac") {
        return katex_fraction(node, ctx, depth);
    }
    if has(&names, "sqrt") {
        return katex_root(node, ctx, depth);
    }
    if has(&names, "accent") {
        return katex_accent(node, ctx, depth);
    }
    if has(&names, "op-limits") {
        return katex_limits(node, ctx, depth);
    }
    if has(&names, "overline") || has(&names, "underline") {
        let rows = vlist_rows(node);
        let base = rows
            .iter()
            .find(|r| !r.holds("overline-line") && !r.holds("underline-line"))?;
        let notation = if has(&names, "overline") {
            "top"
        } else {
            "bottom"
        };
        return Some(Mml::Node {
            name: "menclose",
            attrs: vec![("notation", notation)],
            kids: vec![katex_row(base, ctx, depth)],
        });
    }
    if has(&names, "mtable") {
        return katex_table(node, ctx, depth);
    }
    if vlist_table(node).is_some() {
        return katex_stack(node, ctx, depth);
    }
    let kids = katex_children(node, ctx, depth);
    if kids.is_empty() {
        None
    } else {
        Some(Mml::row(kids))
    }
}

/// `msupsub`: each row a superscript when it sits above the baseline, a subscript below it. Unplaced, two rows are
/// the subscript and then the superscript, and one row is a subscript when the list has depth (`vlist-t2`), as a
/// subscript's has, and a superscript otherwise.
fn katex_scripts(node: &NodeRef<'_>, base: Mml, ctx: KatexContext, depth: usize) -> Mml {
    let rows = glyph_rows(node, ctx, depth);
    let (sub, sup) = if placed(rows.iter().map(|g| &g.row)) {
        (
            rows.iter()
                .position(|g| g.row.rise().is_some_and(|h| h <= 0.0)),
            rows.iter()
                .position(|g| g.row.rise().is_some_and(|h| h > 0.0)),
        )
    } else {
        match rows.len() {
            1 if vlist_table(node).is_some_and(|t| t.has_class("vlist-t2")) => (Some(0), None),
            1 => (None, Some(0)),
            2 => (Some(0), Some(1)),
            _ => (None, None),
        }
    };
    match take_formulas(rows, [sub, sup]) {
        [Some(sub), Some(sup)] => Mml::node("msubsup", vec![base, sub, sup]),
        [None, Some(sup)] => Mml::node("msup", vec![base, sup]),
        [Some(sub), None] => Mml::node("msub", vec![base, sub]),
        // nothing to attach: the base stays as it is
        [None, None] => base,
    }
}

/// `mfrac`: the numerator is the highest row and the denominator the lowest, whatever order the markup writes them in
/// (KaTeX writes the denominator first); no fraction line is `\binom`'s and `\atop`'s zero-thickness bar.
fn katex_fraction(node: &NodeRef<'_>, ctx: KatexContext, depth: usize) -> Option<Mml> {
    let rows = vlist_rows(node);
    let line = rows.iter().any(|r| r.holds("frac-line"));
    let mut parts: Vec<&Row<'_>> = rows.iter().filter(|r| !r.holds("frac-line")).collect();
    if parts.len() != 2 {
        return None;
    }
    if parts.iter().all(|r| r.top.is_some()) {
        parts.sort_by(|a, b| a.top.unwrap_or(0.0).total_cmp(&b.top.unwrap_or(0.0)));
    } else {
        parts.reverse();
    }
    Some(Mml::Node {
        name: "mfrac",
        attrs: if line {
            Vec::new()
        } else {
            vec![("linethickness", "0")]
        },
        kids: vec![
            katex_row(parts[0], ctx, depth),
            katex_row(parts[1], ctx, depth),
        ],
    })
}

/// `sqrt`: the radicand is the row without the surd's drawing; an index, when there is one, sits in `.root`.
fn katex_root(node: &NodeRef<'_>, ctx: KatexContext, depth: usize) -> Option<Mml> {
    let rows = vlist_rows(node);
    let radicand = rows.iter().find(|r| !r.holds("hide-tail"))?;
    let radicand = katex_row(radicand, ctx, depth);
    let index = node
        .element_children()
        .into_iter()
        .find(|c| c.has_class("root"))
        .and_then(|root| {
            vlist_rows(&root)
                .into_iter()
                .next()
                .map(|r| katex_row(&r, ctx, depth))
        });
    Some(match index {
        Some(index) => Mml::node("mroot", vec![radicand, index]),
        None => Mml::node("msqrt", vec![radicand]),
    })
}

/// `accent`: the accent's glyph over its base, as the `mo` the converter writes as that accent (`^` as `\hat`, a bar
/// as `\bar`); an accent drawn as an SVG (`\vec`, `\widehat`) has no glyph, and the base is kept alone.
fn katex_accent(node: &NodeRef<'_>, ctx: KatexContext, depth: usize) -> Option<Mml> {
    let rows = vlist_rows(node);
    let base = rows.iter().find(|r| !r.holds("accent-body"))?;
    let base = katex_row(base, ctx, depth);
    let accent = rows
        .iter()
        .find(|r| r.holds("accent-body"))
        .map(|r| glyph_text(&r.node.text()))
        .unwrap_or_default();
    let accent = match accent.as_str() {
        "" => return Some(base),
        "ˆ" | "^" => "^",
        "ˉ" | "¯" => "¯",
        other => other,
    };
    Some(Mml::Node {
        name: "mover",
        attrs: vec![("accent", "true")],
        kids: vec![
            base,
            Mml::Token {
                name: "mo",
                text: accent.to_string(),
                variant: None,
            },
        ],
    })
}

/// `op-limits` and any other stack: the base is the row holding the operator (`op-symbol`, `mop`), else the one on the
/// baseline, else the middle one; the limits are the rows above and below it, by their offsets, or unplaced by
/// KaTeX's bottom-to-top order.
fn katex_limits(node: &NodeRef<'_>, ctx: KatexContext, depth: usize) -> Option<Mml> {
    katex_limit_rows(glyph_rows(node, ctx, depth))
}

/// [`katex_limits`] over rows already read.
fn katex_limit_rows(glyph_rows: Vec<GlyphRow<'_>>) -> Option<Mml> {
    if glyph_rows.is_empty() {
        return None;
    }
    let rows: Vec<&Row<'_>> = glyph_rows.iter().map(|g| &g.row).collect();
    let is_placed = placed(rows.iter().copied());
    let base_at = rows
        .iter()
        .position(|r| r.holds("op-symbol") || r.holds("mop"))
        .or_else(|| {
            is_placed.then(|| {
                (0..rows.len())
                    .min_by(|&a, &b| {
                        let h = |i: usize| rows[i].rise().unwrap_or(0.0).abs();
                        h(a).total_cmp(&h(b))
                    })
                    .unwrap_or(0)
            })
        })
        .unwrap_or(rows.len() / 2);
    let above = |i: usize| match (rows[i].rise(), rows[base_at].rise()) {
        (Some(h), Some(b)) if is_placed => h > b,
        _ => i > base_at,
    };
    let over = (0..rows.len())
        .filter(|&i| i != base_at && above(i))
        .min_by_key(|&i| i.abs_diff(base_at));
    let under = (0..rows.len())
        .filter(|&i| i != base_at && !above(i))
        .min_by_key(|&i| i.abs_diff(base_at));
    let [base_row, under, over] = take_formulas(glyph_rows, [Some(base_at), under, over]);
    let base_row = base_row?;
    Some(match (under, over) {
        (Some(under), Some(over)) => Mml::node("munderover", vec![base_row, under, over]),
        (Some(under), None) => Mml::node("munder", vec![base_row, under]),
        (None, Some(over)) => Mml::node("mover", vec![base_row, over]),
        (None, None) => base_row,
    })
}

/// Any other stack (`\overset`, `\stackrel`, `\underbrace`): one row is the formula; several are limits around the
/// row nearest the baseline.
fn katex_stack(node: &NodeRef<'_>, ctx: KatexContext, depth: usize) -> Option<Mml> {
    let mut rows = glyph_rows(node, ctx, depth);
    match rows.len() {
        0 => None,
        1 => rows.pop().map(|g| g.formula),
        _ => katex_limit_rows(rows),
    }
}

/// `mtable` (arrays, matrices, `cases`, `aligned`): a column a `col-align-*` span, its cells the rows of its vlist,
/// top to bottom.
fn katex_table(node: &NodeRef<'_>, ctx: KatexContext, depth: usize) -> Option<Mml> {
    let columns: Vec<Vec<Mml>> = node
        .element_children()
        .into_iter()
        .filter(|c| classes(c).iter().any(|n| n.starts_with("col-align-")))
        .map(|column| {
            let mut rows = vlist_rows(&column);
            if placed(&rows) {
                rows.sort_by(|a, b| a.top.unwrap_or(0.0).total_cmp(&b.top.unwrap_or(0.0)));
            }
            rows.iter().map(|r| katex_row(r, ctx, depth)).collect()
        })
        .collect();
    let height = columns.iter().map(Vec::len).max().unwrap_or(0);
    if height == 0 {
        return None;
    }
    let rows = (0..height)
        .map(|i| {
            Mml::node(
                "mtr",
                columns
                    .iter()
                    .map(|column| Mml::node("mtd", column.get(i).cloned().into_iter().collect()))
                    .collect(),
            )
        })
        .collect();
    Some(Mml::node("mtable", rows))
}

// --- MathJax: trees named by their MathML elements -------------------------------------------------------------------

/// The MathML elements a rendering's nodes are named by, and the name each is rebuilt as.
const MML_NAMES: [(&str, &str); 30] = [
    ("math", "mrow"),
    ("mrow", "mrow"),
    ("texatom", "mrow"),
    ("mstyle", "mrow"),
    ("mpadded", "mrow"),
    ("semantics", "mrow"),
    ("maction", "mrow"),
    ("merror", "mrow"),
    ("mfenced", "mrow"),
    ("menclose", "mrow"),
    ("mi", "mi"),
    ("mn", "mn"),
    ("mo", "mo"),
    ("mtext", "mtext"),
    ("ms", "mtext"),
    ("mspace", "mspace"),
    ("mphantom", "mphantom"),
    ("msub", "msub"),
    ("msup", "msup"),
    ("msubsup", "msubsup"),
    ("munder", "munder"),
    ("mover", "mover"),
    ("munderover", "munderover"),
    ("mfrac", "mfrac"),
    ("msqrt", "msqrt"),
    ("mroot", "mroot"),
    ("mtable", "mtable"),
    ("mtr", "mtr"),
    ("mlabeledtr", "mlabeledtr"),
    ("mtd", "mtd"),
];

fn mml_name(name: &str) -> Option<&'static str> {
    let lower = name.to_ascii_lowercase();
    MML_NAMES
        .iter()
        .find(|(from, _)| *from == lower)
        .map(|(_, to)| *to)
}

/// Which rendering a tree is.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Flavor {
    /// MathJax 3's SVG: `g[data-mml-node]`, glyphs as `data-c`.
    Svg,
    /// MathJax 2's HTML-CSS: spans classed `mi`, `mfrac`, ..., placed by `top:`.
    HtmlCss,
    /// MathJax 2's CommonHTML: spans classed `mjx-mi`, `mjx-mfrac`, ..., with role wrappers.
    CommonHtml,
}

/// A script's or a limit's role, as CommonHTML's wrappers name it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Role {
    Base,
    Sub,
    Sup,
    Numerator,
    Denominator,
    Over,
    Under,
    Index,
}

impl Flavor {
    fn name(self, node: &NodeRef<'_>) -> Option<&'static str> {
        if !node.is_element() {
            return None;
        }
        match self {
            Flavor::Svg => node.attr("data-mml-node").and_then(|n| mml_name(&n)),
            Flavor::HtmlCss => class_name(node).split_ascii_whitespace().find_map(mml_name),
            Flavor::CommonHtml => class_name(node)
                .split_ascii_whitespace()
                .find_map(|c| c.strip_prefix("mjx-").and_then(mml_name)),
        }
    }

    /// Subtrees that hold no node of the formula.
    fn skips(self, node: &NodeRef<'_>) -> bool {
        match self {
            Flavor::Svg => matches!(
                tag_name(node).as_str(),
                "defs" | "rect" | "title" | "desc" | "line"
            ),
            Flavor::HtmlCss => false,
            Flavor::CommonHtml => node.has_class("mjx-surd") || node.has_class("mjx-label"),
        }
    }

    /// A token's glyphs, as the page draws them.
    fn glyphs(self, token: &NodeRef<'_>) -> String {
        match self {
            Flavor::Svg => {
                let mut out = String::new();
                for node in std::iter::once(*token).chain(token.descendants_it()) {
                    if !node.is_element() {
                        continue;
                    }
                    if let Some(code) = node.attr("data-c") {
                        if let Some(c) = u32::from_str_radix(code.trim(), 16)
                            .ok()
                            .and_then(char::from_u32)
                        {
                            out.push(c);
                        }
                    } else if tag_name(&node) == "text" {
                        out.push_str(&node.text());
                    }
                }
                out
            }
            Flavor::HtmlCss | Flavor::CommonHtml => token.text().to_string(),
        }
    }

    /// How high `child` sits in `parent`, from the positions between them: a `top:` offset (higher is more
    /// negative), or an SVG `translate` (higher is more positive, the formula's `scale(1,-1)` having flipped y).
    fn rise(self, child: &NodeRef<'_>, parent: &NodeRef<'_>) -> Option<f64> {
        let mut total = None;
        let mut node = Some(*child);
        while let Some(current) = node {
            if current.id == parent.id {
                break;
            }
            let step = match self {
                Flavor::Svg => current.attr("transform").and_then(|t| svg_rise(&t)),
                Flavor::HtmlCss => current
                    .attr("style")
                    .and_then(|s| em(&TOP_RE, &s))
                    .map(|top| -top),
                Flavor::CommonHtml => None,
            };
            if let Some(step) = step {
                total = Some(total.unwrap_or(0.0) + step);
                if self == Flavor::HtmlCss {
                    // HTML-CSS positions a box once, in the span right around it.
                    break;
                }
            }
            node = current.parent().filter(|p| p.is_element());
        }
        total
    }

    fn role(self, child: &NodeRef<'_>, parent: &NodeRef<'_>) -> Option<Role> {
        if self != Flavor::CommonHtml {
            return None;
        }
        let mut node = Some(*child);
        while let Some(current) = node {
            if current.id == parent.id {
                return None;
            }
            for (class, role) in [
                ("mjx-base", Role::Base),
                ("mjx-op", Role::Base),
                ("mjx-sub", Role::Sub),
                ("mjx-sup", Role::Sup),
                ("mjx-numerator", Role::Numerator),
                ("mjx-denominator", Role::Denominator),
                ("mjx-over", Role::Over),
                ("mjx-under", Role::Under),
                ("mjx-root", Role::Index),
            ] {
                if current.has_class(class) {
                    return Some(role);
                }
            }
            node = current.parent().filter(|p| p.is_element());
        }
        None
    }
}

/// The y an SVG `transform` moves its element by: a `translate`'s second value, a `matrix`'s sixth.
fn svg_rise(transform: &str) -> Option<f64> {
    if let Some(caps) = TRANSLATE_RE.captures(transform) {
        return Some(
            caps.get(2)
                .and_then(|m| m.as_str().parse().ok())
                .unwrap_or(0.0),
        );
    }
    let caps = MATRIX_RE.captures(transform)?;
    let values: Vec<f64> = caps[1]
        .split(|c: char| c == ',' || c.is_whitespace())
        .filter(|s| !s.is_empty())
        .filter_map(|s| s.parse().ok())
        .collect();
    values.get(5).copied()
}

/// A rebuilt child, with where it sits and the role its wrapper gives it.
struct Part {
    mml: Mml,
    rise: Option<f64>,
    role: Option<Role>,
}

/// The nodes nearest under `node` that are named, in order, each rebuilt.
fn named_parts(flavor: Flavor, node: &NodeRef<'_>, depth: usize) -> Vec<Part> {
    let mut out = Vec::new();
    let mut stack: Vec<NodeRef<'_>> = node.element_children().into_iter().rev().collect();
    while let Some(child) = stack.pop() {
        if flavor.skips(&child) {
            continue;
        }
        if flavor.name(&child).is_some() {
            if let Some(mml) = named_node(flavor, &child, depth + 1) {
                out.push(Part {
                    mml,
                    rise: flavor.rise(&child, node),
                    role: flavor.role(&child, node),
                });
            }
            continue;
        }
        stack.extend(child.element_children().into_iter().rev());
    }
    out
}

fn is_surd(mml: &Mml) -> bool {
    matches!(mml, Mml::Token { text, .. } if text == "√")
}

/// One named node rebuilt, or `None` for one that draws nothing (a space, a phantom, an empty token).
fn named_node(flavor: Flavor, node: &NodeRef<'_>, depth: usize) -> Option<Mml> {
    if depth > MAX_DEPTH {
        return None;
    }
    let name = flavor.name(node)?;
    match name {
        "mi" | "mn" | "mo" | "mtext" => {
            let text = glyph_text(&flavor.glyphs(node));
            if text.is_empty() {
                return None;
            }
            let name = if name == "mi" && text.chars().all(|c| c.is_ascii_digit()) {
                "mn"
            } else {
                name
            };
            Some(Mml::Token {
                name,
                text,
                variant: None,
            })
        }
        "mspace" | "mphantom" => None,
        "mfrac" => {
            let parts = named_parts(flavor, node, depth);
            let (num, den) = pick_two(parts, Role::Numerator, Role::Denominator)?;
            Some(Mml::node("mfrac", vec![num, den]))
        }
        "msqrt" => {
            let kids: Vec<Mml> = named_parts(flavor, node, depth)
                .into_iter()
                .map(|p| p.mml)
                .filter(|m| !is_surd(m))
                .collect();
            Some(Mml::node("msqrt", vec![Mml::row(kids)]))
        }
        "mroot" => {
            let parts: Vec<Part> = named_parts(flavor, node, depth)
                .into_iter()
                .filter(|p| !is_surd(&p.mml))
                .collect();
            let (index, base): (Vec<Part>, Vec<Part>) = if flavor == Flavor::CommonHtml {
                parts.into_iter().partition(|p| p.role == Some(Role::Index))
            } else {
                // the index is drawn small and raised: the highest part
                let top = parts
                    .iter()
                    .enumerate()
                    .filter_map(|(i, p)| p.rise.map(|r| (i, r)))
                    .max_by(|a, b| a.1.total_cmp(&b.1))
                    .map(|(i, _)| i)
                    .unwrap_or(parts.len().saturating_sub(1));
                let mut parts = parts;
                if parts.is_empty() {
                    return None;
                }
                let index = parts.remove(top);
                (vec![index], parts)
            };
            Some(Mml::node(
                "mroot",
                vec![
                    Mml::row(base.into_iter().map(|p| p.mml).collect()),
                    Mml::row(index.into_iter().map(|p| p.mml).collect()),
                ],
            ))
        }
        "msub" | "msup" | "msubsup" => scripts(flavor, name, named_parts(flavor, node, depth)),
        "munder" | "mover" | "munderover" => limits(flavor, name, named_parts(flavor, node, depth)),
        "mtable" | "mtr" | "mtd" => {
            let kids = named_parts(flavor, node, depth)
                .into_iter()
                .map(|p| p.mml)
                .collect();
            Some(Mml::node(
                name,
                if name == "mtd" {
                    vec![Mml::row(kids)]
                } else {
                    kids
                },
            ))
        }
        "mlabeledtr" => {
            // the label is the first cell; the equation is the rest
            let mut kids: Vec<Mml> = named_parts(flavor, node, depth)
                .into_iter()
                .map(|p| p.mml)
                .collect();
            if flavor != Flavor::CommonHtml && !kids.is_empty() {
                kids.remove(0);
            }
            Some(Mml::node("mtr", kids))
        }
        _ => {
            let kids: Vec<Mml> = named_parts(flavor, node, depth)
                .into_iter()
                .map(|p| p.mml)
                .collect();
            (!kids.is_empty()).then(|| Mml::row(kids))
        }
    }
}

/// Two parts in the order a fraction takes them: by role, else the higher first when both are placed, else as they
/// came.
fn pick_two(parts: Vec<Part>, first: Role, second: Role) -> Option<(Mml, Mml)> {
    if parts.len() != 2 {
        return None;
    }
    let mut parts = parts;
    let swap = match (parts[0].role, parts[1].role, parts[0].rise, parts[1].rise) {
        (Some(a), Some(b), _, _) if a == second && b == first => true,
        (Some(_), Some(_), _, _) => false,
        (_, _, Some(a), Some(b)) => b > a,
        _ => false,
    };
    if swap {
        parts.swap(0, 1);
    }
    let second = parts.pop()?.mml;
    let first = parts.pop()?.mml;
    Some((first, second))
}

/// A base and its scripts: CommonHTML names each script's role; HTML-CSS and SVG place a superscript above the base
/// and a subscript below it. HTML-CSS names every script node `msubsup`, so an unplaced script there is no rebuild.
fn scripts(flavor: Flavor, name: &'static str, parts: Vec<Part>) -> Option<Mml> {
    let mut parts = parts.into_iter();
    let base = parts.next()?;
    let base_rise = base.rise.unwrap_or(0.0);
    let (mut sub, mut sup) = (None, None);
    for part in parts {
        let is_sup = match (part.role, part.rise) {
            (Some(Role::Sup), _) => true,
            (Some(Role::Sub), _) => false,
            (_, Some(rise)) => rise > base_rise,
            _ if flavor == Flavor::HtmlCss => return None,
            _ => match name {
                "msup" => true,
                "msub" => false,
                // MathML's order, which SVG keeps: the subscript first
                _ => sub.is_some(),
            },
        };
        if is_sup {
            sup.get_or_insert(part.mml);
        } else {
            sub.get_or_insert(part.mml);
        }
    }
    let base = base.mml;
    Some(match (sub, sup) {
        (Some(sub), Some(sup)) => Mml::node("msubsup", vec![base, sub, sup]),
        (Some(sub), None) => Mml::node("msub", vec![base, sub]),
        (None, Some(sup)) => Mml::node("msup", vec![base, sup]),
        (None, None) => base,
    })
}

/// An operator and its limits: by role, else by height (the limit above the base over it, the one below under it),
/// else in MathML's order.
fn limits(flavor: Flavor, name: &'static str, parts: Vec<Part>) -> Option<Mml> {
    if parts.is_empty() {
        return None;
    }
    let mut base_at = parts
        .iter()
        .position(|p| p.role == Some(Role::Base))
        .unwrap_or(0);
    if flavor != Flavor::CommonHtml && parts.len() == 3 && parts.iter().all(|p| p.rise.is_some()) {
        // the middle one in height
        let mut order: Vec<usize> = (0..3).collect();
        order.sort_by(|&a, &b| parts[a].rise.unwrap().total_cmp(&parts[b].rise.unwrap()));
        base_at = order[1];
    }
    let mut parts = parts;
    let base = parts.remove(base_at);
    let base_rise = base.rise.unwrap_or(0.0);
    let (mut under, mut over) = (None, None);
    for (i, part) in parts.into_iter().enumerate() {
        let is_over = match (part.role, part.rise) {
            (Some(Role::Over), _) => true,
            (Some(Role::Under), _) => false,
            (_, Some(rise)) => rise > base_rise,
            _ => match name {
                "mover" => true,
                "munder" => false,
                _ => i == 1,
            },
        };
        if is_over {
            over.get_or_insert(part.mml);
        } else {
            under.get_or_insert(part.mml);
        }
    }
    let base = base.mml;
    Some(match (under, over) {
        (Some(u), Some(o)) => Mml::node("munderover", vec![base, u, o]),
        (Some(u), None) => Mml::node("munder", vec![base, u]),
        (None, Some(o)) => Mml::node("mover", vec![base, o]),
        (None, None) => base,
    })
}

/// MathML for MathJax 3's SVG rendering of a formula, from its `g[data-mml-node]` tree and each glyph's `data-c`:
/// `el` is the `<svg>`, or an `mjx-container` or wrapper holding one. `None` when there is no such tree, or the
/// rebuild is empty or misses a slot (a glyph drawn as a bare `path` with no `data-c` has no text).
pub(crate) fn mathjax_svg_mathml(el: &NodeRef<'_>) -> Option<String> {
    let root = std::iter::once(*el)
        .chain(el.descendants_it())
        .find(|d| d.is_element() && d.attr("data-mml-node").is_some_and(|n| &*n == "math"))
        .or_else(|| {
            el.descendants_it()
                .find(|d| d.is_element() && d.has_attr("data-mml-node"))
        })?;
    let mml = named_node(Flavor::Svg, &root, 0)?;
    math_markup(vec![mml])
}

/// MathML for MathJax 2's HTML-CSS (`span.math`) or CommonHTML (`span.mjx-math`) rendering of a formula: `el` is the
/// frame (`span.MathJax`, `span.MathJax_CHTML`) or a wrapper holding one. `None` when there is no such rendering, or
/// the rebuild is empty, misses a slot, or cannot tell a subscript from a superscript.
pub(crate) fn mathjax2_mathml(el: &NodeRef<'_>) -> Option<String> {
    let nodes = || std::iter::once(*el).chain(el.descendants_it());
    if let Some(root) = nodes().find(|d| d.is_element() && d.has_class("mjx-math")) {
        let mml = named_node(Flavor::CommonHtml, &root, 0)?;
        return math_markup(vec![mml]);
    }
    let root = nodes().find(|d| d.is_element() && d.has_class("math") && tag_name(d) == "span")?;
    let mml = named_node(Flavor::HtmlCss, &root, 0)?;
    math_markup(vec![mml])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::elements::mathml_to_latex::mathml_to_latex;
    use dom_query::Document;

    fn first<'a>(doc: &'a Document, selector: &str) -> NodeRef<'a> {
        doc.select(selector).nodes()[0]
    }

    fn tex(mathml: Option<String>) -> String {
        mathml_to_latex(&mathml.expect("a rebuild")).expect("a conversion")
    }

    /// A KaTeX vlist row: its `top:`, a strut, and what it holds.
    fn row(top: &str, strut: &str, inner: &str) -> String {
        format!(
            r#"<span style="top:{top}em;"><span class="pstrut" style="height:{strut}em;"></span>{inner}</span>"#
        )
    }

    fn vlist(rows: &[String]) -> String {
        format!(
            r#"<span class="vlist-t vlist-t2"><span class="vlist-r"><span class="vlist" style="height:1em;">{}</span><span class="vlist-s">&#8203;</span></span><span class="vlist-r"><span class="vlist"><span></span></span></span></span>"#,
            rows.concat()
        )
    }

    fn katex(html: &str) -> String {
        format!(
            r#"<span class="katex"><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:1em;"></span>{html}</span></span></span>"#
        )
    }

    /// KaTeX writes a fraction's denominator first; the rows' offsets put the numerator back on top.
    #[test]
    fn a_katex_fraction_is_read_top_to_bottom_whatever_its_markup_order() {
        let frac = format!(
            r#"<span class="mord"><span class="mopen nulldelimiter"></span><span class="mfrac">{}</span><span class="mclose nulldelimiter"></span></span>"#,
            vlist(&[
                row(
                    "-2.655",
                    "3",
                    r#"<span class="mord"><span class="mord mathnormal">b</span><span class="mbin">−</span><span class="mord mathnormal">a</span></span>"#
                ),
                row(
                    "-3.23",
                    "3",
                    r#"<span class="frac-line" style="border-bottom-width:0.04em;"></span>"#
                ),
                row("-3.4461", "3", r#"<span class="mord">1</span>"#),
            ])
        );
        let doc = Document::from(katex(&frac).as_str());
        assert_eq!(
            tex(katex_mathml(&first(&doc, ".katex"))),
            r"\frac{1}{b - a}"
        );
    }

    /// A script above the baseline is a superscript and one below it a subscript; both make `msubsup`, and the base
    /// is the node before the scripts.
    #[test]
    fn katex_scripts_are_placed_by_their_height() {
        let scripts = |rows: &[String]| {
            format!(
                r#"<span class="mord"><span class="mord mathnormal">x</span><span class="msupsub">{}</span></span>"#,
                vlist(rows)
            )
        };
        let sup = row("-3.063", "2.7", r#"<span class="mord mtight">2</span>"#);
        let sub = row(
            "-2.55",
            "2.7",
            r#"<span class="mord mathnormal mtight">i</span>"#,
        );
        for (rows, want) in [
            (vec![sup.clone()], "x^{2}"),
            (vec![sub.clone()], "x_{i}"),
            (vec![sub, sup], "x_{i}^{2}"),
        ] {
            let doc = Document::from(katex(&scripts(&rows)).as_str());
            assert_eq!(tex(katex_mathml(&first(&doc, ".katex"))), want);
        }
    }

    /// Operators, relations, fences and a root with its index, as KaTeX's atoms and `sqrt` write them.
    #[test]
    fn katex_atoms_and_roots_rebuild() {
        let root = format!(
            r#"<span class="mord sqrt"><span class="root"><span class="vlist-t"><span class="vlist-r"><span class="vlist">{}</span></span></span></span>{}</span>"#,
            row("-2.43", "2.5", r#"<span class="mord mtight">3</span>"#),
            vlist(&[
                row(
                    "-3",
                    "3",
                    r#"<span class="mord" style="padding-left:0.833em;"><span class="mord mathnormal">y</span></span>"#
                ),
                row(
                    "-2.9",
                    "3",
                    r#"<span class="hide-tail"><svg><path d="M0 0"></path></svg></span>"#
                ),
            ])
        );
        let html = format!(
            r#"<span class="mopen">(</span><span class="mord mathnormal">x</span><span class="mspace"></span><span class="mrel">≤</span><span class="mspace"></span>{root}<span class="mclose">)</span>"#
        );
        let doc = Document::from(katex(&html).as_str());
        let out = tex(katex_mathml(&first(&doc, ".katex")));
        assert_eq!(out, r"\left(x \leq \sqrt[3]{y}\right)");
    }

    /// KaTeX that also wrote MathML is read from its MathML, not rebuilt; a rendering of nothing is no rebuild.
    #[test]
    fn katex_with_mathml_or_without_glyphs_is_not_rebuilt() {
        let doc = Document::from(
            r#"<span class="katex"><span class="katex-mathml"><math><mi>x</mi></math></span><span class="katex-html"><span class="base"><span class="mord mathnormal">x</span></span></span></span>"#,
        );
        assert!(katex_mathml(&first(&doc, ".katex")).is_none());
        let empty = Document::from(katex(r#"<span class="strut"></span>"#).as_str());
        assert!(katex_mathml(&first(&empty, ".katex")).is_none());
    }

    /// A fraction whose numerator draws no glyph is no rebuild: never `\frac{}{b}`.
    #[test]
    fn a_rebuild_missing_a_slot_is_no_rebuild() {
        let frac = format!(
            r#"<span class="mfrac">{}</span>"#,
            vlist(&[
                row("-2.655", "3", r#"<span class="mord mathnormal">b</span>"#),
                row("-3.23", "3", r#"<span class="frac-line"></span>"#),
                row("-3.4461", "3", r#"<span class="mord"></span>"#),
            ])
        );
        let doc = Document::from(katex(&frac).as_str());
        assert!(katex_mathml(&first(&doc, ".katex")).is_none());
    }

    /// MathJax 3's SVG: each glyph's `data-c` is its code point, the math alphabets fold, a subscript sits below its
    /// base and the square root's surd is no glyph of the radicand.
    #[test]
    fn mathjax_svg_rebuilds_from_data_mml_node_and_data_c() {
        let doc = Document::from(concat!(
            r#"<svg><defs><path id="g1" d="M0 0"></path></defs><g transform="scale(1,-1)"><g data-mml-node="math">"#,
            r##"<g data-mml-node="msub"><g data-mml-node="mi"><use data-c="1D440" xlink:href="#g1"></use></g>"##,
            r#"<g data-mml-node="mn" transform="translate(1003,-150) scale(0.707)"><use data-c="30"></use></g></g>"#,
            r#"<g data-mml-node="mo" transform="translate(1500,0)"><use data-c="3D"></use></g>"#,
            r#"<g data-mml-node="msqrt" transform="translate(2000,0)"><g transform="translate(853,0)">"#,
            r#"<g data-mml-node="mi"><path data-c="1D465" d="M0 0"></path></g></g>"#,
            r#"<g data-mml-node="mo" transform="translate(0,-25)"><use data-c="221A"></use></g><rect></rect></g>"#,
            r#"</g></g></svg>"#
        ));
        assert_eq!(
            tex(mathjax_svg_mathml(&first(&doc, "svg"))),
            r"M_{0} = \sqrt{x}"
        );
        let glyphless = Document::from(
            r#"<svg><g data-mml-node="math"><g data-mml-node="mi"><path d="M0 0"></path></g></g></svg>"#,
        );
        assert!(mathjax_svg_mathml(&first(&glyphless, "svg")).is_none());
    }

    /// MathJax 2's HTML-CSS: a script raised above its base (a more negative `top:`) is a superscript.
    #[test]
    fn mathjax2_html_css_scripts_are_placed_by_their_top() {
        let doc = Document::from(concat!(
            r#"<span class="MathJax"><nobr><span class="math"><span><span class="mrow">"#,
            r#"<span class="mn">15</span><span class="mo">÷</span>"#,
            r#"<span class="msubsup"><span style="display:inline-block;position:relative;">"#,
            r#"<span style="position: absolute; top: -2.206em; left: 0em;"><span class="mi">y</span></span>"#,
            r#"<span style="position: absolute; top: -2.637em; left: 0.541em;"><span class="mn">2</span></span>"#,
            r#"</span></span></span></span></span></nobr></span>"#
        ));
        assert_eq!(
            tex(mathjax2_mathml(&first(&doc, ".MathJax"))),
            r"15 \div y^{2}"
        );
        // without positions, HTML-CSS's `msubsup` cannot say which script it is: no rebuild
        let unplaced = Document::from(
            r#"<span class="MathJax"><span class="math"><span class="msubsup"><span class="mi">s</span><span class="mn">0</span></span></span></span>"#,
        );
        assert!(mathjax2_mathml(&first(&unplaced, ".MathJax")).is_none());
    }

    /// MathJax 2's CommonHTML names each part's role: numerator, denominator, base and subscript.
    #[test]
    fn mathjax2_common_html_rebuilds_by_role() {
        let doc = Document::from(concat!(
            r#"<span class="mjx-chtml MathJax_CHTML"><span class="mjx-math"><span class="mjx-mrow">"#,
            r#"<span class="mjx-mfrac"><span class="mjx-box"><span class="mjx-numerator"><span class="mjx-mn"><span class="mjx-char">1</span></span></span>"#,
            r#"<span class="mjx-denominator"><span class="mjx-msubsup"><span class="mjx-base"><span class="mjx-mi"><span class="mjx-char">x</span></span></span>"#,
            r#"<span class="mjx-sub"><span class="mjx-mn"><span class="mjx-char">2</span></span></span></span></span></span></span>"#,
            r#"</span></span></span>"#
        ));
        assert_eq!(
            tex(mathjax2_mathml(&first(&doc, ".MathJax_CHTML"))),
            r"\frac{1}{x_{2}}"
        );
    }

    #[test]
    fn an_mjx_c_class_names_its_code_point() {
        let doc = Document::from(
            r#"<mjx-c class="mjx-c1D465 TEX-I"></mjx-c><mjx-c class="mjx-c2E"></mjx-c><mjx-c class="mjx-cell"></mjx-c>"#,
        );
        let glyphs: Vec<Option<char>> =
            doc.select("mjx-c").nodes().iter().map(mjx_c_char).collect();
        assert_eq!(glyphs, vec![Some('\u{1D465}'), Some('.'), None]);
    }

    /// A tower of 40 exponents, and one of 40 stacks, rebuilds in time: each row's formula is built once, where
    /// reading a row for its glyphs and then for its formula built every level above it twice, or three times for a
    /// stack (2^40 and 3^40 builds; a page's tower of 25 ran to its deadline).
    #[test]
    fn nested_scripts_and_stacks_rebuild_in_time() {
        let mut tower = r#"<span class="mord mathnormal mtight">x</span>"#.to_string();
        let mut stacks = r#"<span class="mord mathnormal">y</span>"#.to_string();
        for _ in 0..40 {
            tower = format!(
                r#"<span class="mord"><span class="mord mathnormal">x</span><span class="msupsub">{}</span></span>"#,
                vlist(&[row("-3.063", "2.7", &tower)])
            );
            stacks = format!(
                r#"<span class="mord">{}</span>"#,
                vlist(&[
                    row("-3", "3", &stacks),
                    row("-3.5", "3", r#"<span class="mord mathnormal">a</span>"#),
                ])
            );
        }
        for (html, node, want) in [(tower, "<msup>", 40), (stacks, "<mover>", 40)] {
            let (sent, got) = std::sync::mpsc::channel();
            std::thread::spawn(move || {
                let doc = Document::from(katex(&html).as_str());
                // the receiver is gone once the bound has passed: nothing to tell it then
                let _ = sent.send(katex_mathml(&first(&doc, ".katex")));
            });
            let mathml = got
                .recv_timeout(std::time::Duration::from_secs(10))
                .unwrap_or_else(|_| panic!("the rebuild of 40 nested {node} took over 10 s"))
                .expect("a rebuild");
            assert_eq!(mathml.matches(node).count(), want, "{mathml}");
        }
    }
}
