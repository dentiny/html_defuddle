//! Port of the orchestration in `src/defuddle.ts`.
//!
//! Two layers, as upstream: [`parse_internal`] is one full run of the extraction pipeline, and
//! [`parse`] is the *retry ladder* that runs it repeatedly with progressively weaker filters
//! whenever the result comes back too thin.
//!
//! All five rungs are ported, as is the schema.org narrowing inside
//! `findMainContent`; the passes some rungs switch off are not all ported yet, so a
//! few flags are still inert. See the crate README for the roadmap.

use dom_query::{Document, Matcher, NodeId, NodeRef};
use std::cell::OnceCell;
use std::collections::HashMap;
use std::hash::BuildHasherDefault;
use std::sync::LazyLock;

use crate::constants::{ENTRY_POINT_ELEMENTS, HIDDEN_EXACT_SKIP_SELECTOR};
use crate::dom::{
    class_name, compile, count_html_words, count_words, element_names_any, tag_name, FxHasher,
};
use crate::removals;
use crate::removals::scoring::{EntryTable, ScoreIndex};

/// Entry-point selectors paired with their index, which is their priority: earlier is better.
/// Compiled once per process.
static ENTRY_POINTS: LazyLock<Vec<(usize, Matcher)>> = LazyLock::new(|| {
    ENTRY_POINT_ELEMENTS
        .iter()
        .enumerate()
        .filter_map(|(i, s)| compile(s).map(|m| (i, m)))
        .collect()
});

/// [`ENTRY_POINTS`]' selectors indexed by subject, matched in the walk that indexes the document
/// for scoring, each element tried against only the entry points it could match.
static ENTRY_TABLE: LazyLock<Option<EntryTable>> = LazyLock::new(|| {
    let selectors: Vec<&str> = ENTRY_POINTS
        .iter()
        .map(|(i, _)| ENTRY_POINT_ELEMENTS[*i])
        .collect();
    EntryTable::new(&selectors)
});

static HIDDEN_SKIP: LazyLock<Option<Matcher>> =
    LazyLock::new(|| compile(HIDDEN_EXACT_SKIP_SELECTOR));

/// Characters that make a class name invalid inside a selector (Tailwind utilities like
/// `sm:pt-[131px]`). Mirrors upstream's `UNSAFE_CSS_CLASS_RE`.
const UNSAFE_CSS_CLASS: [char; 9] = [':', '[', ']', '(', ')', '#', '>', '~', '+'];

/// Which filters a single pipeline run applies.
///
/// Every filter is on by default and the retry ladder turns them off one at a time;
/// `keep_content_forms`, a departure from upstream, is off by default and every rung keeps the
/// base run's setting. Flags whose passes are not ported yet are still honoured where they exist
/// and are inert otherwise, so the ladder's shape is correct now and becomes fully effective as
/// the passes land.
#[derive(Debug, Clone)]
pub struct Options {
    pub remove_hidden_elements: bool,
    pub remove_exact_selectors: bool,
    pub remove_partial_selectors: bool,
    pub remove_low_scoring: bool,
    pub remove_content_patterns: bool,
    /// Not yet ported (`removals/small-images.ts` reads layout geometry); the markup-decidable
    /// part is ported and this gates it.
    pub remove_small_images: bool,
    /// Force the content root instead of searching for it. Used by rung 3.
    pub content_selector: Option<String>,
    /// The document's URL. `removeByContentPattern` matches breadcrumbs against its path, and
    /// metadata extraction resolves relative values against it.
    pub url: Option<String>,
    /// Swap React's streamed segments into place (`resolveStreamedContent`). Off only on the
    /// schema.org rung, whose upstream pass runs on a copy stripped of its scripts and so finds
    /// no `$RC` call to act on.
    pub resolve_streamed: bool,
    /// [`Divergences::keep_content_forms`], carried to the selector pass of every run.
    pub keep_content_forms: bool,
    /// [`Divergences::convert_mathml`], carried to the standardize pass of every run.
    pub convert_mathml: bool,
    /// [`Divergences::attach_sup_sub`], carried to the standardize pass of every run.
    pub attach_sup_sub: bool,
    /// [`Divergences::formula_images`], carried to the small-image removal and the standardize pass of every run.
    pub formula_images: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            remove_hidden_elements: true,
            remove_exact_selectors: true,
            remove_partial_selectors: true,
            remove_low_scoring: true,
            remove_content_patterns: true,
            remove_small_images: true,
            content_selector: None,
            url: None,
            resolve_streamed: true,
            keep_content_forms: false,
            convert_mathml: false,
            attach_sup_sub: false,
            formula_images: false,
        }
    }
}

/// Where this crate departs from upstream on request (README, "Departures from upstream"). The default is
/// upstream's behaviour, which is what [`parse`] and the parity fixtures run. Every field is a keyword of the
/// Python functions in `lib.rs`, with the same default, and a key of `SWITCHES` in `parsers/defuddle_rust.py`;
/// `test_the_extensions_switches_are_switches` holds the two to each other.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Divergences {
    /// Rung 3 refuses a hidden subtree that is page furniture -- a dialog, a consent banner, a
    /// sign-in form, a menu -- or sits inside a dialog, or inside hidden furniture
    /// ([`is_furniture_root`]); and when every subtree hidden by `[hidden]`, `aria-hidden`, a bare
    /// `.hidden` or `.invisible` (`HIDDEN_SKIP`) of [`MIN_HIDDEN_ROOT_WORDS`] words or more is
    /// furniture, neither hidden rung runs, since rung 2 would keep the same modal whole. Upstream re-roots at the largest hidden subtree
    /// whatever it is, and on the crawl that is mostly a modal: 12 of the 16 rung-3 answers on a
    /// 2,000-page draw were a cookie banner, a sign-in menu, a search modal or the like, or rendered
    /// to nothing but their title.
    pub hidden_root_guard: bool,
    /// The selector pass unwraps a `<form>` in the content root that only upstream's `form` row dooms
    /// (`EXACT_SELECTORS`) and that holds [`CONTENT_FORM_WORDS`] words or more outside its links, its controls
    /// and what the pass deletes, unless its role, class or id names a widget (`FORM_FURNITURE_ROLES`,
    /// `FORM_FURNITURE_WORDS`). Its checkboxes go with it and its other controls by their own selectors, each
    /// checkbox and radio button leaving a space. Such a form is mostly a layout wrapper: ASP.NET WebForms and
    /// DotNetNuke wrap the whole page in one, shops wrap each product card in an add-to-basket form, and
    /// XenForo wraps a thread in its moderation form. With the content root at `<body>` or above the form,
    /// upstream deletes the content and answers with nothing or with the menu outside it.
    ///
    /// [`CONTENT_FORM_WORDS`]: crate::removals::selectors::CONTENT_FORM_WORDS
    pub keep_content_forms: bool,
    /// The maths rule converts a formula's MathML to LaTeX before it falls back to the formula's text and `alt`
    /// ([`get_latex_from_element`]). Upstream reads those first, so MathML written without an annotation -- PMC's,
    /// Serlo's, Maple's help, MDPI's -- reaches `data-latex` with its structure flattened: subscripts, superscripts
    /// and fractions run together (`εXX` for `\epsilon_{XX}`). TeX the page wrote, in an annotation, an attribute or
    /// a MathJax script, still comes first, and a `<math>`'s `alttext` next when it reads as TeX. And an element a
    /// math attribute names that holds prose, or wraps a formula that reads by itself or carries a flag -- an article
    /// carrying `data-math="true"`, a `<div data-math="true">` around a `<math>` -- is not replaced whole by the
    /// attribute's value: its formulas are replaced in place (`elements::math::is_math_container`). And a formula
    /// keeps its form where upstream loses it: a MathJax script whose TeX was read takes its `.MathJax_Preview` with
    /// it, a raw `$$..$$` or `\[..\]` stays display with text beside it, a heading keeps its `<math>` elements
    /// (`standardize::permalinks::apply_heading_rules_with`), and the metadata-list step of `removeByContentPattern`
    /// keeps a list whose items hold a formula (README, `convert_mathml`).
    ///
    /// The rule also reads every form a formula comes in that upstream does not -- a MathJax 2 frame's own script,
    /// `math/mml` scripts, MathJax 4's TeX on the math node, `data-tex`, WP-KaTeX, Quill, an annotation in any TeX
    /// encoding, an SVG's or a label's TeX -- and rebuilds the renderings that carry no TeX or MathML (KaTeX's HTML,
    /// MathJax 2's HTML-CSS and CommonHTML, MathJax 3's CHTML glyphs and SVG); a formula it reads nothing from is left
    /// as it came, and the selector pass spares a formula's `aria-hidden` parts (README, `convert_mathml`).
    ///
    /// [`get_latex_from_element`]: crate::elements::math::get_latex_from_element
    pub convert_mathml: bool,
    /// The space pass of `removeEmptyLines` (`standardize::empty_lines::insert_missing_spaces`) puts no space beside
    /// a `<sup>` or `<sub>`, but after one holding a link. Upstream spaces any two adjacent nodes, one of them an
    /// element, that run together, bar the exceptions that function lists, so `C<sub>8</sub>H<sub>8</sub>` became
    /// `C 8 H 8` in the text, `10<sup>8</sup>` `10 8` and `1<sup>er</sup>` `1 er`: spaced so, 9,063 of the 16,365
    /// `<sup>`/`<sub>` of 8,089 STEM-judged CC-MAIN-2026-34 pages. The markdown step (`parsers.markdown`) writes
    /// exponents and indices as TeX scripts, and puts a space beside one written flat where it would run into its
    /// neighbour (README, `attach_sup_sub`).
    pub attach_sup_sub: bool,
    /// The image step of `standardizeElements` turns an image into a `<math>` when it is a formula but holds no TeX
    /// command (`elements::math::formula_image`): an image of AoPS's formula classes (`latex`, `latexcenter`), one whose
    /// alt is the TeX its renderer's URL carries (CodeCogs, mimeTeX), one whose alt is a single delimited TeX span
    /// (LaTeX2HTML). An image's TeX that is one delimited span (`$x$`, `$$x$$`) loses its delimiters, and a display
    /// one (`$$`, `\[`) makes the formula a block. The small-image removal spares such an image. Upstream takes an
    /// image's TeX only when it holds a command of two letters or more, so `$x=y=z=0$` and `f(x)` stayed images, which
    /// the markdown step drops, and AoPS's own `$` was wrapped again: on 1,953 pages of our STEM crawls, 288 of 926 AoPS
    /// formula images were lost from the text and 414 came out wrapped twice (`$$x$$` for an inline formula). A
    /// WordPress `latex.php` image stays the maths rule's. The switch also knows QuickLaTeX's, Sphinx's, Doxygen's and
    /// other formula classes and TeX image caches, prefers an alt that is the TeX in the image's `src` (whose `+` and
    /// CodeCogs references upstream misreads), lets a `<picture>` go with its formula, and keeps the image-wrapper rule
    /// off a span that holds a formula (README, `formula_images`).
    pub formula_images: bool,
}

/// HarkParser's configuration: every departure on, as `rust_switches` in `parsers/hark.py` asks.
#[cfg(test)]
const HARK: Divergences = Divergences {
    hidden_root_guard: true,
    keep_content_forms: true,
    convert_mathml: true,
    attach_sup_sub: true,
    formula_images: true,
};

/// The hidden-root guard alone: every other departure off.
#[cfg(test)]
const GUARD: Divergences = Divergences {
    hidden_root_guard: true,
    keep_content_forms: false,
    convert_mathml: false,
    attach_sup_sub: false,
    formula_images: false,
};

/// One stage's effect on the main-content element.
///
/// Deliberately the same shape the Node tracer emits (`tools/defuddle_stages.mjs`), so the two
/// traces can be aligned stage by stage. Comparing only final output on a transcription this
/// large is close to useless -- every unported module produces the same undifferentiated diff --
/// whereas the first stage where the numbers part names the module to look at.
#[derive(Debug, Clone)]
pub struct Stage {
    pub pass: usize,
    pub stage: &'static str,
    pub main: String,
    pub text_len: usize,
    pub html_len: usize,
    pub text_head: String,
    pub text_tail: String,
}

/// Record the state of `main` after `stage`, if tracing is on.
fn snapshot(
    trace: &mut Option<&mut Vec<Stage>>,
    pass: usize,
    stage: &'static str,
    main: Option<&NodeRef<'_>>,
) {
    let Some(sink) = trace.as_mut() else { return };
    let Some(node) = main else {
        sink.push(Stage {
            pass,
            stage,
            main: String::new(),
            text_len: 0,
            html_len: 0,
            text_head: String::new(),
            text_tail: String::new(),
        });
        return;
    };
    let raw = node.text();
    let text = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    let head: String = text.chars().take(80).collect();
    let tail: String = {
        let n = text.chars().count();
        text.chars().skip(n.saturating_sub(80)).collect()
    };
    sink.push(Stage {
        pass,
        stage,
        main: element_selector(node),
        text_len: text.chars().count(),
        html_len: node.inner_html().len(),
        text_head: head,
        text_tail: tail,
    });
}

/// One pipeline run's result.
#[derive(Debug, Clone, Default)]
pub struct Outcome {
    pub content: String,
    pub word_count: usize,
    /// The element this run took as the main content, as a structural path
    /// (`body > main > div.post`); empty when it found none.
    pub root: String,
    /// The forms in its content root this run's selector pass unwrapped rather than deleted
    /// ([`Divergences::keep_content_forms`]).
    pub forms_unwrapped: usize,
}

/// Which rung of the retry ladder produced [`parse`]'s answer, and what that answer was rooted in.
///
/// Diagnostics only: nothing here feeds back into the extraction, so [`parse`] and
/// [`parse_reported`] return the same content by construction. It exists because the rung is the
/// best single predictor of a bad answer the port has: on 20,059 judged Common Crawl pages, an
/// answer a later rung produced was judged a failure three times as often as a first-pass one --
/// on thin pages the relaxed filters return menus, footers and cookie banners.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Report {
    /// The rung whose result was kept: `base` (the first pass), `partial_selectors_off` (rung
    /// 1), `hidden_kept` (rung 2), `hidden_root` (rung 3), `scoring_off` (rung 4), `schema_root`
    /// (rung 5, re-rooted at the element holding the schema.org text) or `schema_text` (rung 5,
    /// the schema text itself). `too_deep` when the document was refused before any run, and
    /// empty for blank input.
    pub rung: &'static str,
    /// The kept run's content root, as [`Outcome::root`]; empty for `schema_text`, whose answer
    /// is no element of the page.
    pub root: String,
    /// How many full pipeline runs the ladder made, the kept one included.
    pub runs: usize,
    /// How many hidden subtrees of [`MIN_HIDDEN_ROOT_WORDS`] words or more the guard refused as
    /// furniture when the ladder looked for one to re-root at -- after rung 1, still under 50 words;
    /// nested subtrees each count. 0 when the guard is off, refused none, or the ladder never looked.
    pub hidden_roots_refused: usize,
    /// How many forms in its content root the kept run's selector pass unwrapped rather than deleting
    /// ([`Divergences::keep_content_forms`]), where a later pass can still drop their text; 0 when the switch is
    /// off and for `schema_text`.
    pub content_forms_unwrapped: usize,
}

/// A candidate main-content container.
struct Candidate<'a> {
    node: NodeRef<'a>,
    /// Its place in the [`ScoreIndex`] it was scored from.
    place: usize,
    /// `f64` because upstream adds `ContentScorer.scoreElement`, which is fractional: link
    /// density scales the whole score by `1 - min(linkChars/textChars, 0.5)`.
    score: f64,
    selector_index: usize,
}

/// Every `ENTRY_POINT_ELEMENTS` match as a candidate, entry point by entry point and in document
/// order within one -- the order a walk per entry point gives them -- each scored from one index of
/// the document, built in the same walk. Nothing changes the tree while the index is read.
fn entry_candidates(doc: &Document) -> (ScoreIndex<'_>, Vec<Candidate<'_>>) {
    let total = ENTRY_POINT_ELEMENTS.len();
    let root = doc.root();
    let (index, found) = match ENTRY_TABLE.as_ref() {
        Some(table) => ScoreIndex::with_entry_points(&root, table),
        None => {
            let index = ScoreIndex::new(&root);
            let matchers: Vec<&Matcher> = ENTRY_POINTS.iter().map(|(_, m)| m).collect();
            let found = crate::dom::select_each(&root, &matchers)
                .iter()
                .map(|nodes| {
                    nodes
                        .iter()
                        .map(|n| index.place_of(n).expect("below the root"))
                        .collect()
                })
                .collect();
            (index, found)
        }
    };
    // A node two entry points match is scored once.
    let mut scores: HashMap<usize, f64, BuildHasherDefault<FxHasher>> = HashMap::default();
    let mut candidates = Vec::new();
    for ((priority, _), places) in ENTRY_POINTS.iter().zip(found.iter()) {
        for &place in places {
            candidates.push(Candidate {
                node: index.node(place),
                place,
                // Selector priority is only the base: how *much* like an article the element
                // reads decides between candidates, and it dominates the 40-point steps. A page
                // of `<article>` cards each outranks the `<main>` that holds them on priority
                // alone, and only the content score puts the container back on top.
                score: ((total - priority) * 40) as f64
                    + *scores.entry(place).or_insert_with(|| index.score_at(place)),
                selector_index: *priority,
            });
        }
    }
    (index, candidates)
}

/// Pick the element most likely to hold the main content.
///
/// Faithful to upstream's shape: every `ENTRY_POINT_ELEMENTS` match becomes a candidate scored by
/// selector priority (earlier selectors score higher) *plus* how much like article content it
/// reads, highest score wins, and a higher-priority descendant of the winner is preferred when it
/// carries real text -- unless several siblings match the same selector, which marks a listing
/// page whose parent is the real container.
fn find_main_content<'a>(doc: &'a Document, options: &Options) -> Option<NodeRef<'a>> {
    if let Some(selector) = options.content_selector.as_deref() {
        if let Some(found) = doc
            .try_select(selector)
            .and_then(|s| s.nodes().first().copied())
        {
            return Some(found);
        }
    }

    let (index, mut candidates) = entry_candidates(doc);

    if candidates.is_empty() {
        // Upstream falls back to scoring block elements before giving up (defuddle.ts:1226).
        return crate::find_content::find_content_by_scoring(doc).or_else(|| doc.body());
    }

    // Stable sort by descending score, so equal scores keep document order as upstream's does
    // (V8's sort is stable). `total_cmp` rather than `partial_cmp().unwrap()`: a NaN score would
    // make the comparator inconsistent and `sort_by` can panic on that.
    candidates.sort_by(|a, b| b.score.total_cmp(&a.score));

    // Matching only <body> means no semantic container exists, which on older sites usually
    // means a table layout (defuddle.ts:1240).
    if candidates.len() == 1 && tag_name(&candidates[0].node) == "body" {
        if let Some(table) = crate::find_content::find_table_based_content(doc) {
            return Some(table);
        }
    }

    let top = 0usize;
    let mut best = top;
    for i in 1..candidates.len() {
        let child = &candidates[i];
        let incumbent = &candidates[best];

        let deeper_and_better = child.selector_index < incumbent.selector_index
            && index.contains_at(incumbent.place, child.place)
            && index.words_at(child.place) > 50;
        if !deeper_and_better {
            continue;
        }

        // Several candidates sharing this selector inside the top element means a listing or
        // portfolio page: the parent is the content, and descending would keep only one card.
        let siblings = candidates
            .iter()
            .filter(|c| {
                c.selector_index == child.selector_index
                    && index.contains_at(candidates[top].place, c.place)
            })
            .count();
        if siblings > 1 {
            continue;
        }
        best = i;
    }

    Some(candidates[best].node)
}

/// A structural CSS path to `node`, as `body > main > div.updates-overlay`.
///
/// Mirrors upstream's `getElementSelector`: walk up to (but not including) `<html>`, tagging each
/// step with its id if it has one, else its class list. Classes carrying CSS-special characters
/// are dropped rather than escaped -- a Tailwind utility like `sm:pt-[131px]` would make the
/// selector unparseable, and the path is still unique enough without it.
fn element_selector(node: &NodeRef<'_>) -> String {
    let mut parts: Vec<String> = Vec::new();
    let mut current = Some(*node);

    while let Some(el) = current {
        let tag = tag_name(&el);
        if tag.is_empty() || tag == "html" {
            break;
        }

        let mut part = tag;
        if let Some(id) = el.id_attr().filter(|i| !i.is_empty()) {
            part.push('#');
            part.push_str(&id);
        } else {
            let classes = class_name(&el);
            let safe: Vec<&str> = classes
                .split_whitespace()
                .filter(|c| !c.contains(UNSAFE_CSS_CLASS) && !c.contains(','))
                .collect();
            if !safe.is_empty() {
                part.push('.');
                part.push_str(&safe.join("."));
            }
        }

        parts.push(part);
        current = el.parent();
    }

    parts.reverse();
    parts.join(" > ")
}

/// Fewer words than this in a hidden subtree and it is not worth re-rooting at; the guard refuses
/// furniture of this size and more, and the ladder skips its hidden rungs only on that evidence.
const MIN_HIDDEN_ROOT_WORDS: usize = 30;

/// The hidden subtree holding the most text, if it holds at least [`MIN_HIDDEN_ROOT_WORDS`], and
/// how many subtrees of that size the guard refused as furniture.
///
/// The ladder's hidden rungs use this. Some pages put the whole article inside a wrapper that is
/// hidden at parse time and revealed by script; removing hidden elements is right in general and
/// catastrophic there, so the ladder re-roots at the hidden subtree instead of merely keeping it,
/// which would also drag in body-level leftovers.
///
/// With `guard`, a subtree that is page furniture, or lies inside a dialog or inside hidden
/// furniture, is never the answer ([`is_furniture_root`]).
fn find_largest_hidden_content_selector(doc: &Document, guard: bool) -> (Option<String>, usize) {
    let (Some(matcher), Some(body)) = (HIDDEN_SKIP.as_ref(), doc.body()) else {
        return (None, 0);
    };

    let mut best: Option<NodeRef<'_>> = None;
    let mut best_words = 0usize;
    let mut refused = 0usize;

    for candidate in dom_query::Selection::from(body)
        .select_matcher(matcher)
        .nodes()
    {
        // Hidden MathML wrappers are hidden on purpose and are never the article.
        if class_name(candidate).contains("math") {
            continue;
        }
        let words = count_words(&candidate.text());
        if guard && words >= MIN_HIDDEN_ROOT_WORDS && is_furniture_root(candidate, matcher) {
            refused += 1;
            continue;
        }
        if words > best_words {
            best_words = words;
            best = Some(*candidate);
        }
    }

    if best_words < MIN_HIDDEN_ROOT_WORDS {
        return (None, refused);
    }
    (best.map(|n| element_selector(&n)), refused)
}

/// Words in a class or id that name page furniture: a dialog, a consent banner, a sign-in or
/// sign-up form, a menu, a search or cart panel. Matched against whole words of the name, split on
/// punctuation and camelCase, and against each pair of neighbours joined (`sign-up`, `off-canvas`).
///
/// `overlay` is deliberately absent: the case rung 3 exists for, upstream's
/// `issues--162-aria-hidden-main-content`, is an article inside `div.updates-overlay`. So is
/// `header`: in a class it names an article's own heading block (`entry-header`) and wrappers
/// around content (`has-header`) as often as a page's banner. The selector pass's
/// `FORM_FURNITURE_WORDS` is this list less its shop words, plus the widgets only a form is
/// (`the_form_widget_lists_follow_the_guards`).
const FURNITURE_WORDS: [&str; 26] = [
    "a11y",
    "cart",
    "consent",
    "cookie",
    "cookies",
    "dialog",
    "drawer",
    "dropdown",
    "gdpr",
    "lightbox",
    "login",
    "menu",
    "minicart",
    "modal",
    "nav",
    "navbar",
    "navigation",
    "newsletter",
    "offcanvas",
    "popup",
    "register",
    "search",
    "sidebar",
    "signin",
    "signup",
    "toolbar",
];

/// Elements and roles that are furniture wherever they are hidden. The `<header>` element is here though the
/// class word is not: a hidden `<header>` is mostly the page's banner. The walk starts at the candidate itself,
/// though, so an article's own header, hidden, is refused too
/// (`today_an_articles_own_hidden_header_is_refused`). The selector pass's `FORM_FURNITURE_ROLES` is
/// these roles but `form`.
const FURNITURE_TAGS: [&str; 6] = ["aside", "footer", "form", "header", "menu", "nav"];
const FURNITURE_ROLES: [&str; 10] = [
    "banner",
    "complementary",
    "contentinfo",
    "form",
    "menu",
    "menubar",
    "navigation",
    "search",
    "toolbar",
    "tooltip",
];

/// Whether a hidden subtree is page furniture rather than a document revealed by script.
///
/// A dialog -- `<dialog>`, `role="dialog"` or `"alertdialog"`, `aria-modal` -- refuses everything
/// inside it, however far up it sits. Every other signal is read only off the subtree and its
/// *hidden* ancestors: a visible ancestor's name says nothing about what was hidden inside it, and
/// reading them would let a body class such as `has-navbar`, or the `<form>` an ASP.NET page wraps
/// around everything, refuse the very case rung 3 exists for.
fn is_furniture_root(candidate: &NodeRef<'_>, hidden: &Matcher) -> bool {
    let mut caches = Default::default();
    let mut node = Some(*candidate);
    while let Some(current) = node {
        let tag = tag_name(&current);
        if tag == "body" || tag == "html" {
            return false;
        }
        let role = current
            .attr("role")
            .map(|r| r.trim().to_ascii_lowercase())
            .unwrap_or_default();
        let modal = current
            .attr("aria-modal")
            .is_some_and(|m| m.trim().eq_ignore_ascii_case("true"));
        if tag == "dialog" || role == "dialog" || role == "alertdialog" || modal {
            return true;
        }
        let in_hidden_region =
            current.id == candidate.id || hidden.match_element_with_caches(&current, &mut caches);
        if in_hidden_region
            && (FURNITURE_TAGS.contains(&tag.as_str())
                || FURNITURE_ROLES.contains(&role.as_str())
                || element_names_any(&current, &FURNITURE_WORDS))
        {
            return true;
        }
        node = current.parent().filter(|p| p.is_element());
    }
    false
}

/// One full run of the extraction pipeline.
pub fn parse_internal(html: &str, options: &Options) -> Outcome {
    parse_internal_traced(html, options, 0, &mut None)
}

/// [`parse_internal`], optionally recording each stage. The traced path *is* the real path --
/// a separate instrumented copy would drift from the pipeline it claims to describe.
pub fn parse_internal_traced(
    html: &str,
    options: &Options,
    pass: usize,
    trace: &mut Option<&mut Vec<Stage>>,
) -> Outcome {
    parse_internal_doc(Document::from(html), options, pass, trace)
}

/// [`parse_internal_traced`] on an already-parsed document, which it consumes and mutates.
fn parse_internal_doc(
    doc: Document,
    options: &Options,
    pass: usize,
    trace: &mut Option<&mut Vec<Stage>>,
) -> Outcome {
    let prefix = run_prefix(doc, options, pass, trace);
    run_suffix(prefix, options, pass, trace)
}

/// What a run has done by the first step a rung's options change: the page's metadata, the content
/// root, the root's footnotes and callouts standardised, and the small images gone.
///
/// Those steps read only the url, the small-image, formula-image and streamed-content switches and an
/// explicit content selector -- every other option is read later -- and each run starts them from the
/// same parsed page. So the ladder does them once for all the runs that agree on those five
/// ([`Prefix::serves`]) and starts each such run from a copy: they were about a third of a run,
/// and pages average over two runs. The hidden-element removal that follows reads one switch more,
/// and is shared the same way by the runs that remove hidden elements.
#[derive(Clone)]
struct Prefix {
    doc: Document,
    metadata: crate::metadata::Metadata,
    /// The content root and the selector naming it, `None` where no root was found.
    main: Option<(NodeId, String)>,
}

impl Prefix {
    /// Whether a run with `options` repeats the prefix taken with `taken`, step for step.
    fn serves(taken: &Options, options: &Options) -> bool {
        taken.url == options.url
            && taken.remove_small_images == options.remove_small_images
            && taken.formula_images == options.formula_images
            && taken.resolve_streamed == options.resolve_streamed
            && taken.content_selector == options.content_selector
    }
}

/// A run's steps up to and including the footnote and callout passes.
fn run_prefix(
    doc: Document,
    options: &Options,
    pass: usize,
    trace: &mut Option<&mut Vec<Stage>>,
) -> Prefix {
    // Upstream reads four things from its live document, which it never swaps: `parse()` resolves
    // lazy-loaded `<noscript>` images on it before `parseInternal` runs (defuddle.ts:81), and
    // `parseInternal` takes the metadata, the schema.org data and the small-image set from it
    // before cloning. Here every pass starts from its own copy of one pristine parse instead, so it
    // reads them from that copy and before the swap; each is idempotent, which is what makes the two
    // arrangements equivalent.
    if let Some(body) = doc.select("body").nodes().first() {
        crate::elements::images::resolve_noscript_images(body);
    }

    // `standardizeContent` is handed `this.doc`, the pristine parse, while every removal pass
    // below works on a clone; its raw-`$...$` gate therefore still sees library scripts that
    // `EXACT_SELECTORS` has by then deleted. One tree here, so sample the answer now.
    crate::elements::math::note_math_library(&doc);

    // Several removal passes are gated on metadata, and upstream reads it before the pipeline
    // runs, from the document rather than from the pruned content root.
    let metadata = crate::metadata::extract(&doc, options.url.as_deref().unwrap_or(""));
    let small_images = options.remove_small_images.then(|| {
        removals::small_images::find_small_images(
            &doc,
            options.formula_images,
            options.convert_mathml,
        )
    });

    // Then upstream's clone: React's streamed suspense segments are swapped into place
    // (`resolveStreamedContent`, run right before findMainContent), since each is found by the
    // empty `<template id="B:n">` it replaces. Then every template goes: nothing inside one is
    // page text, and even the empty element html5ever leaves behind changes how later stages
    // flatten its host (see `remove_templates`).
    if options.resolve_streamed {
        crate::streamed::resolve_streamed_content(&doc);
    }
    crate::dom::remove_templates(&doc);

    // Order matters, and matching upstream's is load-bearing. `parseInternal` calls
    // findMainContent (defuddle.ts:891) *before* every removal pass -- removeHiddenElements at
    // 972, removeBySelector at 990. Removing first looks equivalent and is not: the content root
    // is frequently itself inside a wrapper that the removal tables match (an `[aria-hidden]`
    // shell, a `.hidden` tab panel), so stripping before the search deletes the article and then
    // finds nothing. Capturing the root first means later passes prune inside it instead.
    // The schema.org narrowing is part of upstream's findMainContent step, applied to whatever
    // the scorer or an explicit contentSelector settled on (defuddle.ts:910).
    let Some(main) = find_main_content(&doc, options).map(|found| {
        crate::find_content::narrow_to_schema_content(&metadata.schema_org_data, found)
    }) else {
        snapshot(trace, pass, "findMainContent", None);
        return Prefix {
            doc,
            metadata,
            main: None,
        };
    };
    snapshot(trace, pass, "findMainContent", Some(&main));
    // Taken now, before the removal passes: they prune inside the root and can empty its
    // ancestors, and what the run settled on is the question the report answers.
    let root = element_selector(&main);

    // Upstream's parseInternal order, defuddle.ts:940-1028, with the metadata read above.

    // removeMetadataBlock is conditional on there being metadata to have hoisted: upstream only
    // strips an h1-adjacent date/author block when it already captured one as frontmatter.
    if !metadata.published.is_empty() || !metadata.author.is_empty() {
        removals::metadata_block::remove_metadata_block(&main);
        snapshot(trace, pass, "removeMetadataBlock", Some(&main));
    }

    crate::elements::footnotes::adopt_external_footnotes(&main, &doc);
    snapshot(trace, pass, "adoptExternalFootnotes", Some(&main));

    crate::elements::footnotes::standardize_footnotes(&main);
    crate::elements::callouts::standardize_callouts(&main);
    snapshot(trace, pass, "standardizeFootnotesCallouts", Some(&main));

    if let Some(small) = &small_images {
        removals::small_images::remove_small_images(&doc, small);
        snapshot(trace, pass, "removeSmallImages", Some(&main));
    }

    let main = Some((main.id, root));
    Prefix {
        doc,
        metadata,
        main,
    }
}

/// The rest of a run, from a [`run_prefix`] taken with options it [serves](Prefix::serves).
fn run_suffix(
    prefix: Prefix,
    options: &Options,
    pass: usize,
    trace: &mut Option<&mut Vec<Stage>>,
) -> Outcome {
    let prefix = if options.remove_hidden_elements {
        remove_hidden(prefix, pass, trace)
    } else {
        prefix
    };
    run_rest(prefix, options, pass, trace)
}

/// A run's hidden-element removal, on a [`run_prefix`] that found a content root.
fn remove_hidden(prefix: Prefix, pass: usize, trace: &mut Option<&mut Vec<Stage>>) -> Prefix {
    if let Some((main, _)) = &prefix.main {
        removals::hidden::remove_hidden_elements(&prefix.doc);
        let main = prefix.doc.tree.get(main);
        snapshot(trace, pass, "removeHiddenElements", main.as_ref());
    }
    prefix
}

/// A run's steps after the hidden-element removal, which [`run_suffix`] has made or skipped.
fn run_rest(
    prefix: Prefix,
    options: &Options,
    pass: usize,
    trace: &mut Option<&mut Vec<Stage>>,
) -> Outcome {
    run_rest_from(prefix, options, Resume::default(), pass, trace)
}

/// Where [`run_rest_from`] picks a run up: after the eyebrow label's removal, or with the exact
/// selectors' collection already made on the tree it is handed.
#[derive(Default, Clone, Copy)]
struct Resume<'e> {
    eyebrow_done: bool,
    exact: Option<&'e [NodeId]>,
}

/// [`run_rest`], picked up where `resume` says.
fn run_rest_from(
    prefix: Prefix,
    options: &Options,
    resume: Resume<'_>,
    pass: usize,
    trace: &mut Option<&mut Vec<Stage>>,
) -> Outcome {
    let Prefix {
        doc,
        metadata,
        main,
    } = prefix;
    let Some((main, root)) = main else {
        return Outcome::default();
    };
    let main = doc
        .tree
        .get(&main)
        .expect("a copy of a tree keeps its node ids");

    // Eyebrow labels are anchored on the first <h1>, which the selector phase may strip by class
    // (Substack's .post-title, say), so upstream runs this before removeBySelector, not after.
    if options.remove_content_patterns && !resume.eyebrow_done {
        removals::content_patterns::helpers::remove_eyebrow_label(&main);
        snapshot(trace, pass, "removeEyebrowLabel", Some(&main));
    }

    // Both halves of removeBySelector are ported now, so the two flags the retry ladder toggles
    // are finally live rather than inert -- rung 1 turns off the partial selectors and actually
    // changes the outcome.
    let forms_unwrapped = if options.remove_exact_selectors || options.remove_partial_selectors {
        // skip_hidden_exact mirrors upstream's `options.removeHiddenElements === false`.
        let exact = match resume.exact {
            Some(exact) => options.remove_exact_selectors.then_some(exact.to_vec()),
            None => options
                .remove_exact_selectors
                .then(|| removals::selectors::exact_doomed(&doc, !options.remove_hidden_elements)),
        };
        // Under `convert_mathml` a formula's `aria-hidden` parts stay for the maths rule (MathJax's `mjx-math`,
        // KaTeX's HTML), which upstream's `[aria-hidden="true"]` row deletes first.
        let exact = match exact {
            Some(exact) if options.convert_mathml => Some(
                crate::elements::math::spare_hidden_formula_parts(&doc, exact),
            ),
            other => other,
        };
        let removal = removals::selectors::remove_by_selector_with(
            &doc,
            Some(&main),
            exact.as_deref(),
            options.remove_partial_selectors,
            options.keep_content_forms,
        );
        snapshot(trace, pass, "removeBySelector", Some(&main));
        removal.forms_unwrapped
    } else {
        0
    };

    if options.remove_low_scoring {
        removals::scoring::remove_low_scoring(&main, Some(&main));
        snapshot(trace, pass, "removeLowScoring", Some(&main));
    }

    if options.remove_content_patterns {
        removals::content_patterns::by_pattern::remove_by_content_pattern_with(
            &main,
            options.url.as_deref().unwrap_or(""),
            &metadata.title,
            &metadata.description,
            removals::content_patterns::by_pattern::FormulaLists {
                keep: options.convert_mathml,
                formula_images: options.formula_images,
            },
        );
        snapshot(trace, pass, "removeByContentPattern", Some(&main));
    }

    // standardizeContent runs last, after every removal pass (defuddle.ts:1021).
    crate::standardize::standardize_content(
        &main,
        &metadata.title,
        crate::standardize::Standardize {
            convert_mathml: options.convert_mathml,
            attach_sup_sub: options.attach_sup_sub,
            formula_images: options.formula_images,
        },
    );
    snapshot(trace, pass, "standardizeContent", Some(&main));

    // resolveRelativeUrls (defuddle.ts:1028) is the final mutation upstream makes to the tree
    // that this port reproduces -- the two passes after it, _deduplicateImages and
    // _removeCoverImage, belong to the image handling that is not ported.
    crate::urls::resolve_relative_urls(&main, &doc, options.url.as_deref().unwrap_or(""));
    snapshot(trace, pass, "resolveRelativeUrls", Some(&main));

    // `mainContent.outerHTML` (defuddle.ts:1047): the content *element itself* is part of the
    // output, not just its children. Serialising the children instead reads as a harmless
    // difference and is not: on a 1990s table layout the element is a `<td>`, and a `<td>` with
    // no table around it is not what upstream emits. Downstream markdown conversion treats the
    // two very differently -- a stray cell converts to nothing at all.
    let content = main.html().to_string();
    let word_count = count_html_words(&content);
    Outcome {
        content,
        word_count,
        root,
        forms_unwrapped,
    }
}

/// Reduce a raw HTML document to simplified HTML.
///
/// This is the retry ladder from `defuddle.ts:76`. It looks like a cost optimisation and is not:
/// several classes of page are extracted correctly only by a later rung. The clearest case is an
/// article inside an `aria-hidden` overlay -- the first pass correctly strips the overlay and
/// returns nothing, and only rung 3 recovers it by re-rooting at the hidden subtree.
///
/// Each rung re-runs the whole pipeline on its own copy of the page, because the previous run
/// mutated its tree -- upstream clones the document for the same reason. The page is parsed once
/// and every run, the hidden-content search and the schema.org rung read that one tree, the runs
/// through a clone of it and the other two directly, since neither writes to it. Parsing it afresh
/// for each of those was 18% of this crate's time on 1,999 crawl pages, where a clone is a copy of
/// the node table: 13.7 ms a page became 11.9, with identical output on all of them.
///
/// Two preludes upstream runs before the first pass are not reproduced here.
/// `_normalizeAttributes` renames `srcSet` to `srcset` on `img`/`source`, which is a linkedom
/// workaround: html5ever lowercases attribute names per the HTML spec, so the rename is already
/// done by the time the tree exists (verified -- `srcSet` in the source reads back as `srcset`
/// and not as `srcSet`). `_resolveNoscriptImages` IS ported -- `elements::images` -- and runs
/// first thing in every pass, before the streamed swap, since each pass here starts from a copy of
/// the pristine parse where upstream's clones are taken after it.
///
/// The `url` is the base that `resolveRelativeUrls` rewrites the content's links against, and
/// the input to the removal passes that compare a link's origin with the page's. The site
/// extractors that also key off it are not ported.
pub fn parse(html: &str, url: Option<&str>) -> String {
    parse_with(html, url, &Divergences::default())
}

/// [`parse`], with this crate's departures from upstream as `divergences` asks.
pub fn parse_with(html: &str, url: Option<&str>, divergences: &Divergences) -> String {
    parse_with_trace(html, url, &mut None, divergences).0
}

/// [`parse`], returning the stage-by-stage trace alongside the output.
pub fn parse_traced(html: &str, url: Option<&str>) -> (String, Vec<Stage>) {
    parse_traced_with(html, url, &Divergences::default())
}

/// [`parse_traced`], with this crate's departures from upstream as `divergences` asks.
pub fn parse_traced_with(
    html: &str,
    url: Option<&str>,
    divergences: &Divergences,
) -> (String, Vec<Stage>) {
    let mut stages = Vec::new();
    let (content, _) = parse_with_trace(html, url, &mut Some(&mut stages), divergences);
    (content, stages)
}

/// [`parse`], returning which rung produced the answer and what it was rooted in.
pub fn parse_reported(html: &str, url: Option<&str>) -> (String, Report) {
    parse_reported_with(html, url, &Divergences::default())
}

/// [`parse_reported`], with this crate's departures from upstream as `divergences` asks.
pub fn parse_reported_with(
    html: &str,
    url: Option<&str>,
    divergences: &Divergences,
) -> (String, Report) {
    parse_with_trace(html, url, &mut None, divergences)
}

fn parse_with_trace(
    html: &str,
    url: Option<&str>,
    trace: &mut Option<&mut Vec<Stage>>,
    divergences: &Divergences,
) -> (String, Report) {
    ladder(html, url, trace, true, divergences)
}

/// The retry ladder; `share` lets the runs that repeat one [`Prefix`] start from it.
fn ladder(
    html: &str,
    url: Option<&str>,
    trace: &mut Option<&mut Vec<Stage>>,
    share: bool,
    divergences: &Divergences,
) -> (String, Report) {
    if html.trim().is_empty() {
        return (String::new(), Report::default());
    }

    // Refuse a document nested deeply enough to be dangerous, before anything parses it. Several
    // walks here recurse unbounded, and a Rust stack overflow is a SIGSEGV that no caller can
    // catch -- on a Ray worker it takes every in-flight task, not just this document. Returning
    // empty is the same answer this already gives for input it cannot make sense of. The scan is
    // an honest upper bound on the depth a parser will build and refuses none of the 708 real
    // documents measured against it; see `depth_guard`.
    if crate::depth_guard::exceeds_nesting_limit(html, crate::depth_guard::MAX_NESTING_DEPTH) {
        let refused = Report {
            rung: "too_deep",
            ..Report::default()
        };
        return (String::new(), refused);
    }

    // One parse per page. Every run gets a clone of it, and the read-only steps read it directly.
    let pristine = Document::from(html);
    let mut pass = 1usize;
    let base = Options {
        url: url.map(str::to_string),
        keep_content_forms: divergences.keep_content_forms,
        convert_mathml: divergences.convert_mathml,
        attach_sup_sub: divergences.attach_sup_sub,
        formula_images: divergences.formula_images,
        ..Default::default()
    };
    // The steps every run but the re-rooted ones repeats, done once ([`Prefix`]), and the hidden
    // removal after them once for the runs that make it -- unless a trace is recording every step
    // of every run.
    let shared =
        (share && trace.is_none()).then(|| run_prefix(pristine.clone(), &base, pass, trace));
    let hidden_removed: OnceCell<Prefix> = OnceCell::new();
    // After the hidden removal come the eyebrow label's removal, for the runs that remove content
    // patterns, and the exact selectors' collection, which reads the tree alone: both made once,
    // on a copy of the hidden-removed tree, for the runs that start from it.
    let eyebrowed: OnceCell<(Prefix, bool, Vec<NodeId>)> = OnceCell::new();
    let run = |options: &Options, pass: usize, trace: &mut Option<&mut Vec<Stage>>| {
        debug_assert_eq!(
            options.keep_content_forms, base.keep_content_forms,
            "every rung runs with the base run's forms switch"
        );
        match &shared {
            Some(prefix) if Prefix::serves(&base, options) => {
                if !options.remove_hidden_elements {
                    return run_rest(prefix.clone(), options, pass, trace);
                }
                let removed =
                    hidden_removed.get_or_init(|| remove_hidden(prefix.clone(), pass, &mut None));
                let Some((main, _)) = &removed.main else {
                    return run_rest(removed.clone(), options, pass, trace);
                };
                let (tree, changed, exact) = eyebrowed.get_or_init(|| {
                    let tree = removed.clone();
                    let main = tree.doc.tree.get(main).expect("a copy keeps its ids");
                    let changed = removals::content_patterns::helpers::remove_eyebrow_label(&main);
                    let exact = removals::selectors::exact_doomed(&tree.doc, false);
                    (tree, changed, exact)
                });
                // A run that skips the eyebrow label's removal starts from the same tree when the
                // removal changed nothing.
                if options.remove_content_patterns || !changed {
                    let resume = Resume {
                        eyebrow_done: true,
                        exact: Some(exact),
                    };
                    run_rest_from(tree.clone(), options, resume, pass, trace)
                } else {
                    run_rest(removed.clone(), options, pass, trace)
                }
            }
            _ => parse_internal_doc(pristine.clone(), options, pass, trace),
        }
    };
    let mut result = run(&base, pass, trace);
    // Set wherever a rung's result is kept, and nowhere else: the report must name the run that
    // produced the content, not the last one tried.
    let mut rung = "base";

    // Rung 1: very little content may mean the partial selectors ate a short article. Accept the
    // retry only on a *doubling* -- a small gain instead suggests they were correctly removing
    // clutter (author blocks, related rails) from a legitimately short page.
    if result.word_count < 200 {
        pass += 1;
        let retry = run(
            &Options {
                remove_partial_selectors: false,
                ..base.clone()
            },
            pass,
            trace,
        );
        if retry.word_count > result.word_count * 2 {
            result = retry;
            rung = "partial_selectors_off";
        }
    }

    // Rung 2: still nothing. The page may be an index, or may reveal its content at runtime from
    // a hidden wrapper.
    //
    // Under the guard, when every subtree HIDDEN_SKIP matches ([hidden], aria-hidden, a bare .hidden or
    // .invisible) of MIN_HIDDEN_ROOT_WORDS or more is furniture, neither hidden rung runs: refusing rung
    // 3 alone is not enough, since rung 2 keeps every hidden element and so accepts the same modal
    // whole. Not weighed, and lost with the modal: smaller hidden pieces, such as collapsed answers
    // (`today_furniture_outside_the_root_still_stops_rung_two`), and what an inline style or a variant
    // class such as `empty:hidden` hides, which rung 2 restores too
    // (`today_variant_class_or_style_hidden_content_is_not_weighed`).
    let (hidden_root, hidden_roots_refused) = if result.word_count < 50 {
        find_largest_hidden_content_selector(&pristine, divergences.hidden_root_guard)
    } else {
        (None, 0)
    };
    if result.word_count < 50 && (hidden_root.is_some() || hidden_roots_refused == 0) {
        pass += 1;
        let retry = run(
            &Options {
                remove_hidden_elements: false,
                ..base.clone()
            },
            pass,
            trace,
        );
        if retry.word_count > result.word_count * 2 {
            result = retry;
            rung = "hidden_kept";
        }

        // Rung 3: target the hidden subtree directly rather than merely keeping hidden elements,
        // which would also retain body-level leftovers (FPS counters, debug overlays).
        if let Some(selector) = hidden_root {
            pass += 1;
            let focused = run(
                &Options {
                    remove_hidden_elements: false,
                    remove_partial_selectors: false,
                    content_selector: Some(selector),
                    ..base.clone()
                },
                pass,
                trace,
            );
            // Accept on more words, or on *tighter* output that keeps most of them -- the second
            // arm is what prefers the article subtree over the whole body.
            //
            // Upstream writes the threshold as `Math.max(20, result.wordCount * 0.7)`. Integer
            // arithmetic is exact here rather than approximate: for integer x, `x > floor(y)`
            // and `x > y` agree for every y, since both reduce to `x >= floor(y) + 1`.
            let tighter = focused.word_count > 20.max(result.word_count * 7 / 10)
                && focused.content.len() < result.content.len();
            if focused.word_count > result.word_count || tighter {
                result = focused;
                rung = "hidden_root";
            }
        }
    }

    // Rung 4: an index or listing page whose cards were scored as non-content or matched a
    // partial selector like "post-preview". Any gain is accepted here; by this point the
    // alternative is returning nothing.
    if result.word_count < 50 {
        pass += 1;
        let retry = run(
            &Options {
                remove_low_scoring: false,
                remove_partial_selectors: false,
                remove_content_patterns: false,
                ..base.clone()
            },
            pass,
            trace,
        );
        if retry.word_count > result.word_count {
            result = retry;
            rung = "scoring_off";
        }
    }

    // Rung 5: the page's own JSON-LD says the article is much longer than what scoring found,
    // which on a feed or app shell means the scorer picked a neighbouring card. Re-root at the
    // element holding the schema text, or fall back to the schema text itself. Unconditional on
    // purpose -- upstream trusts the page's structured data over its own scoring here.
    let schema_text = crate::schema_rung::schema_text(&pristine);
    if !schema_text.is_empty()
        && count_html_words(&schema_text) as f64 > result.word_count as f64 * 1.5
    {
        let schema_doc = pristine.clone();
        // Upstream searches a sanitized clone, so `<script>` bodies are out of the `textContent`
        // the word counts are taken from.
        if let Some(body) = schema_doc.body() {
            crate::schema_rung::strip_unsafe_elements(&body);
            match crate::schema_rung::find_element_by_schema_text(&body, &schema_text) {
                Some(found) => {
                    pass += 1;
                    result = run(
                        &Options {
                            content_selector: Some(element_selector(&found)),
                            // Upstream's pass runs on the sanitized clone, whose scripts are
                            // gone, so no streamed segment is swapped there either.
                            resolve_streamed: false,
                            ..base.clone()
                        },
                        pass,
                        trace,
                    );
                    rung = "schema_root";
                }
                None => {
                    let safe = crate::schema_rung::sanitize_extractor_html(
                        &schema_text,
                        &schema_doc,
                        url.unwrap_or(""),
                    );
                    // No run made this answer, so it carries no run's root or unwrapped forms.
                    result = Outcome {
                        word_count: count_html_words(&safe),
                        content: safe,
                        ..Outcome::default()
                    };
                    rung = "schema_text";
                }
            }
        }
    }

    let report = Report {
        rung,
        root: result.root,
        runs: pass,
        hidden_roots_refused,
        content_forms_unwrapped: result.forms_unwrapped,
    };
    (result.content, report)
}

#[cfg(test)]
mod prefix_tests {
    use super::*;

    /// Runs started from the shared prefix answer as runs made whole, content and report alike, on
    /// every fixture and on pages that reach each rung.
    #[test]
    fn a_shared_prefix_changes_no_answer() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/fixtures/defuddle");
        let mut paths: Vec<_> = std::fs::read_dir(dir)
            .expect("the upstream fixtures")
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "html"))
            .collect();
        paths.sort();
        let mut pages: Vec<String> = vec![
            "<body><nav class=\"menu\"><a href=/>Home</a></nav><p>Too short.</p></body>".into(),
            "<body><div aria-hidden=\"true\"><article><p>Hidden prose here.</p></article></div></body>".into(),
            "<body><div class=\"post-preview\"><h2>A card</h2><p>A teaser.</p></div><div class=\"post-preview\"><h2>B card</h2><p>B teaser.</p></div></body>".into(),
        ];
        pages.extend(
            paths
                .iter()
                .map(|p| std::fs::read_to_string(p).unwrap_or_default()),
        );
        let mut rungs = std::collections::BTreeMap::new();
        pages.push(format!(
            r#"<body><form id="form1"><input type="hidden" name="v"><p>{}</p></form></body>"#,
            "A page wrapped in one form. ".repeat(30)
        ));
        for html in &pages {
            for url in [None, Some("https://example.com/a/b.html")] {
                let mut answers = Vec::new();
                for divergences in [Divergences::default(), GUARD, HARK] {
                    let shared = ladder(html, url, &mut None, true, &divergences);
                    let whole = ladder(html, url, &mut None, false, &divergences);
                    assert_eq!(shared, whole, "{}", &html[..html.len().min(80)]);
                    answers.push(shared);
                }
                // Measured: none of upstream's fixtures holds hidden furniture the guard refuses.
                assert_eq!(
                    answers[0],
                    answers[1],
                    "the guard changed {}",
                    &html[..html.len().min(80)]
                );
                *rungs.entry(answers[0].1.rung).or_insert(0usize) += 1;
            }
        }
        assert!(rungs.len() >= 4, "{rungs:?}");
    }
}

#[cfg(test)]
mod candidate_tests {
    use super::*;
    use crate::dom::{contains, select_each};
    use crate::removals::scoring::score_element;

    /// The candidates as they were built before the index: a walk per entry point's matches, each
    /// candidate scored by its own walks.
    fn entry_candidates_reference<'a>(doc: &'a Document) -> Vec<Candidate<'a>> {
        let total = ENTRY_POINT_ELEMENTS.len();
        let matchers: Vec<&Matcher> = ENTRY_POINTS.iter().map(|(_, m)| m).collect();
        let found = select_each(&doc.root(), &matchers);
        let mut candidates = Vec::new();
        for ((priority, _), nodes) in ENTRY_POINTS.iter().zip(found.iter()) {
            for node in nodes {
                candidates.push(Candidate {
                    node: *node,
                    place: 0,
                    score: ((total - priority) * 40) as f64 + score_element(node),
                    selector_index: *priority,
                });
            }
        }
        candidates
    }

    /// The choice among candidates as it was made before the index.
    fn choose_reference<'a>(mut candidates: Vec<Candidate<'a>>) -> Option<NodeRef<'a>> {
        candidates.sort_by(|a, b| b.score.total_cmp(&a.score));
        let mut best = 0usize;
        for i in 1..candidates.len() {
            let (child, incumbent) = (&candidates[i], &candidates[best]);
            let deeper_and_better = child.selector_index < incumbent.selector_index
                && contains(&incumbent.node, &child.node)
                && count_words(&child.node.text()) > 50;
            if !deeper_and_better {
                continue;
            }
            let siblings = candidates
                .iter()
                .filter(|c| {
                    c.selector_index == child.selector_index
                        && contains(&candidates[0].node, &c.node)
                })
                .count();
            if siblings > 1 {
                continue;
            }
            best = i;
        }
        candidates.get(best).map(|c| c.node)
    }

    /// On every fixture, and on pages of nested and repeated entry points, the candidates are the
    /// same nodes with the same scores to the bit, and the same one is chosen.
    #[test]
    fn candidates_and_choice_are_as_before_the_index() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/fixtures/defuddle");
        let mut paths: Vec<_> = std::fs::read_dir(dir)
            .expect("the upstream fixtures")
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "html"))
            .collect();
        paths.sort();
        let card = |n: usize| {
            format!(
                r#"<article class="post"><h2>Card {n}</h2><p>{} card {n}, with a comma.</p></article>"#,
                "word ".repeat(10 + n * 7)
            )
        };
        let mut pages: Vec<String> = vec![
            format!(
                r#"<body><main><div id="content">{}</div></main></body>"#,
                (0..6).map(card).collect::<String>()
            ),
            format!(
                r#"<body><main class="post-content"><article class="post"><div class="entry-content"><p>{}</p></div></article></main></body>"#,
                "prose, ".repeat(80)
            ),
        ];
        pages.extend(
            paths
                .iter()
                .map(|p| std::fs::read_to_string(p).unwrap_or_default()),
        );
        let mut compared = 0usize;
        for html in &pages {
            let doc = Document::from(html.as_str());
            let (index, got) = entry_candidates(&doc);
            let expected = entry_candidates_reference(&doc);
            assert_eq!(got.len(), expected.len());
            for (g, e) in got.iter().zip(&expected) {
                assert_eq!(g.node.id, e.node.id);
                assert_eq!(index.place_of(&e.node), Some(g.place));
                assert_eq!(g.score.to_bits(), e.score.to_bits());
                assert_eq!(g.selector_index, e.selector_index);
            }
            compared += got.len();
            let chosen = find_main_content(&doc, &Options::default());
            if !expected.is_empty()
                && !(expected.len() == 1 && tag_name(&expected[0].node) == "body")
            {
                assert_eq!(
                    chosen.map(|n| n.id),
                    choose_reference(expected).map(|n| n.id)
                );
            }
        }
        assert!(compared > 500, "{compared}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The footnote pass runs before the selector pass: it removes every footnote list in the content
    /// root and re-emits in `#footnotes` the notes it can collect -- here an item with an id, cited
    /// or not -- so the selector pass's footnote check decides none of these shapes. Upstream
    /// defuddle answers the same (`test_footnote_shapes_answer_as_upstream` compares the engines on
    /// these shapes); a change that hands one of them to the selector pass must still answer so.
    #[test]
    fn footnote_lists_in_matched_wrappers_answer_as_upstream_does() {
        let prose: String = (0..12)
            .map(|i| format!("<p>Paragraph {i} of an article long enough for the content root to be this article.</p>"))
            .collect();
        let note = "Smith, J. A history of the cited source. 1931.";
        // (shape, the list in its wrapper, whether the body cites it, whether its note is kept)
        let shapes = [
            (
                "bibliography in .sidebar",
                format!(
                    r#"<div class="sidebar"><section role="doc-bibliography"><ol><li>{note}</li></ol></section></div>"#
                ),
                false,
                false,
            ),
            (
                "ol.references in footer",
                format!(r#"<footer><ol class="references"><li>{note}</li></ol></footer>"#),
                false,
                false,
            ),
            (
                "ul.ltx_biblist in .sidebar",
                format!(
                    r#"<div class="sidebar"><ul class="ltx_biblist"><li>{note}</li></ul></div>"#
                ),
                false,
                false,
            ),
            (
                "ol.footnotes in footer",
                format!(r#"<footer><ol class="footnotes"><li>{note}</li></ol></footer>"#),
                false,
                false,
            ),
            (
                "cited endnotes, an item with an id, in footer",
                format!(
                    r#"<footer><section role="doc-endnotes"><ol><li id="fn1">{note}</li></ol></section></footer>"#
                ),
                true,
                true,
            ),
            (
                "child of footnotes-footer",
                format!(
                    r#"<div class="footnotes-footer"><div class="article-share">{note}</div></div>"#
                ),
                false,
                false,
            ),
            (
                "uncited ol.references, an item with an id, in footer",
                format!(r#"<footer><ol class="references"><li id="fn1">{note}</li></ol></footer>"#),
                false,
                true,
            ),
            (
                "cited ol.references, an item without an id, in footer",
                format!(r#"<footer><ol class="references"><li>{note}</li></ol></footer>"#),
                true,
                false,
            ),
        ];
        for (shape, block, cited, kept) in shapes {
            let reference = if cited {
                "<sup><a href='#fn1'>1</a></sup>"
            } else {
                ""
            };
            let html = format!(
                "<html><body><nav>menu</nav><article><h1>T</h1>{prose}<p>Claim.{reference}</p>{block}</article></body></html>"
            );
            for divergences in [Divergences::default(), HARK] {
                let content = parse_with(&html, Some("https://example.org/a"), &divergences);
                assert!(
                    content.contains("Claim."),
                    "{shape}, {divergences:?}: the article is lost: {content}"
                );
                assert_eq!(
                    content.contains("history of the cited"),
                    kept,
                    "{shape}, {divergences:?}: {content}"
                );
            }
        }
    }

    /// ~60 words of prose, enough for a candidate to clear the 50-word gate on its own.
    const PROSE: &str = "Lorem ipsum dolor sit amet, consectetur adipiscing elit, sed do eiusmod \
        tempor incididunt ut labore et dolore magna aliqua. Ut enim ad minim veniam, quis \
        nostrud exercitation ullamco laboris nisi ut aliquip ex ea commodo consequat. Duis aute \
        irure dolor in reprehenderit in voluptate velit esse cillum dolore eu fugiat nulla \
        pariatur excepteur sint occaecat.";

    /// A run rooted at the body of a page that one form wraps -- the root the scorer settles on for
    /// ASP.NET and DotNetNuke pages -- keeps the form's prose only under `keep_content_forms`.
    #[test]
    fn a_run_rooted_above_a_page_wide_form_keeps_its_prose_under_the_switch() {
        let html = format!(
            r#"<html><body><form id="form1" action="./"><div class="menu"><a href="/">Home</a></div>
               <div><h2>Our seminar</h2><p>{PROSE}</p></div><button>Register</button></form></body></html>"#
        );
        let run = |keep_content_forms: bool| {
            parse_internal(
                &html,
                &Options {
                    content_selector: Some("body".into()),
                    keep_content_forms,
                    ..Default::default()
                },
            )
            .content
        };
        assert!(
            !run(false).contains("Lorem ipsum"),
            "the control: upstream deletes the form"
        );
        let kept = run(true);
        assert!(
            kept.contains("Lorem ipsum") && kept.contains("Our seminar"),
            "{kept}"
        );
        assert!(
            !kept.contains("<form") && !kept.contains("Register"),
            "{kept}"
        );
    }

    /// Every rung runs with the base run's `keep_content_forms`: listing cards a partial selector names, each in an
    /// add-to-basket form, go in the first run and come back on rung 1, which keeps the partial-named cards, only
    /// under the switch.
    #[test]
    fn the_ladders_rungs_keep_the_base_runs_forms_switch() {
        let card = |n: usize| {
            format!(
                r#"<form action="/basket"><div class="post-preview"><h2>Card {n}</h2><p>{PROSE}</p></div>
                   <button>Add to basket</button></form>"#
            )
        };
        let html = format!(
            "<html><body><main>{}</main></body></html>",
            (0..3).map(card).collect::<String>()
        );
        let (content, report) = parse_reported_with(&html, None, &GUARD);
        assert!(
            !content.contains("Lorem ipsum"),
            "the control: without the switch no rung keeps the cards: {content}"
        );
        assert_eq!(report.content_forms_unwrapped, 0);
        let (content, report) = parse_reported_with(&html, None, &HARK);
        assert!(
            content.contains("Lorem ipsum") && content.contains("Card 2"),
            "{content}"
        );
        assert_eq!(
            (report.rung, report.content_forms_unwrapped),
            ("partial_selectors_off", 3)
        );
    }

    /// `formula_images` reaches a parse: AoPS's formula images without a command become `<math>` with their delimiters
    /// gone under HarkParser's configuration, and stay images without it. A display image 16 pixels high, which the
    /// small-image removal took, is spared; and an image's own `$$` makes a block mid-sentence, while a lone `$` alone
    /// in its paragraph is a block, as upstream places such an image.
    #[test]
    fn the_formula_image_switch_reaches_the_parse() {
        let src = "https://latex.artofproblemsolving.com/8/3/e/83ef.png";
        let html = format!(
            r#"<html><body><article><h1>A sum</h1><p>{PROSE}</p>
               <p>Do not answer with <img src="{src}" class="latex" alt="$x=y=z=0$" width="110" height="16">
               only; show that</p><p><img src="{src}" class="latexcenter" alt="$$a+b=c$$" width="90" height="40"></p>
               <p>and that <img src="{src}" class="latexcenter" alt="$$z+3$$" width="60" height="16"> holds,</p>
               <p><img src="{src}" class="latex" alt="$y-1$" width="40" height="16"></p>
               <p>{PROSE}</p></article></body></html>"#
        );
        let (upstream, _) = parse_reported_with(&html, None, &Divergences::default());
        assert!(!upstream.contains("<math"), "the control: {upstream}");
        assert!(
            !upstream.contains("z+3"),
            "the control: removed as a small image: {upstream}"
        );
        let (hark, _) = parse_reported_with(&html, None, &HARK);
        for written in [
            r#"display="inline" data-latex="x=y=z=0""#,
            r#"display="block" data-latex="a+b=c""#,
            r#"display="block" data-latex="z+3""#,
            r#"display="block" data-latex="y-1""#,
        ] {
            assert!(hark.contains(written), "{written}: {hark}");
        }
    }

    /// The formula departures reach a parse under HarkParser's configuration, each against upstream's answer: a
    /// QuickLaTeX image 12 pixels high, which the small-image removal took, becomes its formula; Doxygen's formula in
    /// a `<picture>` survives the picture rule; a heading keeps its formula delimited rather than bare; a list of
    /// congruences near the content's edge is kept; and a MathJax 2 script whose preview's image sits with it in a
    /// styling span keeps its formula.
    #[test]
    fn the_formula_departures_reach_the_parse() {
        let html = format!(
            r#"<html><head><script src="https://cdn.example.org/mathjax/MathJax.js"></script></head><body><article>
               <h1>Notes</h1><p>Two facts.</p><ul><li>\(7x\equiv 8\) (mod \(15\))</li><li>\(4x\equiv 3\) (mod \(9\))</li></ul>
               <p>{PROSE}</p>
               <h2>Solve <img src="/ql-cache/quicklatex.com-4391dab1_l3.png" class="ql-img-inline-formula" alt="\sqrt{{x}}=2" title="Rendered by QuickLaTeX.com"> for x</h2>
               <p>Point <img src="/ql-cache/quicklatex.com-55aa_l3.png" class="ql-img-inline-formula" alt="B" height="12" width="14"> lies on the line.</p>
               <p>From an input <picture><source srcset="form_0_dark.png" media="(prefers-color-scheme: dark)"><img class="formulaInl" alt="$\alpha$" src="form_0.png"></picture>-complex.</p>
               <p><span style="font-size: 18pt;"><span class="MathJax_Preview"><img class="tex" src="placeholder.svg"></span><script type="math/tex">n=-\frac{{c}}{{b}}</script></span></p>
               <p>{PROSE}</p></article></body></html>"#
        );
        let (upstream, _) = parse_reported_with(&html, None, &Divergences::default());
        for (lost, why) in [
            (r#"data-latex="B""#, "a small image"),
            (r#"data-latex="\alpha""#, "the picture rule"),
            (
                r"<h2>Solve \sqrt{x}=2 for x</h2>",
                "the heading is flat text",
            ),
            (r#"data-latex="n=-\frac{c}{b}""#, "the image wrapper rule"),
        ] {
            assert_eq!(
                upstream.contains(lost),
                why == "the heading is flat text",
                "the control, {why}: {upstream}"
            );
        }
        assert!(
            !upstream.contains("equiv"),
            "the control drops the list: {upstream}"
        );
        let (hark, _) = parse_reported_with(&html, None, &HARK);
        for kept in [
            r#"data-latex="B""#,
            r#"data-latex="\alpha""#,
            r#"<h2>Solve <math xmlns="http://www.w3.org/1998/Math/MathML" display="inline" data-latex="\sqrt{x}=2">"#,
            r#"data-latex="n=-\frac{c}{b}""#,
            r"<li>\(7x\equiv 8\) (mod \(15\))</li>",
        ] {
            assert!(hark.contains(kept), "{kept}: {hark}");
        }
    }

    /// `convert_mathml` reaches the standardize pass of a parse: an article's bare MathML is converted under
    /// HarkParser's configuration and keeps upstream's flattened text without it.
    #[test]
    fn the_math_switch_reaches_the_standardize_pass() {
        let html = format!(
            r#"<html><body><article><h1>Strain</h1><p>{PROSE}</p>
               <p>The normal strain <math><msub><mi>ε</mi><mi>XX</mi></msub></math> is measured along X.</p>
               <p>{PROSE}</p></article></body></html>"#
        );
        let (upstream, _) = parse_reported_with(&html, None, &Divergences::default());
        assert!(
            upstream.contains(r#"data-latex="εXX""#),
            "the control: {upstream}"
        );
        let (converted, _) = parse_reported_with(&html, None, &HARK);
        assert!(converted.contains("_{XX}"), "{converted}");
    }

    /// `attach_sup_sub` reaches the standardize pass of a parse: an article's formula keeps its counts on its symbols
    /// under HarkParser's configuration and is spaced apart without it.
    #[test]
    fn the_sup_sub_switch_reaches_the_standardize_pass() {
        let html = format!(
            r#"<html><body><article><h1>Benzene</h1><p>{PROSE}</p>
               <p>Styrene, C<sub>8</sub>H<sub>8</sub>, is a liquid at 20<sup>o</sup>C.</p>
               <p>{PROSE}</p></article></body></html>"#
        );
        let (upstream, _) = parse_reported_with(&html, None, &Divergences::default());
        assert!(
            upstream.contains("C <sub>8</sub> H <sub>8</sub>"),
            "the control: {upstream}"
        );
        let (attached, _) = parse_reported_with(&html, None, &HARK);
        assert!(
            attached.contains("C<sub>8</sub>H<sub>8</sub>, is a liquid at 20<sup>o</sup>C."),
            "{attached}"
        );
    }

    const ARTICLE: &str = r#"<html><body>
        <nav><a href="/">Home</a></nav>
        <article><h1>The Headline</h1>
          <p>The quick brown fox jumps over the lazy dog. The quick brown fox jumps over.</p>
        </article>
        <footer><p>Copyright 2026</p></footer></body></html>"#;

    /// The shape of upstream's `issues--162-aria-hidden-main-content`: the article lives inside
    /// an aria-hidden overlay, which the exact selectors correctly remove on the first pass.
    /// Only the ladder gets the content back.
    const HIDDEN_ARTICLE: &str = r#"<html><body><main>
        <div class="updates-overlay" aria-hidden="true"><div class="letter-body">
          <p>Hello, we believe in building in the open and sharing progress publicly with people
             who care about resilient infrastructure, peer-to-peer systems and practical tools.</p>
          <p>This invitation outlines the next steps, the timeline we are working to, and how to
             reach us if any of it sounds like something you would want to be part of.</p>
        </div></div>
        <div id="fps">FPS: --</div></main>
        <div id="site-footer">EARENDIL INC.</div></body></html>"#;

    /// Measured and accepted (forms-ab-2): kept form text can clear the base run's 50-word bar on its own, and the
    /// ladder then stops before the hidden rungs that find the page's text. Running the ladder twice, once with forms
    /// deleted and once with them kept, and keeping the answer with more words fixed this case but lost paired
    /// precision, 239 wins to 302 losses (p = 0.008) against 261 to 305 (n.s.) for one ladder, both as first judged,
    /// before the switch was narrowed: it also undid the pages where keeping the form had replaced a menu with the
    /// page's text.
    #[test]
    fn today_a_kept_form_can_stop_the_ladder_before_the_rung_that_finds_the_text() {
        let html = format!(
            r#"<html><body><main>
               <div class="updates-overlay" aria-hidden="true"><div class="letter-body"><p>{PROSE}</p><p>{PROSE}</p></div></div>
               <form id="apply"><p>A short note the applicant reads before sending a CV: please attach a PDF or a Word
               document, give two referees we may contact, and tell us where you saw the advert. We read every
               application and reply to those we shortlist within two weeks. Interviews are held in person at our
               office.</p><input name="cv"></form></main></body></html>"#
        );
        let (content, _) = parse_reported_with(&html, None, &HARK);
        assert!(
            content.contains("referees") && !content.contains("Lorem ipsum"),
            "{content}"
        );
        let (content, _) = parse_reported_with(&html, None, &GUARD);
        assert!(
            content.contains("Lorem ipsum"),
            "the control: without the switch the hidden rungs find it"
        );
    }

    #[test]
    fn keeps_main_content_and_drops_scripts() {
        assert!(parse(ARTICLE, None).contains("The quick brown fox"));
    }

    #[test]
    fn blank_input_returns_empty() {
        for blank in ["", "   ", "\n\t "] {
            assert_eq!(parse(blank, None), "");
        }
    }

    #[test]
    fn malformed_input_does_not_panic() {
        for html in [
            "<html><body><p>",
            "<div></div>",
            "<<<>>>",
            "not html at all",
        ] {
            let _ = parse(html, None);
        }
    }

    /// A `<meta http-equiv=content-type>` whose content ends at the word `charset`, or at whitespace
    /// after it, in three spellings: unquoted and cut by a space, as crawled pages write it
    /// (`=iso-8859-9` is then an attribute of its own); quoted, with whitespace after the word; and
    /// with a character reference, which no scan of the raw markup would find. html5ever 0.39.0 read
    /// one byte past such a value and panicked; see `vendor/README.md`.
    const CHARSET_CUT_SHORT: [&str; 3] = [
        "<meta http-equiv=content-type content=text/html;charset =iso-8859-9 />",
        "<meta http-equiv=\"Content-Type\" content=\"text/html; charset \t\">",
        r#"<meta http-equiv="content-type" content="text/html;charse&#116;">"#,
    ];

    #[test]
    fn a_meta_charset_cut_short_does_not_panic() {
        let page = |head: &str, body: &str| {
            format!("<html><head>{head}</head><body><article>{body}<p>{PROSE}</p></article></body></html>")
        };
        let bare = parse(&page("", ""), None);
        assert!(bare.contains("Lorem ipsum"), "{bare}");
        for meta in CHARSET_CUT_SHORT {
            // The tag leaves the answer unchanged: html5ever's driver ignores any encoding it reports.
            assert_eq!(parse(&page(meta, ""), None), bare, "{meta}");
            // The tree builder reads a <meta> in the body by the same rule as one in the head.
            assert!(
                parse(&page("", meta), None).contains("Lorem ipsum"),
                "{meta}"
            );
        }
    }

    #[test]
    fn the_first_pass_alone_loses_an_aria_hidden_article() {
        // Not a bug being asserted -- this documents *why* the ladder exists. The single pass is
        // behaving correctly; recovery is a separate mechanism.
        let single = parse_internal(HIDDEN_ARTICLE, &Options::default());
        assert!(
            !single.content.contains("resilient infrastructure"),
            "expected the single pass to strip the overlay, got: {}",
            single.content
        );
    }

    #[test]
    fn the_ladder_recovers_an_aria_hidden_article() {
        let out = parse(HIDDEN_ARTICLE, None);
        assert!(
            out.contains("resilient infrastructure"),
            "ladder failed to recover: {out}"
        );
        assert!(
            !out.contains("EARENDIL"),
            "should re-root at the subtree, not keep the whole body"
        );
    }

    #[test]
    fn largest_hidden_subtree_is_found_and_addressable() {
        let doc = Document::from(HIDDEN_ARTICLE);
        for guard in [false, true] {
            let (selector, refused) = find_largest_hidden_content_selector(&doc, guard);
            let selector = selector.expect("should find the overlay");
            assert_eq!(selector, "body > main > div.updates-overlay");
            assert_eq!(refused, 0, "an article in an overlay is not furniture");
            // The generated path must actually resolve, or rung 3 silently does nothing.
            assert!(
                doc.try_select(&selector).is_some(),
                "generated selector must match: {selector}"
            );
        }
    }

    /// A thin page whose only hidden text is a sign-up modal -- the talentup.io shape, where rung 3
    /// re-rooted at the modal and shipped its form copy instead of the report.
    const HIDDEN_MODAL: &str = r#"<html><body><main><h1>Denmark Salary Report</h1>
        <p>Short teaser.</p></main>
        <div id="signup-modal" class="hs-overlay hidden fixed inset-0"><div class="card">
          <h5>Welcome to the salary platform</h5>
          <p>Please select whether you are joining as a company or as an individual employee so we
             can set up the account the right way for you and your team.</p>
          <div id="step3" class="w-full hidden"><h2>Tell us about yourself</h2>
            <p>This information helps us personalize your experience and connect you with your team.
               You can update it anytime in your profile settings, and nothing you enter here is
               shared with anyone outside your company.</p></div>
          <div id="step4" class="w-full hidden"><h2>Verify your account</h2>
            <p>Check your inbox for the verification code and enter it below. This helps us confirm
               your identity and keep your account secure, and the code expires after ten minutes
               so request a new one if it has.</p></div>
        </div></div></body></html>"#;

    #[test]
    fn the_guard_refuses_a_hidden_modal_and_everything_inside_it() {
        let doc = Document::from(HIDDEN_MODAL);
        let (open, refused) = find_largest_hidden_content_selector(&doc, false);
        assert_eq!(open.as_deref(), Some("body > div#signup-modal"));
        assert_eq!(refused, 0);
        // The steps are `.hidden` too, and would be the next-largest roots without the ancestor walk.
        let (guarded, refused) = find_largest_hidden_content_selector(&doc, true);
        assert_eq!(guarded, None);
        assert_eq!(refused, 3);

        let (_, upstream) = parse_reported(HIDDEN_MODAL, None);
        assert_eq!(upstream.rung, "hidden_root");
        let (content, report) = parse_reported_with(HIDDEN_MODAL, None, &GUARD);
        assert_ne!(report.rung, "hidden_root");
        assert_eq!(report.hidden_roots_refused, 3);
        assert!(!content.contains("verification code"), "{content}");
    }

    #[test]
    fn the_guard_keeps_rung_two_from_taking_the_same_modal_whole() {
        // Two hidden pieces of furniture inside the content root. Upstream's rung 3 tries the larger but loses (under
        // 70% of rung 2's words), so rung 2's answer, with both, stands. The divs are named with words upstream's
        // partial selectors do not match (`gdpr`, `login`): furniture they do match, rung 2 strips anyway.
        let modal = format!(
            r#"<html><body><main><h1>Salary report</h1><p>A short teaser.</p>
               <div class="gdpr hidden"><p>{}</p></div>
               <div class="login hidden"><p>{}</p></div></main></body></html>"#,
            "We use cookies to measure how this site is used and to improve it. ".repeat(4),
            "Create an account to see the full report today. ".repeat(5)
        );
        let (content, upstream) = parse_reported(&modal, None);
        assert_eq!(
            upstream.rung, "hidden_kept",
            "the control: upstream keeps the modal whole"
        );
        assert!(content.contains("Create an account"), "{content}");
        let (content, report) = parse_reported_with(&modal, None, &GUARD);
        assert_ne!(report.rung, "hidden_kept");
        assert!(!content.contains("Create an account"), "{content}");
    }

    #[test]
    fn a_dialog_refuses_what_it_holds_and_a_visible_wrapper_refuses_nothing() {
        let words = "word ".repeat(40);
        let in_dialog = format!(
            r#"<body><div role="dialog"><div class="hidden"><p>{words}</p></div></div></body>"#
        );
        let doc = Document::from(in_dialog.as_str());
        assert_eq!(find_largest_hidden_content_selector(&doc, true), (None, 1));
        // An ASP.NET page wraps everything in one visible <form>; a body class can name a menu.
        // Neither is the hidden subtree, so neither may refuse it.
        let wrapped = format!(
            r#"<body class="has-navbar"><form id="aspnetForm"><div aria-hidden="true">
               <article><p>{words}</p></article></div></form></body>"#
        );
        let doc = Document::from(wrapped.as_str());
        let (selector, refused) = find_largest_hidden_content_selector(&doc, true);
        assert!(selector.is_some());
        assert_eq!(refused, 0);
    }

    #[test]
    fn every_kind_of_furniture_is_refused() {
        let words = "word ".repeat(40);
        for page in [
            format!(r#"<body><nav class="hidden"><p>{words}</p></nav></body>"#),
            format!(r#"<body><aside hidden><p>{words}</p></aside></body>"#),
            format!(r#"<body><form class="hidden"><p>{words}</p></form></body>"#),
            format!(r#"<body><div class="hidden" role="navigation"><p>{words}</p></div></body>"#),
            format!(r#"<body><dialog><div class="hidden"><p>{words}</p></div></dialog></body>"#),
            format!(
                r#"<body><div role="alertdialog"><div class="hidden"><p>{words}</p></div></div></body>"#
            ),
            format!(
                r#"<body><div aria-modal="true"><div class="hidden"><p>{words}</p></div></div></body>"#
            ),
            // every tag and role of the lists, written out so that a slip in either fails here
            format!(r#"<body><header class="hidden"><p>{words}</p></header></body>"#),
            format!(r#"<body><footer hidden><p>{words}</p></footer></body>"#),
            format!(r#"<body><menu hidden><p>{words}</p></menu></body>"#),
            format!(r#"<body><div class="hidden" role="banner"><p>{words}</p></div></body>"#),
            format!(
                r#"<body><div class="hidden" role="complementary"><p>{words}</p></div></body>"#
            ),
            format!(r#"<body><div class="hidden" role="contentinfo"><p>{words}</p></div></body>"#),
            format!(r#"<body><div class="hidden" role="form"><p>{words}</p></div></body>"#),
            format!(r#"<body><div class="hidden" role="menu"><p>{words}</p></div></body>"#),
            format!(r#"<body><div class="hidden" role="menubar"><p>{words}</p></div></body>"#),
            format!(r#"<body><div class="hidden" role="search"><p>{words}</p></div></body>"#),
            format!(r#"<body><div class="hidden" role="toolbar"><p>{words}</p></div></body>"#),
            format!(r#"<body><div class="hidden" role="tooltip"><p>{words}</p></div></body>"#),
        ] {
            let doc = Document::from(page.as_str());
            assert_eq!(
                find_largest_hidden_content_selector(&doc, true),
                (None, 1),
                "{page}"
            );
        }
        let plain =
            format!(r#"<body><div class="hidden" role="region"><p>{words}</p></div></body>"#);
        let doc = Document::from(plain.as_str());
        let (selector, refused) = find_largest_hidden_content_selector(&doc, true);
        assert!(
            selector.is_some() && refused == 0,
            "the control: a role not on the list"
        );
    }

    #[test]
    fn today_an_articles_own_hidden_header_is_refused() {
        // Pinned, not endorsed: the walk starts at the candidate, so an article's own header, hidden and the largest
        // hidden subtree, is refused by its tag where upstream re-roots at it. None of ab-1's 607 pages with a refusal
        // has this shape; telling it from a banner is a follow-up that needs judging of its own.
        let page = format!(
            r#"<html><body><main><article><header class="entry-header" hidden><h1>A post</h1><p>{}</p></header><p>A short teaser.</p></article></main></body></html>"#,
            "The opening paragraph of the post sits in its header on this theme. ".repeat(4)
        );
        let (content, upstream) = parse_reported(&page, None);
        assert_eq!(
            upstream.rung, "hidden_root",
            "the control: upstream re-roots at the header"
        );
        assert!(content.contains("opening paragraph"), "{content}");
        let (content, report) = parse_reported_with(&page, None, &GUARD);
        assert_eq!(report.hidden_roots_refused, 1);
        assert!(!content.contains("opening paragraph"), "{content}");
    }

    /// The guard's page of collapsed answers with a hidden cookie banner after `<main>`.
    fn answers_and_a_banner_outside() -> String {
        let answers: String = (0..4)
            .map(|i| {
                format!(
                    r#"<div class="faq-answer hidden"><p>Answer {i}: the opening hours change with the season and the staff post them at the front desk every Monday morning before ten o'clock.</p></div>"#
                )
            })
            .collect();
        format!(
            r#"<html><body><main><h1>Frequently asked questions</h1>{answers}</main><div class="cookie-banner hidden"><p>{}</p></div></body></html>"#,
            "We use cookies to measure how this site is used. ".repeat(4)
        )
    }

    #[test]
    fn today_furniture_outside_the_root_still_stops_rung_two() {
        // Pinned, not endorsed: the skip counts refused furniture anywhere on the page, though rung 2 answers with the
        // content root and furniture outside it costs nothing there. Upstream recovers these collapsed answers and
        // the guard loses them. Counting only furniture inside the root is a follow-up that needs judging of its own.
        let page = answers_and_a_banner_outside();
        let (content, upstream) = parse_reported(&page, None);
        assert_eq!(upstream.rung, "hidden_kept");
        assert!(content.contains("opening hours"), "{content}");
        let (content, report) = parse_reported_with(&page, None, &GUARD);
        assert_eq!((report.rung, report.hidden_roots_refused), ("base", 1));
        assert!(!content.contains("opening hours"), "{content}");
    }

    #[test]
    fn today_rung_two_keeps_refused_furniture_beside_a_real_hidden_root() {
        // Pinned, not endorsed: the guard refuses the banner as a root, but the overlay is a hidden root worth having,
        // so the hidden rungs run, and rung 2 -- keeping every hidden element of the content root -- wins with the
        // banner in it. Dropping refused subtrees from rung 2 is a follow-up that needs judging of its own.
        let page = format!(
            r#"<html><body><main><div class="updates-overlay" aria-hidden="true"><div class="letter-body"><p>Hello, we believe in building in the open and sharing progress publicly with people who care about resilient infrastructure, peer-to-peer systems and practical tools.</p><p>This invitation outlines the next steps, the timeline we are working to, and how to reach us if any of it sounds like something you would want to be part of.</p></div></div><div id="fps">FPS: --</div><div class="cookie-banner hidden"><p>{}</p></div></main></body></html>"#,
            "We use cookies to measure how this site is used. ".repeat(5)
        );
        let (content, report) = parse_reported_with(&page, None, &GUARD);
        assert_eq!(
            (report.rung, report.hidden_roots_refused),
            ("hidden_kept", 1)
        );
        assert!(
            content.contains("We use cookies") && content.contains("resilient infrastructure"),
            "{content}"
        );
    }

    #[test]
    fn today_furniture_inside_an_unnamed_hidden_wrapper_is_taken() {
        // Pinned, not endorsed: the guard reads the hidden root and its hidden ancestors, never what the root holds,
        // so a banner mounted in an unnamed portal is re-rooted at as upstream does. Reading inside the root is a
        // follow-up that needs judging of its own.
        let page = format!(
            r#"<html><body><main><h1>Salary report</h1><p>A short teaser.</p></main><div aria-hidden="true" class="js-portal"><div class="cookie-banner"><p>{}</p></div></div></body></html>"#,
            "We use cookies to measure how this site is used and to improve it. ".repeat(5)
        );
        let (content, report) = parse_reported_with(&page, None, &GUARD);
        assert_eq!(
            (report.rung, report.hidden_roots_refused),
            ("hidden_root", 0)
        );
        assert!(content.contains("We use cookies"), "{content}");
        let named = page.replace("js-portal", "cookie-portal");
        let (content, report) = parse_reported_with(&named, None, &GUARD);
        assert_eq!(
            report.hidden_roots_refused, 1,
            "the control: a named wrapper is refused"
        );
        assert!(!content.contains("We use cookies"), "{content}");
    }

    #[test]
    fn today_variant_class_or_style_hidden_content_is_not_weighed() {
        // Pinned, not endorsed: the skip weighs only what HIDDEN_SKIP matches, but rung 2 also restores what an
        // inline style or a variant class hides. Mintlify's docs keep the article in `empty:hidden` and the sidebar in
        // `hidden lg:block`: the guard refuses the sidebar, skips rung 2, and the article is lost -- 5 of f3's 45
        // paired retention losses on ab-1. Weighing what rung 2 restores is a follow-up that needs judging of its own.
        let links: String = (0..10)
            .map(|i| format!(r#"<li><a href="/docs/page-{i}">Guide page number {i}</a></li>"#))
            .collect();
        let article: String = (0..8)
            .map(|i| format!("Step {i}: configure the cohort filters and the sampling rate before you save the flow. "))
            .collect();
        for hiding in [
            r#"class="mdx-content relative mt-8 prose empty:hidden""#,
            r#"class="mdx-content" style="display:none""#,
        ] {
            let page = format!(
                r#"<html><body><nav id="sidebar" class="z-20 hidden lg:block sticky"><ul>{links}</ul></nav><main id="content-container"><h1>Define a QA cohort</h1><div {hiding}><p>{article}</p></div><p>Was this page helpful?</p></main></body></html>"#
            );
            let (content, upstream) = parse_reported(&page, None);
            assert_eq!(
                upstream.rung, "hidden_kept",
                "the control: rung 2 restores the article ({hiding})"
            );
            assert!(content.contains("configure the cohort"), "{content}");
            let (content, report) = parse_reported_with(&page, None, &GUARD);
            assert_eq!(
                (report.rung, report.hidden_roots_refused),
                ("base", 1),
                "{hiding}"
            );
            assert!(!content.contains("configure the cohort"), "{content}");
        }
    }

    /// The guard's reading of a class or id.
    fn names_furniture(name: &str) -> bool {
        crate::dom::names_any(name, &FURNITURE_WORDS)
    }

    #[test]
    fn each_furniture_word_names_furniture_on_its_own() {
        // Written out, not read from the list, so a word deleted or misspelt there fails here.
        for word in [
            "a11y",
            "cart",
            "consent",
            "cookie",
            "cookies",
            "dialog",
            "drawer",
            "dropdown",
            "gdpr",
            "lightbox",
            "login",
            "menu",
            "minicart",
            "modal",
            "nav",
            "navbar",
            "navigation",
            "newsletter",
            "offcanvas",
            "popup",
            "register",
            "search",
            "sidebar",
            "signin",
            "signup",
            "toolbar",
        ] {
            assert!(names_furniture(&format!("site-{word}-panel")), "{word}");
        }
        assert!(!names_furniture("site-content-panel"), "the control");
    }

    #[test]
    fn furniture_names_are_whole_words() {
        for name in [
            "signup-modal",
            "offCanvasMenu",
            "cookie_banner",
            "sign-up-form",
            "SearchModal",
        ] {
            assert!(names_furniture(name), "{name}");
        }
        for name in [
            "research-paper",
            "updates-overlay",
            "entry-header",
            "navigator-guide",
            "",
            // a pair is joined inside one class only: these are not lightbox, menu and newsletter
            "updates-overlay bg-light box",
            "category-men u-cf",
            "news letter-spacing-2",
        ] {
            assert!(!names_furniture(name), "{name}");
        }
        assert!(
            names_furniture("updates-overlay light-box"),
            "a pair inside one class"
        );
        assert!(
            FURNITURE_WORDS.windows(2).all(|w| w[0] < w[1]),
            "FURNITURE_WORDS must stay sorted: names_furniture binary-searches it"
        );
    }

    /// The form widget lists are the guard's, less the shop words and the `form` role, plus the widgets only a form
    /// is; the words sorted, since they are binary-searched.
    #[test]
    fn the_form_widget_lists_follow_the_guards() {
        use crate::removals::selectors::{FORM_FURNITURE_ROLES, FORM_FURNITURE_WORDS};
        let mut words: Vec<&str> = FURNITURE_WORDS
            .iter()
            .copied()
            .filter(|w| !["cart", "minicart", "menu"].contains(w))
            .collect();
        words.extend([
            "comment",
            "commentform",
            "comments",
            "loginform",
            "lostpasswordform",
            "privacy",
            "registerform",
            "searchform",
            "subscribe",
        ]);
        words.sort_unstable();
        assert_eq!(words, FORM_FURNITURE_WORDS);
        let roles: Vec<&str> = FURNITURE_ROLES
            .iter()
            .copied()
            .filter(|r| *r != "form")
            .collect();
        assert_eq!(roles, FORM_FURNITURE_ROLES);
    }

    #[test]
    fn element_selector_drops_css_unsafe_classes() {
        let doc =
            Document::from(r#"<body><div class="sm:pt-[131px] card"><p id="x">t</p></div></body>"#);
        let node = doc.select("#x").nodes()[0];
        assert_eq!(element_selector(&node), "body > div.card > p#x");
    }

    #[test]
    fn a_healthy_page_does_not_trigger_the_ladder() {
        // Rung 1 fires below 200 words and would only be *accepted* on a doubling, so a normal
        // article must come back unchanged from the first pass.
        let long = format!(
            "<html><body><article>{}</article></body></html>",
            "<p>The quick brown fox jumps over the lazy dog and keeps on running.</p>".repeat(30)
        );
        assert_eq!(
            parse(&long, None),
            parse_internal(&long, &Options::default()).content
        );
    }

    #[test]
    fn the_content_element_is_part_of_the_output() {
        // `table-layout--blogger-two-column` in miniature. Upstream emits `mainContent.outerHTML`,
        // so when the content element is a layout table's cell the `<td>` wrapper is in the
        // output; emitting only its children turns an empty markdown conversion into prose, and
        // the port then reports content on a page where the pipeline as a whole produces none.
        let table_layout = format!(
            r#"<html><body><table><tr>
                 <td width="*"><table><tr><td><h1>Thoughts on various topics</h1>
                   <p>{PROSE}</p></td></tr></table></td>
                 <td width="150"><a href="/a">Archive</a></td>
               </tr></table></body></html>"#
        );
        assert!(parse(&table_layout, None).starts_with("<td>"));

        // The same rule for the other wrapper the search can land on: a page with no semantic
        // container falls back to <body>, and upstream emits that element too.
        let no_container = format!("<html><body><h1>A Page</h1><p>{PROSE}</p></body></html>");
        assert!(parse(&no_container, None).starts_with("<body>"));

        // And an ordinary article page keeps its <article>, rather than being unwrapped.
        assert!(parse(ARTICLE, None).starts_with("<article>"));
    }

    #[test]
    fn a_grid_of_cards_keeps_the_container() {
        // The shape of `general--multi-article-portfolio`: sections of `<article class="card">`
        // inside a `<main>`. `article` is entry point 13 and `main` is 15, so on selector
        // priority alone every card (280) outranks the container (200) and the port used to
        // return one card. The content score is what puts the container back on top: upstream
        // scores main at 350 against the best card's 317.
        let doc = Document::from(
            r#"<html><body><main id="main-content"><h1>Jane Roe</h1>
              <p>Researcher and engineer. This page lists selected work and education.</p>
              <section id="experience">
                <article class="card"><h3>Staff Engineer</h3><p>Built distributed indexing
                  systems, and led the migration of the ingestion pipeline onto streaming.</p>
                </article>
                <article class="card"><h3>Senior Engineer</h3><p>Worked on query planning,
                  caching layers and the storage format used by the analytics team.</p>
                </article>
              </section>
              <section id="publications">
                <article class="card"><h3>On Indexing</h3><p>A paper about inverted indexes and
                  the trade-offs between compression and random access speed.</p></article>
                <article class="card"><h3>On Caching</h3><p>A note on cache admission policies
                  and how they interact with skewed request distributions.</p></article>
              </section></main></body></html>"#,
        );
        let main = find_main_content(&doc, &Options::default()).expect("a content element");
        assert_eq!(main.attr("id").as_deref(), Some("main-content"));
    }

    #[test]
    fn a_single_long_article_still_beats_the_main_around_it() {
        // The other side of the same rule: one real article inside `<main>`, and the article
        // wins -- both on priority and on score, since the surrounding nav dilutes the parent.
        let doc = Document::from(format!(
            r#"<html><body><main id="main-content">
              <nav><a href="/">Home</a> <a href="/about">About</a></nav>
              <article id="story"><h1>The Headline</h1><p>{PROSE}</p><p>{PROSE}</p></article>
              </main></body></html>"#
        ));
        let main = find_main_content(&doc, &Options::default()).expect("a content element");
        assert_eq!(main.attr("id").as_deref(), Some("story"));
    }

    #[test]
    fn no_template_content_reaches_the_output() {
        // A shadow root on a custom element and an inert template beside it, both inside the
        // article. Hoisting put both marked strings into the text; upstream emits neither, since
        // linkedom keeps the <template> element and the markdown converter drops it whole.
        let html = format!(
            r#"<html><body><main><article><h1>Title</h1><p>{}</p><x-opt><template
              shadowrootmode="open"><style>a{{}}</style>LEAKED SHADOW TEXT<slot></slot></template>light
              text</x-opt><template><p>LEAKED INERT TEXT</p></template></article></main></body></html>"#,
            "Real prose that is long enough to be the article. ".repeat(20)
        );
        let out = parse(&html, None);
        assert!(out.contains("Real prose") && out.contains("light"), "{out}");
        assert!(
            !out.contains("LEAKED") && !out.contains("<template"),
            "{out}"
        );
    }

    #[test]
    fn a_template_does_not_decide_how_its_host_is_flattened() {
        // Porsche Design System options: a shadow root, then the label as light DOM. Left in the
        // tree, the empty template html5ever keeps is a non-inline child when flattenWrapperElements
        // decides whether each option is a paragraph; empty-element pruning takes it only after,
        // and the labels came out as one run, `All Models911 (0)Taycan (0)`.
        let option = |label: &str| {
            format!(
                r#"<p-select-option data-ssr=""><template shadowroot="open" shadowrootmode="open"><style>
                  :host{{display:block}}</style>// TODO<div class="option"><slot></slot></div></template>{label}</p-select-option>"#
            )
        };
        let html = format!(
            "<html><body><main><article><h1>Inventory</h1><p>{PROSE}</p><div>{}{}{}</div></article></main></body></html>",
            option("All Models"),
            option("911 (0)"),
            option("Taycan (0)")
        );
        let out = parse(&html, None);
        for label in ["All Models", "911 (0)", "Taycan (0)"] {
            assert!(out.contains(&format!("<p>{label}</p>")), "{out}");
        }
        assert!(!out.contains("TODO"), "{out}");
    }

    #[test]
    fn the_streaming_ssr_fixture_is_swapped_in_on_the_first_pass() {
        // `general--react-streaming-ssr`: an `<article>` holding a skeleton behind React's empty
        // `B:0` placeholder, and the real paragraphs in a hidden `S:0` segment that `$RC` swaps in.
        // With the swap the first pass finds the article where upstream does, rather than the
        // ladder's keep-hidden rung recovering the text from the whole body.
        let html = include_str!("../../tests/fixtures/defuddle/general--react-streaming-ssr.html");
        let first = parse_internal(html, &Options::default()).content;
        assert!(first.starts_with("<article>"), "{first}");
        assert!(
            first.contains("render pipeline") && first.contains("dependency graph"),
            "{first}"
        );
        assert!(!first.contains("skeleton"), "{first}");
        assert_eq!(parse(html, None), first);
    }

    /// A page with prose of its own and one streamed segment, the shape GitBook pages have.
    fn streamed_page(fallback: &str, segment: &str) -> String {
        format!(
            r#"<html><body><main><article><h1>Carts</h1><p>{PROSE}</p><div><!--$?--><template
              id="B:0"></template>{fallback}<!--/$--></div></article></main><div hidden
              id="S:0">{segment}</div><script>$RC("B:0","S:0")</script></body></html>"#
        )
    }

    #[test]
    fn the_schema_rung_swaps_nothing() {
        // Upstream's schema.org pass runs on a copy stripped of its scripts, so it never sees the
        // `$RC` call; the flag gives the rung the same behaviour.
        let html = streamed_page("<p>Loading</p>", &format!("<p>Streamed. {PROSE}</p>"));
        assert!(parse_internal(&html, &Options::default())
            .content
            .contains("Streamed."));
        let options = Options {
            resolve_streamed: false,
            ..Default::default()
        };
        assert!(!parse_internal(&html, &options)
            .content
            .contains("Streamed."));
    }

    #[test]
    fn small_images_are_found_before_the_swap() {
        // Upstream finds small images in its live document, which it never swaps, so an image
        // the fallback shows at 16x16 is small wherever else the page uses it.
        let html = streamed_page(
            r#"<img src="/img/chart.png" width="16" height="16">"#,
            &format!(r#"<p>{PROSE}</p><figure><img src="/img/chart.png" alt="Revenue"></figure>"#),
        );
        let out = parse(&html, None);
        assert!(out.contains("Lorem ipsum"), "{out}");
        assert!(!out.contains("chart.png"), "{out}");
    }

    #[test]
    fn noscript_images_are_resolved_before_the_swap() {
        // Upstream resolves noscript images on its live document, so the fallback's `<noscript>`
        // twin still upgrades the placeholder beside the boundary before the swap removes it.
        let gif = "data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7";
        let html = format!(
            r#"<html><head><title>Quarterly report</title></head><body><main><article>
              <h1>Quarterly report</h1><p>{PROSE}</p><div><img src="{gif}" alt="Revenue by quarter">
              <!--$?--><template id="B:0"></template><noscript><img src="https://example.com/revenue.png"
              alt="Revenue by quarter"></noscript><!--/$--></div></article></main><div hidden
              id="S:0"><p>Streamed. {PROSE}</p></div><script>$RC("B:0","S:0")</script></body></html>"#
        );
        let out = parse(&html, Some("https://example.com/report"));
        assert!(out.contains("https://example.com/revenue.png"), "{out}");
    }

    #[test]
    fn the_math_library_is_noted_before_the_swap() {
        // Upstream asks its live document whether a math library is loaded, and the fallback's
        // KaTeX script answers that it is, so the page's raw `$...$` is read as math.
        let html = format!(
            r#"<html><head><title>Euler's identity</title></head><body><main><article>
              <h1>Euler's identity</h1><p>{PROSE}</p><p>The identity $e^{{i\pi}}+1=0$ links five
              constants.</p><div><!--$?--><template id="B:0"></template><script
              src="https://cdn.jsdelivr.net/npm/katex@0.16.9/dist/katex.min.js"></script><p>Loading</p>
              <!--/$--></div></article></main><div hidden id="S:0"><p>Streamed. {PROSE}</p></div>
              <script>$RC("B:0","S:0")</script></body></html>"#
        );
        let out = parse(&html, Some("https://example.com/euler"));
        assert!(out.contains("data-latex"), "{out}");
    }

    #[test]
    fn metadata_is_read_before_the_swap() {
        // A `<title>` naming only the site sends the title to the first `<h1>`. Upstream reads it
        // from its live document, where that is the aside's; after the swap it would be the
        // streamed heading, which would then be dropped from the content as the title.
        let html = format!(
            r#"<html><head><title>Example</title></head><body><main><article><div><!--$?--><template
              id="B:0"></template><p>Loading</p><!--/$--></div><p>{PROSE}</p></article><aside>
              <h1>Related</h1><p>See also the orders API.</p></aside></main><div hidden id="S:0">
              <h1>Carts API reference</h1><p>Streamed. {PROSE}</p></div>
              <script>$RC("B:0","S:0")</script></body></html>"#
        );
        let out = parse(&html, Some("https://example.com/docs/carts"));
        assert!(out.contains("Carts API reference"), "{out}");
    }

    #[test]
    fn a_body_root_narrows_on_the_json_ld_read_before_the_swap() {
        // The page's only JSON-LD sits in a boundary's fallback. Upstream reads it from its live
        // document and narrows the `<body>` root to the post it names; read after the swap it is
        // gone, and the whole body is the content.
        let note = "Shipped the new carts this morning after three weeks of testing in the \
            warehouse. The wheels are quieter and the handles fold flat, which the night crew \
            asked for. Next week we start on the loading dock ramps and the new labelling printers.";
        let ld = serde_json::json!({"@type": "SocialMediaPosting", "text": note});
        let html = format!(
            r#"<html><head><title>Feed</title></head><body><div><div><p>{note}</p></div></div>
              <div><p>Our garden club meets on Saturdays to swap seeds, compare tomato varieties and
              plan the spring planting schedule for the community plots near the river.</p></div>
              <!--$?--><template id="B:0"></template><div>Loading comments</div><script
              type="application/ld+json">{ld}</script><!--/$--><div hidden id="S:0"><p>No comments
              yet.</p></div><script>$RC("B:0","S:0")</script></body></html>"#
        );
        let out = parse(&html, None);
        assert!(out.contains("Shipped the new carts"), "{out}");
        assert!(!out.contains("garden club"), "{out}");
    }

    #[test]
    fn the_schema_rung_leaves_its_boundaries_unswapped() {
        // The full story is hidden, so the first pass finds only the teaser, and the JSON-LD's much
        // longer `articleBody` sends rung 5 to the story. Upstream's rung runs on a copy stripped
        // of scripts, so the story's boundary keeps its fallback and the segment stays out.
        let paragraph =
            "The committee met on Tuesday to review the quarterly figures and to decide \
            which of the proposed maintenance projects would be funded before the winter began. ";
        let story = [
            paragraph.repeat(2),
            paragraph.repeat(2),
            paragraph.repeat(2),
        ];
        let ld = serde_json::json!({"@type": "NewsArticle", "articleBody": story.join("\n\n")});
        let paragraphs: String = story.iter().map(|p| format!("<p>{p}</p>")).collect();
        let teaser = "A short summary shown to readers before they expand the story. ".repeat(6);
        let html = format!(
            r#"<html><head><title>Committee news</title><script
              type="application/ld+json">{ld}</script></head><body><main><article>
              <h1>Committee news</h1><p>{teaser}</p><div class="story" style="display:none">
              {paragraphs}<section><!--$?--><template id="B:0"></template><p>The fallback paragraph,
              kept.</p><!--/$--></section></div></article></main><div hidden id="S:0"><p>The streamed
              paragraph.</p></div><script>$RC("B:0","S:0")</script></body></html>"#
        );
        let (out, stages) = parse_traced(&html, None);
        // The first pass, rung 1 on its short result, then rung 5.
        assert_eq!(stages.last().map(|s| s.pass), Some(3));
        assert!(out.contains("The committee met"), "{out}");
        assert!(out.contains("The fallback paragraph"), "{out}");
        assert!(!out.contains("The streamed paragraph"), "{out}");
    }

    #[test]
    fn the_report_names_the_first_pass_on_a_healthy_page() {
        let long = format!(
            "<html><body><article>{}</article></body></html>",
            "<p>The quick brown fox jumps over the lazy dog and keeps on running.</p>".repeat(30)
        );
        let (content, report) = parse_reported(&long, None);
        assert_eq!(content, parse(&long, None));
        let expected = Report {
            rung: "base",
            root: "body > article".to_string(),
            runs: 1,
            hidden_roots_refused: 0,
            content_forms_unwrapped: 0,
        };
        assert_eq!(report, expected);
    }

    #[test]
    fn the_report_names_the_rung_that_recovered_a_hidden_article() {
        let (content, report) = parse_reported(HIDDEN_ARTICLE, None);
        assert!(content.contains("resilient infrastructure"), "{content}");
        assert_eq!(report.rung, "hidden_root");
        assert_eq!(report.root, "body > main > div.updates-overlay");
        // The first pass and rungs 1 to 3 ran; rung 4 did not, the recovered article being over
        // its 50-word bar.
        assert_eq!(report.runs, 4);
    }

    #[test]
    fn the_report_says_when_the_answer_is_the_schema_text_itself() {
        // An app shell whose JSON-LD carries the article and whose markup holds none of it: rung 5
        // answers with the schema text, which no element of the page roots.
        let body = "Words of the real article that only the structured data carries. ".repeat(20);
        let html = format!(
            r#"<html><head><script type="application/ld+json">{{"@type":"Article","articleBody":"{body}"}}</script>
               </head><body><main><p>Loading the feed.</p></main></body></html>"#
        );
        let (content, report) = parse_reported(&html, None);
        assert!(
            content.contains("only the structured data carries"),
            "{content}"
        );
        assert_eq!(report.rung, "schema_text");
        assert_eq!(report.root, "");
    }

    /// The schema text is no run's answer, so the report counts no run's forms: here the base run unwrapped one.
    #[test]
    fn the_schema_text_answer_reports_no_forms_unwrapped() {
        let page = |head: &str| {
            format!(
                r#"<html><head>{head}</head><body><main><p>Loading the feed.</p>
                   <form id="form1"><p>{PROSE}</p></form></main></body></html>"#
            )
        };
        let (_, report) = parse_reported_with(&page(""), None, &HARK);
        assert_eq!(
            (report.rung, report.content_forms_unwrapped),
            ("base", 1),
            "the control"
        );
        let body = "Words of the real article that only the structured data carries. ".repeat(30);
        let schema = format!(
            r#"<script type="application/ld+json">{{"@type":"Article","articleBody":"{body}"}}</script>"#
        );
        let (content, report) = parse_reported_with(&page(&schema), None, &HARK);
        assert!(
            content.contains("only the structured data carries"),
            "{content}"
        );
        assert_eq!(
            (report.rung, report.content_forms_unwrapped),
            ("schema_text", 0)
        );
    }

    #[test]
    fn the_report_on_input_no_run_was_made_for() {
        assert_eq!(
            parse_reported(" \n\t", None),
            (String::new(), Report::default())
        );
        let deep = format!(
            "<html><body>{}</body></html>",
            "<div>".repeat(crate::depth_guard::MAX_NESTING_DEPTH + 10)
        );
        let refused = Report {
            rung: "too_deep",
            root: String::new(),
            runs: 0,
            hidden_roots_refused: 0,
            content_forms_unwrapped: 0,
        };
        assert_eq!(parse_reported(&deep, None), (String::new(), refused));
    }

    #[test]
    fn reporting_changes_no_answer() {
        // The report is read off the runs, never fed back into them: on every upstream fixture the
        // two entry points return the same bytes.
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/fixtures/defuddle");
        let mut compared = 0;
        for entry in std::fs::read_dir(dir).expect("the upstream fixtures") {
            let path = entry.expect("a directory entry").path();
            if path.extension().and_then(|e| e.to_str()) != Some("html") {
                continue;
            }
            let html = std::fs::read_to_string(&path).expect("a UTF-8 fixture");
            let url = Some("https://example.com/");
            assert_eq!(
                parse_reported(&html, url).0,
                parse(&html, url),
                "{}",
                path.display()
            );
            compared += 1;
        }
        assert_eq!(compared, 208, "expected every upstream fixture");
    }

    #[test]
    fn every_entry_point_selector_compiles() {
        let bad = crate::dom::unsupported(ENTRY_POINT_ELEMENTS.iter().copied());
        assert!(
            bad.is_empty(),
            "selectors this engine cannot compile: {bad:?}"
        );
    }
}
