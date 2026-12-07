//! Port of `src/removals/selectors.ts`.
//!
//! Upstream removes by two mechanisms in one pass: a large list of concrete CSS selectors
//! (`EXACT_SELECTORS`) and a list of ~600 regex fragments matched against class/id/test
//! attributes (`PARTIAL_SELECTORS`). Both are collected into a single set and removed together,
//! so the protective guards at the end (never disconnect the content root, never strip a
//! footnote container, unwrap rather than delete inline buttons) apply uniformly to both.

use dom_query::{Document, Matcher, NodeId, NodeRef, Selection};
use regex::{Regex, RegexBuilder};
use std::collections::HashSet;
use std::sync::LazyLock;

use crate::constants::{
    EXACT_SELECTORS, HIDDEN_EXACT_SELECTOR, HIDDEN_EXACT_SKIP_SELECTOR, PARTIAL_SELECTORS,
    TEST_ATTRIBUTES,
};
use crate::dom::{
    class_name, closest_match, compile, compile_all, contains, count_words, element_names_any,
    has_ancestor_match, has_responsive_show_class, tag_name, unwrap_element, IndexedList, KeyIndex,
    NodeMap, FOOTNOTE_LISTS,
};

/// Words outside its links and controls at which a `<form>` is page content, not a widget
/// (`Divergences::keep_content_forms`), counted on what this pass leaves of it ([`holds_prose`]). On the 121 crawl
/// pages where hark lost most to resiliparse, 223 of the 246 top-level forms held under 25 such words (search, login,
/// newsletter, buy boxes), and the forms holding page content held 150 to 3,100: ASP.NET and DotNetNuke page
/// wrappers, add-to-basket product cards, a XenForo thread.
pub const CONTENT_FORM_WORDS: usize = 50;

/// Elements whose text is never a form's prose, even where the pass keeps them: links, which a country selector is
/// made of, and the form's controls and scripts. All but `a` and `optgroup` are exact rows too, so where the exact
/// table runs, this list decides only for an element that table spares: one inside code; one hidden, on a rung that
/// keeps hidden elements, or hidden and shown again at a breakpoint (`has_responsive_show_class`); and a `math/`
/// script, whose TeX the pass keeps and the count leaves out
/// (`a_forms_kept_scripts_and_controls_do_not_count_toward_the_bar`).
const FORM_NON_PROSE: [&str; 11] = [
    "a", "button", "input", "label", "noscript", "optgroup", "option", "script", "select", "style",
    "textarea",
];

/// Class and id words that make a form a widget whatever it holds; a consent form can hold paragraphs of prose
/// (`form.wc_privacy_form_v2`: 309 words on cookie categories) and is still furniture. The hidden-root guard's
/// `FURNITURE_WORDS` but `cart`, `minicart` and `menu`, which name the add-to-basket form around a product card and
/// a restaurant's order form, and the widgets only a form is: comment, privacy, subscribe, and WordPress's one-token
/// ids. Sorted, since it is binary-searched.
pub(crate) const FORM_FURNITURE_WORDS: [&str; 32] = [
    "a11y",
    "comment",
    "commentform",
    "comments",
    "consent",
    "cookie",
    "cookies",
    "dialog",
    "drawer",
    "dropdown",
    "gdpr",
    "lightbox",
    "login",
    "loginform",
    "lostpasswordform",
    "modal",
    "nav",
    "navbar",
    "navigation",
    "newsletter",
    "offcanvas",
    "popup",
    "privacy",
    "register",
    "registerform",
    "search",
    "searchform",
    "sidebar",
    "signin",
    "signup",
    "subscribe",
    "toolbar",
];

/// ARIA roles that make a form a widget: the hidden-root guard's `FURNITURE_ROLES` but `form`, a form's own landmark
/// role.
pub(crate) const FORM_FURNITURE_ROLES: [&str; 9] = [
    "banner",
    "complementary",
    "contentinfo",
    "menu",
    "menubar",
    "navigation",
    "search",
    "toolbar",
    "tooltip",
];

/// Every exact selector but `form`, the one row `keep_content_forms` relaxes.
static EXACT_BUT_FORM: LazyLock<Vec<Matcher>> = LazyLock::new(|| {
    let rows: Vec<&str> = EXACT_SELECTORS
        .iter()
        .copied()
        .filter(|selector| *selector != "form")
        .collect();
    compile_all(&rows)
});
/// The inputs a form's options are drawn with.
static OPTION_BOXES: LazyLock<Option<Matcher>> =
    LazyLock::new(|| compile(r#"input[type="checkbox" i], input[type="radio" i]"#));

/// Whether a form this pass would delete is page content to unwrap instead (`Divergences::keep_content_forms`), asked
/// of every collected form before anything is removed, on the tree the collections read.
///
/// The checks run cheapest first, and most forms fail the word count. Its role, class and id must not name a widget.
/// It must sit in the content root with nothing this pass collects between them ([`inside_kept_root`]). It must hold
/// [`CONTENT_FORM_WORDS`] words outside what this pass collects ([`holds_prose`]). And only upstream's `form` row
/// may doom it: a form another exact selector matches (hidden, a dialog, `.copyright`) or, while the partial table
/// is on, the partial table dooms ([`partial_dooms`]), goes as upstream sends it.
fn keeps_form(
    form: &NodeRef<'_>,
    main: &NodeRef<'_>,
    remove_partial: bool,
    doomed: &HashSet<NodeId>,
    kept: &HashSet<NodeId>,
) -> bool {
    let role = form
        .attr("role")
        .map(|r| r.trim().to_ascii_lowercase())
        .unwrap_or_default();
    !FORM_FURNITURE_ROLES.contains(&role.as_str())
        && !element_names_any(form, &FORM_FURNITURE_WORDS)
        && inside_kept_root(form, main, doomed, kept)
        && holds_prose(form, doomed)
        && !EXACT_BUT_FORM.iter().any(|m| form.is_match(m))
        && !(remove_partial && partial_dooms(form, "form"))
}

/// Whether the footnote pass owns `element`, which the selector pass then leaves alone, as upstream's does: a footnote
/// list, an element holding one, or a direct child of one (wikidot's `div.footnote-footer`). Several boilerplate
/// selectors match their wrappers.
fn footnote_owned(lists: &IndexedList, element: &NodeRef<'_>) -> bool {
    lists.matches(element)
        || lists.exists_below(element)
        || element.parent().is_some_and(|p| lists.matches(&p))
}

/// Whether a form's text can reach the answer: the content root holds it, and nothing this pass collects stands
/// between them but a form it keeps. Only the root is serialized, so a form anywhere else is deleted, as upstream
/// deletes it, and no answer changes. The loop removes every collected element below the root but a heading's anchor
/// and a footnote backref, which hold no form, an inline button, which it unwraps, and a form it keeps (`kept`): forms
/// are weighed in the order the `form` row collected them, outer first, so a form the parser nested in another passes
/// through a kept one (`a_form_nested_in_a_kept_form_is_kept_too`). The loop also skips what the footnote pass owns
/// ([`footnote_owned`]), but this check counts it as collected, so a form below it is deleted, as upstream deletes it,
/// unless the form is owned too (`a_form_in_a_footer_kept_for_its_footnotes_goes_unless_it_holds_one`).
/// A form inside a button is deleted. The root itself may be collected; the loop never removes it, so a form directly
/// inside it is kept (`a_form_directly_in_a_collected_root_is_kept`).
fn inside_kept_root(
    form: &NodeRef<'_>,
    main: &NodeRef<'_>,
    doomed: &HashSet<NodeId>,
    kept: &HashSet<NodeId>,
) -> bool {
    let mut node = form.parent();
    while let Some(ancestor) = node {
        if ancestor.id == main.id {
            return true;
        }
        if doomed.contains(&ancestor.id) && !kept.contains(&ancestor.id) {
            return false;
        }
        node = ancestor.parent();
    }
    false
}

/// Whether a form holds [`CONTENT_FORM_WORDS`] words outside [`FORM_NON_PROSE`] and outside what this pass collects,
/// so that an element counts the same whether the pass removes it before reaching the form (`nav`, a row above
/// `form`) or after (`.sidebar`): `a_forms_prose_leaves_out_what_the_pass_deletes_whatever_the_table_order`. It
/// stops counting at the bar, since a page-wide form holds the whole page.
fn holds_prose(form: &NodeRef<'_>, doomed: &HashSet<NodeId>) -> bool {
    let mut words = 0;
    let mut stack = form.children();
    while let Some(node) = stack.pop() {
        if node.is_text() {
            words += count_words(&node.text());
            if words >= CONTENT_FORM_WORDS {
                return true;
            }
        } else if node.is_element()
            && !doomed.contains(&node.id)
            && !FORM_NON_PROSE.contains(&tag_name(&node).as_str())
        {
            stack.extend(node.children());
        }
    }
    false
}

/// Unwrap a form [`keeps_form`] keeps. Each checkbox and radio button leaves a space: Contact Form 7 puts nothing
/// else between one option's label and the next, so without one the labels run together. Its checkboxes are removed
/// here: the exact table spares checkboxes, for task lists in content, and a form's checkbox, its `<label>` deleted
/// by the `label` row, would render as an empty `- [ ]`. Its other controls go by their own selectors.
fn unwrap_form(form: &NodeRef<'_>) {
    if let Some(boxes) = OPTION_BOXES.as_ref() {
        for node in Selection::from(*form)
            .select_matcher(boxes)
            .nodes()
            .to_vec()
        {
            let space = node.tree.new_text(" ");
            node.insert_before(&space.id);
            if node
                .attr("type")
                .is_some_and(|t| t.eq_ignore_ascii_case("checkbox"))
            {
                node.remove_from_parent();
            }
        }
    }
    unwrap_element(form);
}

// Compiled once per process rather than once per document: the exact table is ~200 selectors,
// and re-parsing all of them for every page would cost more than the matching does.
static EXACT: LazyLock<Vec<Matcher>> = LazyLock::new(|| compile_all(EXACT_SELECTORS));
/// `EXACT`'s selectors indexed by what their subject must carry (`subject_key`).
static EXACT_INDEX: LazyLock<KeyIndex> = LazyLock::new(|| {
    KeyIndex::new(
        EXACT_SELECTORS
            .iter()
            .copied()
            .filter(|s| compile(s).is_some()),
    )
});

static HIDDEN_EXACT: LazyLock<Option<Matcher>> = LazyLock::new(|| compile(HIDDEN_EXACT_SELECTOR));
static CODE_CONTEXT: LazyLock<Option<Matcher>> = LazyLock::new(|| compile("pre, code"));
static HEADING: LazyLock<Option<Matcher>> = LazyLock::new(|| compile("h1, h2, h3, h4, h5, h6"));
static HIDDEN_SKIP: LazyLock<Option<Matcher>> =
    LazyLock::new(|| compile(HIDDEN_EXACT_SKIP_SELECTOR));
static FOOTNOTES_ROOT: LazyLock<Option<Matcher>> = LazyLock::new(|| compile("#footnotes"));
static EXTRACTOR_OUTPUT: LazyLock<Option<Matcher>> = LazyLock::new(|| compile("[data-defuddle]"));
static PRE: LazyLock<Option<Matcher>> = LazyLock::new(|| compile("pre"));
static MEDIA: LazyLock<Option<Matcher>> = LazyLock::new(|| compile("img, picture, video"));
static INLINE_CONTEXT: LazyLock<Option<Matcher>> =
    LazyLock::new(|| compile("p, li, td, th, span, h1, h2, h3, h4, h5, h6"));

/// `[class],[id],[data-component],...` -- upstream's `TEST_ATTRIBUTES_SELECTOR`.
static TEST_ATTRIBUTES_SELECTOR: LazyLock<Option<Matcher>> = LazyLock::new(|| {
    let joined = TEST_ATTRIBUTES
        .iter()
        .map(|a| format!("[{a}]"))
        .collect::<Vec<_>>()
        .join(",");
    compile(&joined)
});

/// A `PARTIAL_SELECTORS` entry that uses lookaround, which the `regex` crate cannot compile.
///
/// Rather than drop these three patterns -- `logo` alone accounts for a great deal of the
/// removal upstream does -- each is matched by searching for the literal the lookaround
/// decorates and then checking the surrounding characters by hand.
struct Lookaround {
    /// The pattern exactly as it appears in `PARTIAL_SELECTORS`, used to pair the two up.
    source: &'static str,
    /// The literal to search for. Every one of them is already lowercase, as are the haystacks.
    core: &'static str,
    /// Given the haystack and the byte range the core matched, is this a real match?
    accept: fn(&str, usize, usize) -> bool,
}

/// JS `\w` is ASCII-only; Rust's is not, and these patterns are matched against class names.
fn is_js_word_or_dash(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'_' || c == b'-'
}

/// `(?<!main-)access-wall`: `data-test="main-access-wall"` is a content container, not clutter.
fn access_wall_not_under_main(haystack: &str, start: usize, _end: usize) -> bool {
    !haystack[..start].ends_with("main-")
}

/// `(?:(?<![\w-])logo|logo(?![\w-]))`: "logo" must sit at one edge of a token, so that
/// `logout` and `blogophile` are left alone but `site-logo` and `logo-wrap` are not.
fn logo_at_a_token_edge(haystack: &str, start: usize, end: usize) -> bool {
    let bytes = haystack.as_bytes();
    let word_before = start > 0 && is_js_word_or_dash(bytes[start - 1]);
    let word_after = end < bytes.len() && is_js_word_or_dash(bytes[end]);
    !word_before || !word_after
}

/// `(?<!h[1-6]-)related`: `h2-related` is a heading anchor slug, not a related-posts widget.
fn related_not_a_heading_slug(haystack: &str, start: usize, _end: usize) -> bool {
    let bytes = haystack.as_bytes();
    if start < 3 {
        return true;
    }
    let prefix = &bytes[start - 3..start];
    !(prefix[0] == b'h'
        && prefix[1].is_ascii_digit()
        && (b'1'..=b'6').contains(&prefix[1])
        && prefix[2] == b'-')
}

static LOOKAROUNDS: &[Lookaround] = &[
    Lookaround {
        source: "(?<!main-)access-wall",
        core: "access-wall",
        accept: access_wall_not_under_main,
    },
    Lookaround {
        source: "(?:(?<![\\w-])logo|logo(?![\\w-]))",
        core: "logo",
        accept: logo_at_a_token_edge,
    },
    Lookaround {
        source: "(?<!h[1-6]-)related",
        core: "related",
        accept: related_not_a_heading_slug,
    },
];

/// Rewrite a JavaScript pattern into the dialect the `regex` crate matches identically.
///
/// Only `\b` needs it: V8's is ASCII-only while Rust's is Unicode-aware, so a class such as
/// `kommentar-fußnote` would break a word boundary in one engine and not the other.
fn to_rust_syntax(pattern: &str) -> String {
    pattern.replace(r"\b", r"(?-u:\b)")
}

/// The capacity of each partial-selector regex's lazy-DFA cache, which only bounds memory: the
/// matches are the same at any size.
///
/// The ~600-way case-insensitive alternation builds DFA states faster than the crate's 2 MiB
/// default holds them, so the cache was cleared and rebuilt over and over -- state construction
/// was three quarters of `partial_matches` on 1,999 crawl pages. At 8 MiB most of that went, and
/// at 16 MiB all of it; peak RSS over the same pages did not move.
const PARTIAL_DFA_CACHE: usize = 16 << 20;

/// The lookaround-free patterns, joined into one alternation.
///
/// Upstream builds exactly one regex out of the whole table and calls `.test()`; the result is a
/// boolean, so alternation order carries no meaning and the three lookaround patterns can be
/// peeled off into [`LOOKAROUNDS`] without changing the answer.
static PARTIAL_PLAIN: LazyLock<Option<Regex>> = LazyLock::new(|| {
    let joined = PARTIAL_SELECTORS
        .iter()
        .filter(|p| !LOOKAROUNDS.iter().any(|l| l.source == **p))
        .map(|p| to_rust_syntax(p))
        .collect::<Vec<_>>()
        .join("|");
    RegexBuilder::new(&format!("(?i){joined}"))
        .dfa_size_limit(PARTIAL_DFA_CACHE)
        .build()
        .ok()
});

/// The anchored form, upstream's `PARTIAL_SELECTORS_ANCHORED_REGEX`.
///
/// Anchoring makes every lookaround in the table vacuous -- a lookbehind at position zero and a
/// lookahead at end-of-string both always succeed -- so each of those patterns reduces to its
/// bare core here.
static PARTIAL_ANCHORED: LazyLock<Option<Regex>> = LazyLock::new(|| {
    let joined = PARTIAL_SELECTORS
        .iter()
        .map(|p| match LOOKAROUNDS.iter().find(|l| l.source == *p) {
            Some(l) => regex::escape(l.core),
            None => to_rust_syntax(p),
        })
        .collect::<Vec<_>>()
        .join("|");
    RegexBuilder::new(&format!("(?i)^(?:{joined})$"))
        .dfa_size_limit(PARTIAL_DFA_CACHE)
        .build()
        .ok()
});

/// Case-insensitive finders for the lookaround cores, in the same order as [`LOOKAROUNDS`].
static LOOKAROUND_CORES: LazyLock<Vec<Option<Regex>>> = LazyLock::new(|| {
    LOOKAROUNDS
        .iter()
        .map(|l| Regex::new(&format!("(?i){}", regex::escape(l.core))).ok())
        .collect()
});

/// True when any `PARTIAL_SELECTORS` pattern matches somewhere inside `haystack`.
fn partial_matches(haystack: &str) -> bool {
    if PARTIAL_PLAIN
        .as_ref()
        .is_some_and(|re| re.is_match(haystack))
    {
        return true;
    }
    LOOKAROUNDS
        .iter()
        .zip(LOOKAROUND_CORES.iter())
        .any(|(l, core)| {
            core.as_ref().is_some_and(|re| {
                re.find_iter(haystack)
                    .any(|m| (l.accept)(haystack, m.start(), m.end()))
            })
        })
}

/// True when `haystack` equals one whole `PARTIAL_SELECTORS` pattern.
fn partial_matches_whole(haystack: &str) -> bool {
    PARTIAL_ANCHORED
        .as_ref()
        .is_some_and(|re| re.is_match(haystack))
}

/// The attribute soup upstream tests against `PARTIAL_SELECTORS`, lowercased.
///
/// Headings contribute only their class: their ids are auto-generated slugs and their
/// `data-testid` values (`article-header`) trip false positives.
fn test_attributes(el: &NodeRef<'_>, is_heading: bool) -> String {
    if is_heading {
        return class_name(el).to_lowercase();
    }
    let mut out = class_name(el);
    // Skipping the first two entries, `class` and `id`: class is already in, and id is tested
    // on its own because a delimiter-less id has to match a whole token rather than a substring.
    for attr in &TEST_ATTRIBUTES[2..] {
        out.push(' ');
        if let Some(value) = el.attr(attr) {
            out.push_str(&value);
        }
    }
    out.to_lowercase()
}

/// The elements `EXACT` matches, in the order a selector-by-selector loop visits them first.
///
/// That loop walked the whole document once per selector -- 166 walks a run, 2.2 runs a page,
/// and the walking alone was 38% of `remove_by_selector` on 1,999 crawl pages. Here the document
/// is walked once and each element is tried, in table order, against only the selectors whose
/// subject it could be (`KeyIndex`), with each selector keeping its own cache as its walk did.
/// The first that matches keys the element, and a stable sort by that key restores the loop's
/// order: selector by selector, document order within one. Visiting an element only there is
/// enough, because `collect_exact` decides from the element alone and `Doomed` keeps its first
/// insertion.
fn exact_hits(doc: &Document) -> Vec<NodeRef<'_>> {
    let index = &*EXACT_INDEX;
    let mut caches: Vec<_> = EXACT.iter().map(|_| Default::default()).collect();
    let mut candidates = Vec::new();
    let mut keyed: Vec<(usize, NodeRef<'_>)> = Vec::new();
    for node in doc.root().descendants_it() {
        if !node.is_element() {
            continue;
        }
        index.candidates(&node, &mut candidates);
        let first = candidates
            .iter()
            .copied()
            .find(|&i| EXACT[i].match_element_with_caches(&node, &mut caches[i]));
        if let Some(i) = first {
            keyed.push((i, node));
        }
    }
    keyed.sort_by_key(|(i, _)| *i);
    keyed.into_iter().map(|(_, el)| el).collect()
}

/// Collect the elements matching defuddle's exact boilerplate selectors.
fn collect_exact<'a>(doc: &'a Document, skip_hidden_exact: bool, doomed: &mut Doomed<'a>) {
    for element in &exact_hits(doc) {
        // When hidden-element removal is switched off, the hidden-selector rules must be
        // switched off with it -- otherwise the ladder's "keep the hidden content" rungs
        // hand the page straight back to the selector pass, which removes it anyway. The
        // dialog clause matters because a hidden overlay's inner panel is routinely
        // `role="dialog"`, and `[role="dialog" i]` is itself an exact selector.
        if skip_hidden_exact {
            let self_hidden = HIDDEN_EXACT.as_ref().is_some_and(|m| element.is_match(m));
            let dialog_in_hidden = element
                .attr("role")
                .is_some_and(|r| r.trim().eq_ignore_ascii_case("dialog"))
                && HIDDEN_SKIP
                    .as_ref()
                    .is_some_and(|m| closest_match(element, m).is_some());
            if self_hidden || dialog_in_hidden {
                continue;
            }
        }
        // Syntax highlighting produces spans whose classes collide with boilerplate names,
        // so anything inside a code block is left alone.
        if CODE_CONTEXT
            .as_ref()
            .is_some_and(|m| has_ancestor_match(element, m))
        {
            continue;
        }
        // An element carrying both a hidden utility and a responsive show utility is visible
        // at some breakpoint, so it is content rather than clutter.
        if HIDDEN_EXACT.as_ref().is_some_and(|m| element.is_match(m))
            && has_responsive_show_class(&class_name(element))
        {
            continue;
        }
        doomed.push(*element);
    }
}

/// Whether an element or an ancestor of it matches `[data-defuddle]`.
const IN_EXTRACTOR_OUTPUT: u8 = 1;
/// Whether an element or an ancestor of it matches `pre, code`.
const IN_CODE: u8 = 2;
/// Whether an element below this one matches `pre`.
const HOLDS_PRE: u8 = 4;

/// The three questions [`collect_partial`] asks about each candidate's surroundings, answered for
/// every element below `root` in one walk: two climb the element's ancestors and one searches its
/// subtree, which asked of each candidate in turn reads the same nodes again for every candidate
/// around them. Each element is matched once against each selector -- only where it carries the
/// tag or attribute the selector names, which every match needs.
fn surroundings(root: &NodeRef<'_>) -> NodeMap<u8> {
    let matches =
        |node: &NodeRef<'_>, m: &Option<Matcher>| m.as_ref().is_some_and(|m| node.is_match(m));
    let mut flags: NodeMap<u8> = NodeMap::default();
    // The open nodes, each with the flags it hands its children. Every node with children is
    // opened, element or not, as the walks these answers replace go through every node.
    let mut open: Vec<(NodeRef<'_>, u8)> = Vec::new();
    let mut next = root.first_child();
    loop {
        let Some(node) = next else {
            let Some((closed, _)) = open.pop() else {
                break;
            };
            next = closed.next_sibling();
            close(&closed, &mut flags, &open);
            continue;
        };
        let inherited = open
            .last()
            .map_or(0, |(_, f)| *f & (IN_EXTRACTOR_OUTPUT | IN_CODE));
        let mut own = inherited;
        // Only an element can match, and each selector needs the tag or attribute tested first.
        if let Some(name) = node.query_or(None, |tn| tn.as_element().map(|e| e.name.local.clone()))
        {
            if inherited & IN_EXTRACTOR_OUTPUT == 0
                && node.has_attr("data-defuddle")
                && matches(&node, &EXTRACTOR_OUTPUT)
            {
                own |= IN_EXTRACTOR_OUTPUT;
            }
            let local: &str = &name;
            if inherited & IN_CODE == 0
                && (local == "pre" || local == "code")
                && matches(&node, &CODE_CONTEXT)
            {
                own |= IN_CODE;
            }
            flags.insert(node.id, own);
        }
        match node.first_child() {
            Some(child) => {
                open.push((node, own));
                next = Some(child);
            }
            None => {
                next = node.next_sibling();
                close(&node, &mut flags, &open);
            }
        }
    }
    flags
}

/// A node closes: its parent holds a `pre` if the node is one or holds one.
fn close(node: &NodeRef<'_>, flags: &mut NodeMap<u8>, open: &[(NodeRef<'_>, u8)]) {
    let Some((parent, _)) = open.last() else {
        return;
    };
    let holds = flags.get(&node.id).is_some_and(|f| f & HOLDS_PRE != 0)
        || (node.has_name("pre") && PRE.as_ref().is_some_and(|m| node.is_match(m)));
    if holds {
        *flags.entry(parent.id).or_default() |= HOLDS_PRE;
    }
}

/// Collect the elements whose class/id/test attributes match a `PARTIAL_SELECTORS` fragment.
fn collect_partial<'a>(doc: &'a Document, main: Option<&NodeRef<'a>>, doomed: &mut Doomed<'a>) {
    let Some(test_attrs) = TEST_ATTRIBUTES_SELECTOR.as_ref() else {
        return;
    };
    // Upstream queries the document *and* the content root and unions the two, because
    // linkedom's document-level querySelectorAll can miss elements after earlier mutations.
    let candidates = doc.select_matcher(test_attrs).nodes().to_vec();
    let inside_main = main
        .map(|m| {
            Selection::from(*m)
                .select_matcher(test_attrs)
                .nodes()
                .to_vec()
        })
        .unwrap_or_default();
    // Nothing below changes the tree, so its answers hold for the whole loop. An element outside
    // the document's tree (a detached content root's) is asked directly.
    let around = surroundings(&doc.root());

    for element in candidates.iter().chain(inside_main.iter()) {
        if doomed.holds(element) {
            continue;
        }
        let tag = tag_name(element);
        let flags = around.get(&element.id).copied();
        if !partial_spares(element, &tag, flags) && named_by_partial(element, &tag) {
            doomed.push(*element);
        }
    }
}

/// Whether the partial table dooms `element`, asked of the tree as it stands: the question [`collect_partial`]
/// answers for every candidate, for a form [`keeps_form`] weighs on the tree the collection read.
fn partial_dooms(element: &NodeRef<'_>, tag: &str) -> bool {
    !partial_spares(element, tag, None) && named_by_partial(element, tag)
}

/// Whether the partial table spares `element` whatever its name: a site extractor's output (comment trees), which is
/// already curated, and `code` and `pre`, what sits inside one and what holds a `pre`, whose class names say what
/// language the code is, not what the page furniture is -- a `<pre class="highlight-footer">` is not boilerplate.
/// `flags` are [`surroundings`]' answers for the element where its walk has them; without them, each question is
/// asked of the tree as it stands.
fn partial_spares(element: &NodeRef<'_>, tag: &str, flags: Option<u8>) -> bool {
    let known = |bit: u8| flags.map(|f| f & bit != 0);
    let extractor_output = || {
        EXTRACTOR_OUTPUT
            .as_ref()
            .is_some_and(|m| has_ancestor_match(element, m))
    };
    let holds_pre = || {
        PRE.as_ref().is_some_and(|m| {
            !Selection::from(*element)
                .select_single_matcher(m)
                .is_empty()
        })
    };
    let in_code = || {
        CODE_CONTEXT
            .as_ref()
            .is_some_and(|m| has_ancestor_match(element, m))
    };
    known(IN_EXTRACTOR_OUTPUT).unwrap_or_else(extractor_output)
        || tag == "code"
        || tag == "pre"
        || known(HOLDS_PRE).unwrap_or_else(holds_pre)
        || known(IN_CODE).unwrap_or_else(in_code)
}

/// Whether a partial selector names `element` by its test attributes or its id. A heading is read by its class
/// alone.
fn named_by_partial(element: &NodeRef<'_>, tag: &str) -> bool {
    let is_heading = matches!(tag, "h1" | "h2" | "h3" | "h4" | "h5" | "h6");
    let attrs = test_attributes(element, is_heading);
    let id = if is_heading {
        String::new()
    } else {
        element
            .attr("id")
            .map(|i| i.to_lowercase())
            .unwrap_or_default()
    };
    let has_attrs = !attrs.trim().is_empty();
    if !has_attrs && id.is_empty() {
        return false;
    }
    // A delimited id (`feedback-form`) is substring-matched like the other attributes, but a
    // delimiter-less one is usually a content anchor concatenated from heading words
    // (`loopsandfeedback`) -- substring matching would wrongly strip it on `feedback` -- so
    // it has to equal a whole selector token.
    let id_has_delimiter = id
        .chars()
        .any(|c| c.is_whitespace() || matches!(c, '_' | '-' | ':' | '.'));
    let id_match = !id.is_empty()
        && if id_has_delimiter {
            partial_matches(&id)
        } else {
            partial_matches_whole(&id)
        };
    (has_attrs && partial_matches(&attrs)) || id_match
}

/// An insertion-ordered set of nodes, mirroring the `Map<Element, ...>` upstream collects into.
struct Doomed<'a> {
    order: Vec<NodeRef<'a>>,
    seen: HashSet<NodeId>,
}

impl<'a> Doomed<'a> {
    fn new() -> Self {
        Self {
            order: Vec::new(),
            seen: HashSet::new(),
        }
    }

    fn holds(&self, node: &NodeRef<'a>) -> bool {
        self.seen.contains(&node.id)
    }

    fn push(&mut self, node: NodeRef<'a>) {
        if self.seen.insert(node.id) {
            self.order.push(node);
        }
    }
}

/// Remove clutter by exact selector and by partial attribute match, as upstream's one pass.
///
/// `main` is the already-identified content root. It is not optional in spirit: several of the
/// exact selectors (`[aria-hidden="true"]`, `.hidden`, `[role="dialog"]`) routinely match a
/// *wrapper around* the article rather than clutter beside it, and removing one takes the
/// article with it. Upstream guards this explicitly -- "skip elements that are ancestors of
/// mainContent to avoid disconnecting it" -- and without the guard the port silently returns
/// almost nothing on exactly the pages the guard was written for.
///
/// Args:
///     doc: the document being pruned.
///     main: the content root, protected from removal along with all its ancestors.
///     remove_exact: apply the `EXACT_SELECTORS` table.
///     remove_partial: apply the `PARTIAL_SELECTORS` table.
///     skip_hidden_exact: leave hidden elements alone, for the ladder rung that keeps them.
///
/// Returns the number of elements collected for removal. Exact selectors are applied one at a
/// time rather than as the joined `EXACT_SELECTORS_JOINED` string: one unsupported selector in a
/// 200-way comma list would take the whole list down with it, and a table generated from
/// upstream can outrun the engine.
pub fn remove_by_selector<'a>(
    doc: &'a Document,
    main: Option<&NodeRef<'a>>,
    remove_exact: bool,
    remove_partial: bool,
    skip_hidden_exact: bool,
) -> usize {
    let exact = remove_exact.then(|| exact_doomed(doc, skip_hidden_exact));
    let keep_content_forms = false;
    remove_by_selector_with(
        doc,
        main,
        exact.as_deref(),
        remove_partial,
        keep_content_forms,
    )
    .collected
}

/// What one selector pass did: the elements it collected for removal, and how many of them were forms in the content
/// root it unwrapped instead (`Divergences::keep_content_forms`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Removal {
    pub collected: usize,
    pub forms_unwrapped: usize,
}

/// What `collect_exact` collects from `doc`, as node ids, in its order: a function of the tree
/// alone, so a tree copied before any change answers with the same ids.
pub fn exact_doomed(doc: &Document, skip_hidden_exact: bool) -> Vec<NodeId> {
    let mut doomed = Doomed::new();
    collect_exact(doc, skip_hidden_exact, &mut doomed);
    doomed.order.iter().map(|n| n.id).collect()
}

/// [`remove_by_selector`] with the exact selectors' collection given -- [`exact_doomed`] of this
/// tree, or of a copy of it -- or `None` for the exact selectors off. `keep_content_forms` is
/// `Divergences::keep_content_forms`.
pub fn remove_by_selector_with<'a>(
    doc: &'a Document,
    main: Option<&NodeRef<'a>>,
    exact: Option<&[NodeId]>,
    remove_partial: bool,
    keep_content_forms: bool,
) -> Removal {
    let mut doomed = Doomed::new();
    for id in exact.unwrap_or_default() {
        doomed.push(doc.tree.get(id).expect("an id of this tree"));
    }
    if remove_partial {
        collect_partial(doc, main, &mut doomed);
    }

    let Doomed { order, seen } = doomed;
    // Every form is weighed before anything is removed, on the tree the collections read, so that what the loop
    // removes first cannot decide; in collection order, so an outer form is decided before one nested in it. Without
    // a content root no form's text can reach an answer.
    let mut kept_forms: HashSet<NodeId> = HashSet::new();
    if let Some(main) = main.filter(|_| keep_content_forms) {
        for element in &order {
            if element.has_name("form")
                && keeps_form(element, main, remove_partial, &seen, &kept_forms)
            {
                kept_forms.insert(element.id);
            }
        }
    }
    let collected = order.len();
    let mut forms_unwrapped = 0;
    // Asked once of the document, and of the content root when an earlier pass has cut it out of the document (removing
    // a hidden wrapper around it), rather than of every collected element: most pages hold no list -- the `#footnotes`
    // the footnote pass builds counts as one -- and the check as written costs about 0.5% of the engine's parse time on
    // crawl pages. The list has no child, sibling or pseudo-class selector
    // (`the_footnote_list_has_no_combinator_the_selector_pass_could_change`), so nothing this loop removes or unwraps
    // can create a match where there was none.
    let detached_root = main.filter(|m| !contains(&doc.root(), m));
    let footnote_lists = FOOTNOTE_LISTS.as_ref().filter(|lists| {
        lists.exists_below(&doc.root())
            || detached_root.is_some_and(|m| lists.matches(m) || lists.exists_below(m))
    });
    for element in order {
        // Never disconnect the content root by removing something that contains it.
        if main.is_some_and(|m| contains(&element, m)) {
            continue;
        }
        let tag = tag_name(&element);
        // Heading anchor links are handled by the heading transform, not removed here.
        if tag == "a"
            && HEADING
                .as_ref()
                .is_some_and(|m| has_ancestor_match(&element, m))
        {
            continue;
        }
        // A form holding the page's prose is mostly a layout wrapper: unwrap it, as an inline button is. Before the
        // footnote check, which would keep a form holding a footnote list whole, checkboxes included; unwrapping keeps
        // the list and drops them.
        if kept_forms.contains(&element.id) {
            unwrap_form(&element);
            forms_unwrapped += 1;
            continue;
        }
        if footnote_lists.is_some_and(|lists| footnote_owned(lists, &element)) {
            continue;
        }
        // Backref links are generated by standardizeFootnotes, which runs earlier; removing them
        // would break the footnotes it just built.
        if class_name(&element)
            .split_whitespace()
            .any(|c| c == "footnote-backref")
            && FOOTNOTES_ROOT
                .as_ref()
                .is_some_and(|m| has_ancestor_match(&element, m))
        {
            continue;
        }
        if tag == "button" {
            // A button wrapping media (an image-zoom overlay) holds real content among its
            // chrome: hoist the media out and drop the rest.
            if let Some(media) = MEDIA.as_ref() {
                let inner = Selection::from(element)
                    .select_matcher(media)
                    .nodes()
                    .to_vec();
                if !inner.is_empty() {
                    if element.parent().is_some() {
                        for node in inner {
                            element.insert_before(&node.id);
                        }
                        element.remove_from_parent();
                    }
                    continue;
                }
            }
            // A button in running text carries the text (LeetCode's tooltip terms), so unwrap
            // rather than delete.
            if INLINE_CONTEXT
                .as_ref()
                .is_some_and(|m| has_ancestor_match(&element, m))
            {
                while let Some(child) = element.first_child() {
                    element.insert_before(&child.id);
                }
                element.remove_from_parent();
                continue;
            }
        }
        element.remove_from_parent();
    }
    Removal {
        collected,
        forms_unwrapped,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dom::{subject_key, Key};

    /// `surroundings` answers each of its three questions as asking it of the element does, on
    /// defuddle's fixtures and on markup built for each: extractor output and code at any depth,
    /// `pre` inside foreign content, and an element below a non-element node an edit put there.
    #[test]
    fn surroundings_answer_as_each_element_asked_alone() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/fixtures/defuddle");
        let mut paths: Vec<_> = std::fs::read_dir(dir)
            .expect("the upstream fixtures")
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "html"))
            .collect();
        paths.sort();
        let mut pages: Vec<String> = vec![
            r#"<body><div data-defuddle="x"><p class="a"><span id="b">t</span></p></div><div data-DEFUDDLE><i class="c">u</i></div></body>"#.into(),
            r#"<body><pre class="p"><code class="c"><span class="s">x</span></code></pre><code><b class="d">y</b></code><div class="w"><div><pre>z</pre></div></div></body>"#.into(),
            r#"<body><svg><foreignObject><pre class="q">f</pre></foreignObject><g class="pre">g</g></svg><math><mi class="code">m</mi></math></body>"#.into(),
            r#"<body><div id="host" class="h"><span class="k">k</span></div></body>"#.into(),
        ];
        pages.extend(
            paths
                .iter()
                .map(|p| std::fs::read_to_string(p).unwrap_or_default()),
        );
        let mut checked = 0usize;
        for (n, html) in pages.iter().enumerate() {
            let doc = Document::from(html.as_str());
            if n == 3 {
                // A fragment node with a `pre` below it, inside an element.
                let host = doc.select("#host").nodes()[0];
                let fragment = doc.tree.create_node(dom_query::NodeData::Fragment);
                host.append_child(&fragment);
                let pre = doc.tree.new_element("pre");
                doc.tree.get_unchecked(&fragment).append_child(&pre.id);
            }
            let around = surroundings(&doc.root());
            for element in doc.root().descendants_it().filter(|e| e.is_element()) {
                let f = *around.get(&element.id).expect("every element is walked");
                let extractor = EXTRACTOR_OUTPUT
                    .as_ref()
                    .is_some_and(|m| has_ancestor_match(&element, m));
                let code = CODE_CONTEXT
                    .as_ref()
                    .is_some_and(|m| has_ancestor_match(&element, m));
                let pre = PRE
                    .as_ref()
                    .is_some_and(|m| !Selection::from(element).select_single_matcher(m).is_empty());
                assert_eq!(f & IN_EXTRACTOR_OUTPUT != 0, extractor, "page {n}");
                assert_eq!(f & IN_CODE != 0, code, "page {n}");
                assert_eq!(f & HOLDS_PRE != 0, pre, "page {n}");
                checked += usize::from(extractor || code || pre);
            }
        }
        assert!(checked > 1000, "{checked}");
    }

    fn exact_only(doc: &Document, main: Option<&NodeRef<'_>>, skip_hidden: bool) -> usize {
        remove_by_selector(doc, main, true, false, skip_hidden)
    }

    /// Upstream's `removeBySelector` skips what the footnote pass owns ([`footnote_owned`]). Here the exact
    /// rows `footer` and `.sidebar` match a list's wrappers, and the partial patterns `footer` and
    /// `article-share` the container `div.footnotes-footer` and its direct child. A footer with no list, and
    /// an element two levels inside a container, still go.
    #[test]
    fn footnote_containers_survive_the_selectors_that_match_their_wrappers() {
        let doc = Document::from(
            r##"<body><article><p>Body text<sup><a href="#fn1">1</a></sup>.</p></article>
               <footer><section role="doc-endnotes"><ol><li id="fn1">The cited source.</li></ol></section></footer>
               <div class="sidebar"><ol class="footnotes"><li id="fn2">A second note.</li></ol></div>
               <div class="footnotes-footer"><div class="article-share">Back to the text</div>
                 <div><div class="article-share">Share this</div></div></div>
               <footer><p>Site footer</p></footer></body>"##,
        );
        // Each subject is collected, so what survives below survives the check and not a missing table row.
        let exact: HashSet<NodeId> = exact_doomed(&doc, false).into_iter().collect();
        for selector in ["footer", ".sidebar"] {
            for node in doc.select(selector).nodes() {
                assert!(exact.contains(&node.id), "{selector} is not collected");
            }
        }
        for node in doc.select(".footnotes-footer, .article-share").nodes() {
            assert!(
                partial_dooms(node, "div"),
                "{} is not collected",
                class_name(node)
            );
        }
        remove_by_selector(&doc, None, true, true, false);
        let text = doc.root().text();
        for kept in ["The cited source.", "A second note.", "Back to the text"] {
            assert!(text.contains(kept), "{kept:?} was removed: {text}");
        }
        for gone in ["Site footer", "Share this"] {
            assert!(!text.contains(gone), "{gone:?} was kept: {text}");
        }
    }

    #[test]
    fn removes_scripts_styles_and_ads() {
        let doc = Document::from(
            r#"<body><script>var x=1</script><style>p{}</style><div class="promo">buy</div>
               <p>real content</p></body>"#,
        );
        assert!(exact_only(&doc, None, false) >= 3);
        let html = doc.html();
        assert!(html.contains("real content"));
        assert!(!html.contains("var x=1") && !html.contains("buy"));
    }

    #[test]
    fn leaves_code_blocks_alone() {
        let doc = Document::from(
            r#"<body><pre><code><span class="promo">kept</span></code></pre></body>"#,
        );
        exact_only(&doc, None, false);
        assert!(
            doc.html().contains("kept"),
            "highlighting spans inside code must survive"
        );
    }

    #[test]
    fn never_disconnects_the_content_root() {
        // `[aria-hidden="true"]` is an exact selector, and it routinely wraps the article rather
        // than sitting beside it. Removing an ancestor of the content root takes the article
        // with it -- upstream guards this explicitly and so must we.
        let doc = Document::from(
            r#"<body><div aria-hidden="true"><article id="main"><p>the article</p></article></div></body>"#,
        );
        let main = doc.select("#main").nodes()[0];
        exact_only(&doc, Some(&main), false);
        assert!(
            doc.html().contains("the article"),
            "the content root must survive"
        );
    }

    #[test]
    fn still_removes_clutter_that_merely_sits_beside_the_root() {
        let doc = Document::from(
            r#"<body><article id="main"><p>keep</p></article><div class="promo">drop</div></body>"#,
        );
        let main = doc.select("#main").nodes()[0];
        exact_only(&doc, Some(&main), false);
        let html = doc.html();
        assert!(html.contains("keep") && !html.contains("drop"));
    }

    #[test]
    fn skip_hidden_exact_protects_a_dialog_inside_a_hidden_wrapper() {
        // The shape of upstream's issues--232: the article sits in an aria-hidden overlay whose
        // inner panel is role="dialog". Once the ladder decides to keep hidden content, the
        // selector pass must stop removing it too, or the rung is pointless.
        let html = r#"<body><div class="updates-overlay" aria-hidden="true">
            <div class="letter" role="dialog"><p>the article body</p></div></div></body>"#;

        let doc = Document::from(html);
        exact_only(&doc, None, false);
        assert!(
            !doc.html().contains("the article body"),
            "without the skip, it is removed"
        );

        let doc = Document::from(html);
        exact_only(&doc, None, true);
        assert!(
            doc.html().contains("the article body"),
            "with the skip, it survives"
        );
    }

    #[test]
    fn every_generated_exact_selector_compiles() {
        // The tables are generated from upstream, so an unsupported construct is a porting gap.
        // Failing here is far easier to diagnose than boilerplate silently surviving extraction.
        let bad = crate::dom::unsupported(EXACT_SELECTORS.iter().copied());
        assert!(
            bad.is_empty(),
            "selectors this engine cannot compile: {bad:?}"
        );
    }

    #[test]
    fn every_generated_partial_selector_is_accounted_for() {
        // A regenerated constants table that introduces a new lookaround pattern must fail
        // loudly here rather than silently stop removing what upstream removes.
        let unhandled: Vec<&str> = PARTIAL_SELECTORS
            .iter()
            .copied()
            .filter(|p| !LOOKAROUNDS.iter().any(|l| l.source == *p))
            .filter(|p| Regex::new(&format!("(?i){}", to_rust_syntax(p))).is_err())
            .collect();
        assert!(
            unhandled.is_empty(),
            "partial patterns this engine cannot compile: {unhandled:?}"
        );
        assert!(PARTIAL_PLAIN.is_some() && PARTIAL_ANCHORED.is_some());
    }

    #[test]
    fn lookaround_patterns_keep_their_exceptions() {
        assert!(partial_matches("site-logo"));
        assert!(partial_matches("logo-wrap"));
        assert!(!partial_matches("blogosphere"));
        assert!(!partial_matches("main-access-wall"));
        assert!(partial_matches("access-wall"));
        assert!(partial_matches("related-posts"));
        // `h2-related` is a heading slug, not a related-posts widget -- but the string also has
        // to dodge every other pattern in the table for this to prove anything.
        assert!(!partial_matches("h2-related"));
    }

    #[test]
    fn partial_match_removes_by_class_and_test_attribute() {
        let doc = Document::from(
            r#"<body><article id="main"><p>keep</p>
               <div class="newsletter-signup">go away</div>
               <div data-testid="share-box">also gone</div></article></body>"#,
        );
        let main = doc.select("#main").nodes()[0];
        remove_by_selector(&doc, Some(&main), false, true, false);
        let html = doc.html();
        assert!(html.contains("keep"));
        assert!(!html.contains("go away") && !html.contains("also gone"));
    }

    #[test]
    fn a_delimiterless_id_must_match_a_whole_token() {
        // `loopsandfeedback` is a heading anchor; substring-matching it on `feedback` would
        // delete the section. `feedback-form` is genuinely clutter.
        let doc = Document::from(
            r#"<body><article id="main"><div id="loopsandfeedback">essay section</div>
               <div id="feedback-form">rate us</div></article></body>"#,
        );
        let main = doc.select("#main").nodes()[0];
        remove_by_selector(&doc, Some(&main), false, true, false);
        let html = doc.html();
        assert!(html.contains("essay section"));
        assert!(!html.contains("rate us"));
    }

    #[test]
    fn headings_are_matched_on_class_only() {
        let doc = Document::from(
            r#"<body><article id="main"><h2 id="related-work">Related work</h2>
               <h2 class="sidebar-content">Sidebar</h2></article></body>"#,
        );
        let main = doc.select("#main").nodes()[0];
        remove_by_selector(&doc, Some(&main), false, true, false);
        let html = doc.html();
        assert!(html.contains("Related work"), "heading ids are auto-slugs");
        assert!(!html.contains("Sidebar"));
    }

    /// The selector pass rooted at `#main`, over the exact collection of `doc` as it stands.
    fn pass_with(doc: &Document, remove_partial: bool, keep_content_forms: bool) -> Removal {
        let main = doc.select("#main").nodes()[0];
        let exact = exact_doomed(doc, false);
        remove_by_selector_with(
            doc,
            Some(&main),
            Some(&exact),
            remove_partial,
            keep_content_forms,
        )
    }

    /// The pass with the partial table off, as the ladder's first rung runs it, keeping content forms.
    fn pass_keeping_forms(doc: &Document) -> Removal {
        let remove_partial = false;
        let keep_content_forms = true;
        pass_with(doc, remove_partial, keep_content_forms)
    }

    /// [`pass_keeping_forms`] with every form deleted, as upstream deletes them.
    fn pass_deleting_forms(doc: &Document) -> Removal {
        let remove_partial = false;
        let keep_content_forms = false;
        pass_with(doc, remove_partial, keep_content_forms)
    }

    /// `sentences` sentences of page prose, twelve words each.
    fn prose(sentences: usize) -> String {
        "A sentence of ordinary page prose that a reader came here for. ".repeat(sentences)
    }

    /// A page whose only form, with the attributes given, holds 60 words of prose.
    fn page_with_form(attrs: &str) -> Document {
        Document::from(format!(
            r#"<body id="main"><p>The article itself.</p><form {attrs}><p>{}</p><input name="q"></form></body>"#,
            prose(5)
        ))
    }

    /// An ASP.NET page: the content root is the body, and one form wraps everything in it.
    const WRAPPED_PAGE: &str = r#"<body id="main"><form id="form1" action="./"><input type="hidden" name="__VIEWSTATE" value="x">
        <h1>Equestrian hat bag</h1><p>A padded bag that keeps a riding hat clean and dry between lessons, with a
        fleece lining, a carry handle and a zipped pocket for gloves. It fits every standard skull cap and most
        peaked riding hats, and folds flat when it is not in use, so it travels in a tack trunk or under a car
        seat without taking up room.</p><label for="qty">Quantity</label><select id="qty"><option>1</option></select>
        <input type="checkbox" id="gift" name="gift"><label for="gift">Gift wrap</label>
        <button type="submit">Add to basket</button></form></body>"#;

    #[test]
    fn upstream_deletes_a_form_that_holds_the_page() {
        let doc = Document::from(WRAPPED_PAGE);
        let removal = pass_deleting_forms(&doc);
        assert!(
            !doc.html().contains("padded bag"),
            "the control: upstream deletes every form"
        );
        assert_eq!(removal.forms_unwrapped, 0);
    }

    #[test]
    fn a_form_that_holds_the_page_is_unwrapped_and_its_controls_still_go() {
        let doc = Document::from(WRAPPED_PAGE);
        let removal = pass_keeping_forms(&doc);
        let html = doc.html();
        assert!(html.contains("padded bag") && html.contains("Equestrian hat bag"));
        // The exact table spares checkboxes, for the task lists in content; a form's go with it.
        for gone in [
            "<form",
            "<input",
            "<label",
            "<select",
            "<option",
            "<button",
            "Add to basket",
            "Quantity",
            "Gift wrap",
        ] {
            assert!(!html.contains(gone), "{gone} should be gone: {html}");
        }
        assert_eq!(removal.forms_unwrapped, 1);
    }

    #[test]
    fn an_unwrapped_forms_options_keep_a_space_between_them() {
        // Contact Form 7's options: an input, then its label, and nothing between one option and the next.
        for kind in ["checkbox", "radio"] {
            let options: String = ["By Post", "By Phone"]
                .iter()
                .map(|o| {
                    format!(r#"<span><input type="{kind}" value="{o}"><span>{o}</span></span>"#)
                })
                .collect();
            let doc = Document::from(format!(
                r#"<body id="main"><form id="form1"><p>{}</p><p>{options}</p></form></body>"#,
                prose(5)
            ));
            pass_keeping_forms(&doc);
            let html = doc.html();
            assert!(!html.contains("<input"), "{kind}: {html}");
            assert!(
                doc.root().text().contains("By Post By Phone"),
                "{kind}: {html}"
            );
        }
    }

    #[test]
    fn a_form_of_links_and_controls_is_deleted_under_the_switch() {
        // A product finder and a country selector, neutrally named: a heading, a label, controls and links, but no
        // prose. The page's own form is the control: only it holds prose, and only it is kept.
        let countries: String = (0..80)
            .map(|i| format!(r#"<li><a href="/c/{i}">Country number {i}</a></li>"#))
            .collect();
        let page = format!(
            r#"<body id="main"><form id="form1"><p>{}</p></form><form class="finder"><h3>Find a product</h3>
               <label>Terms</label><input name="q"><button>Go</button></form>
               <form id="locale"><ul>{countries}</ul></form></body>"#,
            prose(5)
        );
        let remove_partial = false;
        for keep_content_forms in [false, true] {
            let doc = Document::from(page.as_str());
            let removal = pass_with(&doc, remove_partial, keep_content_forms);
            let html = doc.html();
            assert_eq!(
                html.contains("ordinary page prose"),
                keep_content_forms,
                "{html}"
            );
            assert_eq!(removal.forms_unwrapped, usize::from(keep_content_forms));
            assert!(
                !html.contains("Find a product") && !html.contains("Country number"),
                "{html}"
            );
        }
    }

    #[test]
    fn a_form_named_or_roled_a_widget_is_deleted_whatever_prose_it_holds() {
        let doc = page_with_form(r#"id="form1""#);
        pass_keeping_forms(&doc);
        assert!(
            doc.html().contains("ordinary page prose"),
            "the control: the same form, neutrally named, is kept"
        );
        for attrs in [
            r#"class="wc_privacy_form_v2""#,
            r#"id="commentform""#,
            r#"class="NewsletterSignup""#,
            r#"id="loginform""#,
            r#"id="registerform""#,
            r#"id="lostpasswordform""#,
            r#"class="popup-form""#,
            r#"id="quote-modal""#,
            r#"class="offcanvas-booking""#,
            r#"class="lightbox-enquiry""#,
            r#"role="search""#,
            r#"role=" Menu ""#,
        ] {
            let doc = page_with_form(attrs);
            let removal = pass_keeping_forms(&doc);
            let html = doc.html();
            assert!(
                html.contains("The article itself.") && !html.contains("ordinary page prose"),
                "{attrs}: {html}"
            );
            assert_eq!(removal.forms_unwrapped, 0, "{attrs}");
        }
    }

    #[test]
    fn a_form_another_exact_selector_dooms_is_deleted_under_the_switch() {
        // Only the `form` row is relaxed: a form hidden, a dialog or named by another row goes as upstream sends it.
        let doc = page_with_form(r#"id="form1""#);
        let removal = pass_keeping_forms(&doc);
        assert!(
            doc.html().contains("ordinary page prose") && removal.forms_unwrapped == 1,
            "the control: the same form, neutrally named, is kept"
        );
        for attrs in [
            r#"aria-hidden="true""#,
            "hidden",
            r#"role="dialog""#,
            r#"class="copyright""#,
            r#"class="pagination""#,
        ] {
            let doc = page_with_form(attrs);
            let removal = pass_keeping_forms(&doc);
            let html = doc.html();
            assert!(
                html.contains("The article itself.") && !html.contains("ordinary page prose"),
                "{attrs}: {html}"
            );
            assert_eq!(removal.forms_unwrapped, 0, "{attrs}");
        }
    }

    #[test]
    fn a_form_nested_in_a_kept_form_is_kept_too() {
        // html5ever nests a form when `</form>` arrives with an element still open in it: form2 lands in form1's div.
        let doc = Document::from(format!(
            r#"<body id="main"><form id="form1"><div><p>{}</p></form><form id="form2"><p>Second. {}</p></form></div></body>"#,
            prose(5),
            prose(5)
        ));
        assert!(
            !doc.select("#form1 #form2").is_empty(),
            "the parser nests the forms"
        );
        let removal = pass_keeping_forms(&doc);
        let html = doc.html();
        assert!(
            html.contains("Second.") && !html.contains("<form"),
            "{html}"
        );
        assert_eq!(removal.forms_unwrapped, 2);
    }

    #[test]
    fn a_form_directly_in_a_collected_root_is_kept() {
        // The partial table names the root (`related`), and the loop never removes the root, so the form's text stays.
        let doc = Document::from(format!(
            r#"<body><div id="main" class="related-posts"><p>The article itself.</p><form><p>{}</p></form></div></body>"#,
            prose(5)
        ));
        let (remove_partial, keep_content_forms) = (true, true);
        let removal = pass_with(&doc, remove_partial, keep_content_forms);
        assert!(doc.html().contains("ordinary page prose"), "{}", doc.html());
        assert_eq!(removal.forms_unwrapped, 1);
    }

    #[test]
    fn a_form_outside_the_root_or_in_a_block_the_pass_deletes_goes_as_upstream_sends_it() {
        // One form in the root, the control, and four whose text cannot reach the answer: in the root's `<footer>`
        // (a row above `form`) and `.sidebar` (a row below it), and outside the root, in an `<aside>` and bare.
        let form = |marker: &str| format!("<form><p>{marker}. {}</p></form>", prose(5));
        let page = format!(
            r#"<body><div id="main"><p>The article itself.</p>{}<footer>{}</footer><div class="sidebar">{}</div></div>
               <aside>{}</aside>{}</body>"#,
            form("Kept form"),
            form("Footer form"),
            form("Sidebar form"),
            form("Aside form"),
            form("Bare form"),
        );
        let doc = Document::from(page.as_str());
        let removal = pass_keeping_forms(&doc);
        let html = doc.html();
        assert!(html.contains("Kept form"), "{html}");
        for gone in ["Footer form", "Sidebar form", "Aside form", "Bare form"] {
            assert!(!html.contains(gone), "{gone}: {html}");
        }
        assert_eq!(removal.forms_unwrapped, 1);
    }

    /// A footer the pass skips because it holds a footnote list still stands between the root and a form in it, so the
    /// form goes, as upstream deletes it, and the list stays -- unless the form holds a list itself, which keeps it
    /// whole, checkbox included. The form directly in the root is the control: it qualifies, and is unwrapped.
    #[test]
    fn a_form_in_a_footer_kept_for_its_footnotes_goes_unless_it_holds_one() {
        let page = format!(
            r#"<body><div id="main"><p>The article itself.</p><form><p>Kept form. {p}</p></form>
               <footer><ol class="footnotes"><li>The note.</li></ol><form><p>Footer form. {p}</p></form>
               <form><p>Footnoted form. {p}</p><ol class="footnotes"><li>Its own note.</li></ol>
               <input type="checkbox"></form></footer></div></body>"#,
            p = prose(5)
        );
        let doc = Document::from(page.as_str());
        let removal = pass_keeping_forms(&doc);
        let html = doc.html();
        for kept in [
            "Kept form",
            "The note.",
            "Footnoted form",
            "Its own note.",
            "checkbox",
        ] {
            assert!(html.contains(kept), "{kept}: {html}");
        }
        assert!(!html.contains("Footer form"), "{html}");
        assert_eq!(
            html.matches("<form").count(),
            1,
            "only the footnoted form is left whole: {html}"
        );
        assert_eq!(removal.forms_unwrapped, 1);
    }

    /// An earlier pass can cut the content root out of the document (removing a hidden wrapper around it); the
    /// footnote check still reads the root, as upstream's check on each element does.
    #[test]
    fn a_footnote_list_in_a_detached_content_root_is_still_owned() {
        let doc = Document::from(
            r#"<body><div id="wrap"><div id="main"><p>The article itself.</p>
               <div class="footnotes-footer"><div class="article-share">Back to the text</div></div>
               <div class="article-share">Share this</div></div></div></body>"#,
        );
        let main = doc.select("#main").nodes()[0];
        doc.select("#wrap").nodes()[0].remove_from_parent();
        let exact = exact_doomed(&doc, false);
        let remove_partial = true;
        let keep_content_forms = false;
        remove_by_selector_with(
            &doc,
            Some(&main),
            Some(&exact),
            remove_partial,
            keep_content_forms,
        );
        let text = main.text();
        assert!(text.contains("Back to the text"), "{text}");
        assert!(!text.contains("Share this"), "{text}");
    }

    /// A kept form that holds a footnote list is unwrapped like any kept form: the list stays, the checkbox goes.
    #[test]
    fn a_kept_form_holding_a_footnote_list_is_unwrapped() {
        let page = format!(
            r#"<body><div id="main"><p>The article itself.</p><form><p>{}</p>
               <ol class="footnotes"><li>The note.</li></ol><input type="checkbox"></form></div></body>"#,
            prose(5)
        );
        let doc = Document::from(page.as_str());
        let removal = pass_keeping_forms(&doc);
        let html = doc.html();
        assert_eq!(removal.forms_unwrapped, 1, "{html}");
        assert!(
            html.contains("The note.") && !html.contains("<form") && !html.contains("checkbox"),
            "{html}"
        );
    }

    #[test]
    fn a_form_a_partial_selector_names_goes_while_the_partial_table_is_on() {
        let keep_content_forms = true;
        for remove_partial in [true, false] {
            let doc = page_with_form(r#"id="feedback-form""#);
            pass_with(&doc, remove_partial, keep_content_forms);
            assert_eq!(
                doc.html().contains("ordinary page prose"),
                !remove_partial,
                "partial table on: {remove_partial}"
            );
        }
    }

    #[test]
    fn a_partial_named_forms_code_exemption_holds_whatever_the_table_order() {
        // The form's only `<pre>` sits in a block the pass deletes: `nav` before it reaches the form, `.sidebar` after.
        // Forms are weighed before anything is removed, so both spare it as the partial table would.
        let (remove_partial, keep_content_forms) = (true, true);
        for block in [
            "<nav><pre>fn main() {}</pre></nav>",
            r#"<div class="sidebar"><pre>fn main() {}</pre></div>"#,
        ] {
            let doc = Document::from(format!(
                r#"<body id="main"><form id="feedback-form"><p>{}</p>{block}</form></body>"#,
                prose(5)
            ));
            let removal = pass_with(&doc, remove_partial, keep_content_forms);
            assert!(doc.html().contains("ordinary page prose"), "{block}");
            assert_eq!(removal.forms_unwrapped, 1, "{block}");
        }
    }

    #[test]
    fn a_partial_named_form_holding_code_is_spared_as_the_partial_table_spares_any_element() {
        let doc = Document::from(format!(
            r#"<body id="main"><form id="feedback-form"><p>{}</p><pre>fn main() {{}}</pre></form></body>"#,
            prose(5)
        ));
        let (remove_partial, keep_content_forms) = (true, true);
        let removal = pass_with(&doc, remove_partial, keep_content_forms);
        let html = doc.html();
        assert!(
            html.contains("ordinary page prose") && html.contains("fn main()"),
            "{html}"
        );
        assert_eq!(removal.forms_unwrapped, 1);
    }

    #[test]
    fn a_forms_prose_leaves_out_what_the_pass_deletes_whatever_the_table_order() {
        // 36 words of the form's own, and 24 in a block the pass deletes: `nav` is a row before `form` in the table,
        // `.sidebar` and `[role="option"]` rows after it, and `.related-posts` the partial table's. Counted, the
        // block would carry the form past the bar.
        let page = |block: &str| {
            Document::from(format!(
                r#"<body id="main"><form id="form1"><p>{}</p>{block}</form></body>"#,
                prose(3)
            ))
        };
        let keep_content_forms = true;
        for remove_partial in [false, true] {
            let mut blocks = vec![
                format!("<nav><p>{}</p></nav>", prose(2)),
                format!(r#"<div class="sidebar"><p>{}</p></div>"#, prose(2)),
                format!(r#"<div role="option"><p>{}</p></div>"#, prose(2)),
            ];
            if remove_partial {
                blocks.push(format!(
                    r#"<div class="related-posts"><p>{}</p></div>"#,
                    prose(2)
                ));
            }
            for block in &blocks {
                let doc = page(block);
                pass_with(&doc, remove_partial, keep_content_forms);
                assert!(
                    !doc.html().contains("ordinary page prose"),
                    "partial table on: {remove_partial}; {block}"
                );
            }
            let doc = page(&format!("<div><p>{}</p></div>", prose(2)));
            pass_with(&doc, remove_partial, keep_content_forms);
            assert!(
                doc.html().contains("ordinary page prose"),
                "the control: the same words in a block the pass keeps carry the form"
            );
        }
    }

    #[test]
    fn a_forms_kept_scripts_and_controls_do_not_count_toward_the_bar() {
        // 36 words of prose and 24 more in an element the pass keeps but the count leaves out: a TeX script, which
        // the `script` row spares, and a hidden `<textarea>`, which a rung keeping hidden elements spares. The same
        // words as prose carry the form.
        let words = "x ".repeat(24);
        let page = |extra: &str| {
            Document::from(format!(
                r#"<body id="main"><form id="form1"><p>{}</p>{extra}</form></body>"#,
                prose(3)
            ))
        };
        let (remove_partial, keep_content_forms) = (false, true);
        // Each element with whether the exact collection skips hidden elements, as the rungs keeping them do.
        for (extra, skip_hidden_exact) in [
            (
                format!(r#"<script type="math/tex">{words}</script>"#),
                false,
            ),
            (format!("<textarea hidden>{words}</textarea>"), true),
        ] {
            let doc = page(&extra);
            let main = doc.select("#main").nodes()[0];
            let exact = exact_doomed(&doc, skip_hidden_exact);
            let removal = remove_by_selector_with(
                &doc,
                Some(&main),
                Some(&exact),
                remove_partial,
                keep_content_forms,
            );
            assert_eq!(removal.forms_unwrapped, 0, "{extra}");
        }
        let doc = page(&format!("<p>{words}</p>"));
        assert_eq!(
            pass_keeping_forms(&doc).forms_unwrapped,
            1,
            "the control: the same words as prose"
        );
    }

    #[test]
    fn a_form_is_kept_from_the_prose_threshold_up() {
        let form = |words: usize| {
            let prose = vec!["word"; words].join(" ");
            Document::from(format!(
                r#"<body id="main"><form><p>{prose}</p><input name="q"></form></body>"#
            ))
        };
        for (words, kept) in [(CONTENT_FORM_WORDS - 1, false), (CONTENT_FORM_WORDS, true)] {
            let doc = form(words);
            pass_keeping_forms(&doc);
            assert_eq!(doc.html().contains("word word"), kept, "{words} words");
        }
    }

    #[test]
    fn an_inline_button_is_unwrapped_rather_than_deleted() {
        let doc = Document::from(
            r#"<body><article id="main"><p>the <button class="tooltip-content">term</button>
               matters</p></article></body>"#,
        );
        let main = doc.select("#main").nodes()[0];
        remove_by_selector(&doc, Some(&main), false, true, false);
        let html = doc.html();
        assert!(html.contains("term"), "inline button text is content");
        assert!(!html.contains("<button"));
    }

    /// Every element of every upstream fixture, with each exact selector it matches.
    fn fixture_documents() -> Vec<(String, Document)> {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/fixtures/defuddle");
        let mut docs: Vec<(String, Document)> = std::fs::read_dir(dir)
            .expect("the upstream fixtures")
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "html"))
            .map(|p| {
                let html = std::fs::read_to_string(&p).unwrap_or_default();
                (p.display().to_string(), Document::from(html.as_str()))
            })
            .collect();
        docs.sort_by(|a, b| a.0.cmp(&b.0));
        assert!(docs.len() > 100, "found {} fixtures", docs.len());
        docs
    }

    #[test]
    fn subject_keys_read_the_rightmost_compound() {
        let key = |s| subject_key(s);
        assert_eq!(key("#barrier-page"), Some(Key::Id("barrier-page".into())));
        assert_eq!(
            key(".ad:not([class*=\"gradient\"])"),
            Some(Key::Class("ad".into()))
        );
        assert_eq!(
            key("header:not(:has(p + p)):not(:has(img))"),
            Some(Key::Tag("header".into()))
        );
        assert_eq!(key("[class$=\"-ad\" i]"), Some(Key::Attr("class".into())));
        assert_eq!(
            key("input[type=\"checkbox\"][id*=\"drawer\" i]"),
            Some(Key::Tag("input".into()))
        );
        assert_eq!(
            key("[data-testid=\"load-more-posts\"] + div"),
            Some(Key::Tag("div".into()))
        );
        assert_eq!(
            key("[data-testid=\"photoviewer-children-figure\"] > span"),
            Some(Key::Tag("span".into()))
        );
        assert_eq!(
            key("li span[class*=\"ltx_tag\" i][class*=\"ltx_tag_item\" i]"),
            Some(Key::Tag("span".into()))
        );
        assert_eq!(
            key("[aria-hidden=\"true\"]:not([class*=\"math\"]):not(svg):not([class*=\"paywall\"])"),
            Some(Key::Attr("aria-hidden".into()))
        );
        // nothing it cannot read is keyed: such a selector is tried on every element
        assert_eq!(key("a, b"), None);
        assert_eq!(key("*"), None);
        assert_eq!(key(":is(.a, .b)"), None);
        assert_eq!(key("p::before"), None);
        assert_eq!(key(".a\\:b"), None);
    }

    #[test]
    fn every_exact_match_carries_its_selectors_key() {
        let index = &*EXACT_INDEX;
        let mut candidates = Vec::new();
        let mut checked = 0usize;
        for (path, doc) in fixture_documents() {
            for node in doc.root().descendants_it().filter(|n| n.is_element()) {
                index.candidates(&node, &mut candidates);
                for (i, matcher) in EXACT.iter().enumerate() {
                    if node.is_match(matcher) {
                        checked += 1;
                        assert!(
                            candidates.binary_search(&i).is_ok(),
                            "{path}: {:?} matches {} without its key",
                            node.node_name(),
                            EXACT_SELECTORS[i]
                        );
                    }
                }
            }
        }
        assert!(checked > 1000, "only {checked} matches checked");
    }

    #[test]
    fn exact_hits_visit_what_a_walk_per_selector_visits_first() {
        for (path, doc) in fixture_documents() {
            let mut seen = HashSet::new();
            let mut expected = Vec::new();
            for matcher in EXACT.iter() {
                for el in doc.select_matcher(matcher).nodes() {
                    if seen.insert(el.id) {
                        expected.push(el.id);
                    }
                }
            }
            let got: Vec<NodeId> = exact_hits(&doc).iter().map(|n| n.id).collect();
            assert_eq!(got, expected, "{path}");
        }
    }
}
