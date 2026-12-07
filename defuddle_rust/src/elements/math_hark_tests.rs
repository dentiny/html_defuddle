//! The maths rule's readers and rebuilds under `convert_mathml`, one group of tests a cause, each on the page path
//! (`apply_math_rules`) and on the fragment path (`standardize_math`). Markup is hand-written in the shapes the crawl's
//! pages carry (KaTeX, MathJax 2, 3 and 4, MediaWiki, WP-KaTeX, Quill, Centre Mersenne); no page's text is copied.

use super::*;
use dom_query::Document;

/// The page path: `body` standardized with `convert_mathml` (or upstream's rule), returned as markup.
fn page(body: &str, convert: bool) -> String {
    let doc = Document::from(format!("<body>{body}</body>").as_str());
    apply_math_rules(&doc.select("body").nodes()[0], convert);
    doc.select("body").html().to_string()
}

/// The fragment path: one formula in a stand-in for its parent.
fn fragment(body: &str) -> Option<String> {
    standardize_math(
        &[format!(r#"<div data-hark-math-root="">{body}</div>"#)],
        true,
        false,
    )
    .remove(0)
}

/// Every `<math>`'s `data-latex` in `html`, in order, its escapes undone; MathJax 4's own `data-latex` on the nodes
/// of a formula is not one.
fn latexes(html: &str) -> Vec<String> {
    let re = Regex::new(r#"<math [^>]*data-latex="([^"]*)""#).unwrap();
    re.captures_iter(html)
        .map(|c| {
            c[1].replace("&quot;", "\"")
                .replace("&lt;", "<")
                .replace("&gt;", ">")
                .replace("&amp;", "&")
        })
        .collect()
}

/// Whether the `<math>` holding `tex` is a block.
fn is_block(html: &str, tex: &str) -> bool {
    let doc = Document::from(html);
    doc.select("math").nodes().iter().any(|m| {
        m.attr("data-latex").is_some_and(|l| &*l == tex)
            && m.attr("display").is_some_and(|d| &*d == "block")
    })
}

// --- 1. MathJax 2 `math/mml` scripts ---------------------------------------------------------------------------------

#[test]
fn a_mathml_script_is_read_as_its_mathml() {
    let body = concat!(
        r#"<p>The form <script type="math/mml"><math><mi>y</mi><mo>=</mo><mi>m</mi><mi>x</mi></math></script> holds.</p>"#,
        r#"<div><script type="math/mml; mode=display"><math><mfrac><mn>1</mn><mi>n</mi></mfrac></math></script></div>"#
    );
    let html = page(body, true);
    assert_eq!(latexes(&html), vec!["y = m x", r"\frac{1}{n}"], "{html}");
    assert!(
        is_block(&html, r"\frac{1}{n}"),
        "mode=display is a block: {html}"
    );
    assert!(!html.contains("<script"), "{html}");
    // upstream reads no MathML script: the formula is emptied
    assert_eq!(latexes(&page(body, false)), vec!["", ""]);
    let out = fragment(
        r#"<script type="math/mml"><math><msup><mi>x</mi><mn>2</mn></msup></math></script>"#,
    )
    .unwrap();
    assert_eq!(latexes(&out), vec!["x^{2}"], "{out}");
}

/// A `math/mml` script whose MathML would nest past the depth guard's bound is not read, and the formula is left as
/// it came: the page's guard reads a script's content as text, so it never saw that nesting, which the formula's
/// `<math>` would have carried into the answer. The bound counts the script's own ancestors: MathML a few levels
/// short of it by itself is past it on a page.
#[test]
fn a_mathml_script_nested_past_the_depth_guard_is_left_as_it_came() {
    let nested = |depth: usize| {
        format!(
            r#"<p>Then <script type="math/mml"><math>{}<mi>x</mi>{}</math></script> holds.</p>"#,
            "<mrow>".repeat(depth),
            "</mrow>".repeat(depth)
        )
    };
    for depth in [300, crate::depth_guard::MAX_NESTING_DEPTH - 3] {
        let body = nested(depth);
        let html = page(&body, true);
        assert!(latexes(&html).is_empty(), "{depth}: {}", &html[..200]);
        assert!(html.contains(r#"<script type="math/mml">"#), "{depth}");
        assert_eq!(fragment(&body), None, "{depth}");
    }
    let html = page(&nested(20), true);
    assert_eq!(latexes(&html), vec!["x"], "{html}");
}

/// A rendered frame reads its own source script, MathML or TeX, and takes only its own script and preview with it:
/// upstream gave every frame of a paragraph the paragraph's first script and swept the others' before they were read.
#[test]
fn each_mathjax2_frame_reads_its_own_script() {
    let frame = |n: usize, glyphs: &str, kind: &str, source: &str| {
        format!(
            r#"<span class="MathJax_Preview"></span><span class="MathJax" id="MathJax-Element-{n}-Frame"><nobr><span class="math"><span class="mrow">{glyphs}</span></span></nobr></span><script type="{kind}" id="MathJax-Element-{n}">{source}</script>"#
        )
    };
    let body = format!(
        "<p>Since {} commutes with {}, and {} is a line.</p>",
        frame(1, r#"<span class="mi">f</span>"#, "math/tex", "f"),
        frame(2, r#"<span class="mi">s</span>"#, "math/tex", "s^{0}_0"),
        frame(
            3,
            r#"<span class="mi">y</span>"#,
            "math/mml",
            "<math><mi>y</mi><mo>=</mo><mn>2</mn></math>"
        ),
    );
    let html = page(&body, true);
    assert_eq!(latexes(&html), vec!["f", "s^{0}_0", "y = 2"], "{html}");
    assert!(
        !html.contains("<script") && !html.contains("MathJax_Preview"),
        "{html}"
    );
    assert_eq!(
        latexes(&page(&body, false)),
        vec!["f", "", ""],
        "the control"
    );
}

/// A display formula's frame sits in a `.MathJax_Display` block, its script after the block.
#[test]
fn a_mathjax2_display_block_reads_the_script_after_it() {
    let body = concat!(
        r#"<p>Text.</p><span class="MathJax_Preview"></span><div class="MathJax_Display"><span class="MathJax" id="MathJax-Element-7-Frame"><span class="math"><span class="mi">x</span></span></span></div>"#,
        r#"<script type="math/tex; mode=display" id="MathJax-Element-7">x^2 + 1</script>"#
    );
    let html = page(body, true);
    assert_eq!(latexes(&html), vec!["x^2 + 1"], "{html}");
    assert!(is_block(&html, "x^2 + 1"), "{html}");
}

// --- 2. KaTeX's HTML-only output --------------------------------------------------------------------------------------

/// KaTeX's fraction of `\frac{1}{b-a}`: the denominator's row first, as KaTeX writes it.
fn katex_fraction(styled: bool) -> String {
    let row = |top: &str, inner: &str| {
        let style = if styled {
            format!(r#" style="top:{top}em;""#)
        } else {
            String::new()
        };
        format!(r#"<span{style}><span class="pstrut" style="height:3em;"></span>{inner}</span>"#)
    };
    format!(
        concat!(
            r#"<span class="katex"><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut"></span>"#,
            r#"<span class="mord"><span class="mopen nulldelimiter"></span><span class="mfrac"><span class="vlist-t vlist-t2"><span class="vlist-r"><span class="vlist">"#,
            "{}{}{}",
            r#"</span><span class="vlist-s">&#8203;</span></span><span class="vlist-r"><span class="vlist"><span></span></span></span></span></span>"#,
            r#"<span class="mclose nulldelimiter"></span></span></span></span></span>"#
        ),
        row(
            "-2.655",
            r#"<span class="mord"><span class="mord mathnormal">b</span><span class="mbin">−</span><span class="mord mathnormal">a</span></span>"#
        ),
        row("-3.23", r#"<span class="frac-line"></span>"#),
        row(
            "-3.446",
            r#"<span class="mord"><span class="mord">1</span></span>"#
        ),
    )
}

#[test]
fn katex_html_only_is_rebuilt_on_both_paths() {
    let html = page(
        &format!("<p>The mean is {}.</p>", katex_fraction(true)),
        true,
    );
    assert_eq!(latexes(&html), vec![r"\frac{1}{b - a}"], "{html}");
    // markup copied without the `style` that places each row: KaTeX's markup order still puts the numerator last
    let out = fragment(&katex_fraction(false)).unwrap();
    assert_eq!(latexes(&out), vec![r"\frac{1}{b - a}"], "{out}");
}

/// TeX the page wrote beside KaTeX's rendering, as an `aria-label` on the element wrapping it, comes first.
#[test]
fn a_katex_wrappers_tex_label_is_read_first() {
    let body = format!(
        r#"<p>Then <span role="math" aria-label="\frac{{1}}{{b-a}}">{}</span>.</p>"#,
        katex_fraction(true)
    );
    assert_eq!(latexes(&page(&body, true)), vec![r"\frac{1}{b-a}"]);
    let spoken = format!(
        r#"<p>Then <span aria-label="one over b minus a">{}</span>.</p>"#,
        katex_fraction(true)
    );
    assert_eq!(latexes(&page(&spoken, true)), vec![r"\frac{1}{b - a}"]);
}

/// A whole page under `convert_mathml` alone, or under upstream's rule.
fn parsed(article: &str, convert: bool) -> String {
    let prose = "A paragraph of prose long enough for the scorer to take the article as the page's content. ".repeat(4);
    let html = format!(
        "<html><head><title>t</title></head><body><nav><a href=\"/\">Home</a></nav><article><h1>Notes</h1><p>{prose}</p>{article}<p>{prose}</p></article></body></html>"
    );
    let divergences = crate::core::Divergences {
        convert_mathml: convert,
        ..Default::default()
    };
    crate::core::parse_with(&html, None, &divergences)
}

/// The selector pass deletes what is `aria-hidden`: KaTeX's HTML rendering, KaTeX's only copy of a formula when it
/// wrote no MathML, reaches the maths rule under `convert_mathml`.
#[test]
fn katex_html_survives_the_selector_pass_to_be_rebuilt() {
    let body = format!("<p>The mean is {}.</p>", katex_fraction(true));
    assert_eq!(latexes(&parsed(&body, true)), vec![r"\frac{1}{b - a}"]);
    assert!(
        latexes(&parsed(&body, false)).iter().all(|l| l.is_empty()),
        "the control: the formula is gone"
    );
}

// --- 3. MathJax 4: TeX on the math node ------------------------------------------------------------------------------

#[test]
fn mathjax4_tex_on_the_math_node_comes_before_any_conversion() {
    let chtml = concat!(
        r#"<p>The bound <mjx-container class="MathJax" jax="CHTML"><mjx-math data-latex="\frac{a}{b}"><mjx-mfrac data-latex="\frac{a}{b}"><mjx-frac>"#,
        r#"<mjx-num><mjx-mi data-latex="a"><mjx-c class="mjx-c1D44E TEX-I"></mjx-c></mjx-mi></mjx-num>"#,
        r#"<mjx-den><mjx-mi data-latex="b"><mjx-c class="mjx-c1D44F TEX-I"></mjx-c></mjx-mi></mjx-den></mjx-frac></mjx-mfrac></mjx-math></mjx-container>"#,
        r#" and <mjx-container class="MathJax" jax="CHTML"><mjx-math data-latex="\lnot"><mjx-mo><mjx-c class="mjx-cAC">¬</mjx-c></mjx-mo></mjx-math>"#,
        r#"<mjx-assistive-mml><math data-latex="\lnot"><mo data-latex="\lnot">¬</mo></math></mjx-assistive-mml></mjx-container>.</p>"#
    );
    assert_eq!(latexes(&page(chtml, true)), vec![r"\frac{a}{b}", r"\lnot"]);
    let svg = concat!(
        r#"<mjx-container class="MathJax" jax="SVG"><svg><g transform="scale(1,-1)"><g data-mml-node="math" data-latex="4(x + 2) = 10">"#,
        r#"<g data-mml-node="mn" data-latex="4"><use data-c="34"></use></g><g data-mml-node="mo" data-latex="("><use data-c="28"></use></g>"#,
        r#"</g></g></svg></mjx-container>"#
    );
    let out = fragment(svg).unwrap();
    assert_eq!(
        latexes(&out),
        vec!["4(x + 2) = 10"],
        "one formula, not one a glyph: {out}"
    );
    let semantic = r#"<mjx-container class="MathJax" jax="SVG"><svg><g data-mml-node="math" data-semantic-attributes="latex:px+q=r"><g data-mml-node="mi"><use data-c="70"></use></g></g></svg></mjx-container>"#;
    assert_eq!(latexes(&page(semantic, true)), vec!["px+q=r"]);
}

/// speech-rule-engine joins its `key:value` entries with `;`: the `latex` entry ends where the next begins, wherever
/// it stands among them, and a `;` inside the TeX stays.
#[test]
fn mathjax4_semantic_tex_is_its_own_entry() {
    let container = |attributes: &str| {
        format!(
            concat!(
                r#"<mjx-container class="MathJax" jax="SVG"><svg><g data-mml-node="math" "#,
                r#"data-semantic-attributes="{}"><g data-mml-node="mi"><use data-c="70"></use></g></g></svg>"#,
                r#"</mjx-container>"#
            ),
            attributes
        )
    };
    for (attributes, want) in [
        (r"latex:px+q=r;texclass:ORD", "px+q=r"),
        (r"texclass:ORD;latex:a\;b", r"a\;b"),
    ] {
        let html = page(&container(attributes), true);
        assert_eq!(latexes(&html), vec![want], "{html}");
    }
}

/// A container the rule reads nothing from is left as it came, and so are the formulas inside it: MathJax 4 writes
/// `data-latex` on every glyph, each of which would otherwise become a `<math>` inside the `<svg>`.
#[test]
fn what_is_inside_a_formula_left_as_it_came_is_left_with_it() {
    let body = concat!(
        r#"<p>Is <mjx-container class="MathJax" jax="SVG"><svg><g data-mml-node="math"><g data-mml-node="mn" data-latex="4"><path d="M0 0"></path></g>"#,
        r#"<g data-mml-node="mi" data-latex="x"><path d="M0 0"></path></g></g></svg></mjx-container> one?</p>"#
    );
    let html = page(body, true);
    assert!(!html.contains("<math") && html.contains("<svg"), "{html}");
}

// --- 4. MathJax SVG without assistive MathML ---------------------------------------------------------------------------

#[test]
fn mathjax_svg_reads_its_tex_alt_title_or_glyph_codes() {
    let alt = r#"<p>A moment <mjx-container class="MathJax" jax="SVG"><svg alt="M_{0}" role="img"><g data-mml-node="math"><g data-mml-node="mi"><use data-c="1D440"></use></g></g></svg></mjx-container> acts.</p>"#;
    assert_eq!(latexes(&page(alt, true)), vec!["M_{0}"]);
    let title = r#"<p>The label <svg class="mathjax" width="1.7ex" viewBox="0 -683 763 683"><title>Y</title><g data-mml-node="math"><g data-mml-node="mi"><use xlink:href="x"></use></g></g></svg> is predicted.</p>"#;
    assert_eq!(latexes(&page(title, true)), vec!["Y"]);
    assert_eq!(latexes(&fragment(title).unwrap()), vec!["Y"]);
    let codes = concat!(
        r#"<p>Then <span class="steminline"><svg role="img" viewBox="0 -750 1461 1000"><g transform="scale(1,-1)"><g data-mml-node="math">"#,
        r#"<g data-mml-node="mi"><path data-c="1D453" d="M0 0"></path></g><g data-mml-node="mo" transform="translate(550,0)"><path data-c="28" d="M0 0"></path></g>"#,
        r#"<g data-mml-node="mi" transform="translate(939,0)"><path data-c="1D465" d="M0 0"></path></g><g data-mml-node="mo" transform="translate(1511,0)"><path data-c="29" d="M0 0"></path></g>"#,
        r#"</g></g></svg></span> holds.</p>"#
    );
    // an `<svg>` outside any `mjx-container` (Asciidoctor's) is a formula by its `data-mml-node` tree
    assert_eq!(latexes(&page(codes, true)), vec![r"f \left(x\right)"]);
    assert!(
        latexes(&page(codes, false)).is_empty(),
        "upstream names no such svg"
    );
}

/// MathJax sizes its SVGs in `ex`, which the small-image removal reads as a few pixels; a formula's is spared.
#[test]
fn a_formula_svg_is_no_small_image() {
    let html = concat!(
        r#"<body><mjx-container><svg width="3.1ex" height="1.9ex" viewBox="0 -683 1373 848"><g data-mml-node="math"></g></svg></mjx-container>"#,
        r#"<svg class="mathjax" width="1.7ex" viewBox="0 -683 763 683"><title>Y</title></svg><svg class="icon" width="12" height="12" viewBox="0 0 12 12"></svg></body>"#
    );
    let doc = Document::from(html);
    let spared = crate::removals::small_images::find_small_images(&doc, false, true);
    assert_eq!(spared.len(), 1, "only the icon: {spared:?}");
    let upstream = crate::removals::small_images::find_small_images(&doc, false, false);
    assert_eq!(upstream.len(), 3, "{upstream:?}");
}

// --- 5. MathJax 2 rendering with no script and no MathML ------------------------------------------------------------

#[test]
fn a_mathjax2_rendering_alone_is_rebuilt_or_kept_as_it_came() {
    let html_css = r#"<p>Divide <span class="MathJax" id="MathJax-Element-1-Frame"><span class="math"><span class="mrow"><span class="mn">15</span><span class="mo">÷</span><span class="mn">7</span></span></span></span> now.</p>"#;
    assert_eq!(latexes(&page(html_css, true)), vec![r"15 \div 7"]);
    assert_eq!(latexes(&fragment(html_css).unwrap()), vec![r"15 \div 7"]);
    let common = concat!(
        r#"<p>So <span class="mjx-chtml MathJax_CHTML" id="MathJax-Element-2-Frame"><span class="mjx-math"><span class="mjx-mrow"><span class="mjx-msubsup">"#,
        r#"<span class="mjx-base"><span class="mjx-mi"><span class="mjx-char">r</span></span></span>"#,
        r#"<span class="mjx-sub"><span class="mjx-mn"><span class="mjx-char">2</span></span></span></span></span></span></span> holds.</p>"#
    );
    assert_eq!(latexes(&page(common, true)), vec!["r_{2}"]);
    // a script HTML-CSS does not place cannot be told a subscript or a superscript: the glyphs stay, not emptied
    let unplaced = r#"<p>Let <span class="MathJax"><span class="math"><span class="msubsup"><span class="mi">s</span><span class="mn">0</span></span></span></span> be.</p>"#;
    let kept = page(unplaced, true);
    assert!(
        latexes(&kept).is_empty() && kept.contains(r#"<span class="mi">s</span>"#),
        "{kept}"
    );
}

// --- 6. MathJax 3 CHTML glyphs in classes --------------------------------------------------------------------------------

#[test]
fn mathjax3_glyphs_are_read_from_their_class() {
    let body = concat!(
        r#"<p>PM<mjx-container class="MathJax" jax="CHTML"><mjx-math class="MJX-TEX"><mjx-msub><mjx-mi class="mjx-n"></mjx-mi>"#,
        r#"<mjx-script><mjx-texatom><mjx-mn class="mjx-n"><mjx-c class="mjx-c32"></mjx-c><mjx-c class="mjx-c2E"></mjx-c><mjx-c class="mjx-c35"></mjx-c></mjx-mn></mjx-texatom></mjx-script>"#,
        r#"</mjx-msub></mjx-math></mjx-container> and <mjx-container class="MathJax" jax="CHTML"><mjx-math><mjx-mi class="mjx-i"><mjx-c class="mjx-c1D465 TEX-I"></mjx-c></mjx-mi>"#,
        r#"<mjx-mo><mjx-c class="mjx-c3D"></mjx-c></mjx-mo><mjx-mn><mjx-c class="mjx-c32"></mjx-c></mjx-mn></mjx-math></mjx-container>.</p>"#
    );
    let got = latexes(&page(body, true));
    assert_eq!(got.len(), 2);
    assert!(got[0].ends_with("_{2.5}"), "{got:?}");
    assert_eq!(got[1], "x = 2");
}

#[test]
fn a_mathjax3_containers_tex_label_comes_first() {
    let body = r#"<p><mjx-container jax="CHTML" role="math" aria-label="\frac{T}{2}" class="MathJax"><mjx-math><mjx-mi><mjx-c class="mjx-c1D447"></mjx-c></mjx-mi></mjx-math></mjx-container> and <mjx-container jax="CHTML" aria-label="T greater than R" class="MathJax"><mjx-math><mjx-mi><mjx-c class="mjx-c1D447"></mjx-c></mjx-mi><mjx-mo><mjx-c class="mjx-c3E"></mjx-c></mjx-mo><mjx-mi><mjx-c class="mjx-c1D445"></mjx-c></mjx-mi></mjx-math></mjx-container></p>"#;
    assert_eq!(latexes(&page(body, true)), vec![r"\frac{T}{2}", "T > R"]);
}

/// An `mjx-c` with no text and no code point leaves a fraction's slot empty: no rebuild, never `\frac{}{}`.
#[test]
fn a_mathjax3_rebuild_with_an_empty_slot_is_none() {
    let body = r#"<p>So <mjx-container class="MathJax" jax="CHTML"><mjx-math><mjx-mfrac><mjx-frac><mjx-num><mjx-mi><mjx-c></mjx-c></mjx-mi></mjx-num><mjx-den><mjx-mi><mjx-c class="mjx-c1D44F"></mjx-c></mjx-mi></mjx-den></mjx-frac></mjx-mfrac></mjx-math></mjx-container>.</p>"#;
    let html = page(body, true);
    assert!(
        latexes(&html).is_empty() && html.contains("<mjx-container"),
        "{html}"
    );
    assert_eq!(
        latexes(&page(body, false)),
        vec![r"\frac{}{}"],
        "the control"
    );
}

// --- 7. MediaWiki ------------------------------------------------------------------------------------------------

#[test]
fn a_mediawiki_wrapper_reads_its_fallback_image() {
    let body = r#"<p>The statistic <span class="mwe-math-element"><img class="mwe-math-fallback-image-inline" src="https://wikimedia.org/api/rest_v1/media/math/render/svg/8c0c" alt="{\displaystyle \chi ^{2}}"></span> compares counts.</p>"#;
    let html = page(body, true);
    assert_eq!(latexes(&html), vec![r"{\displaystyle \chi ^{2}}"], "{html}");
    assert!(
        latexes(&page(body, false)).is_empty(),
        "upstream's fastCheck names no MediaWiki class"
    );
    // the image step turns the image into a `<math>` first: the wrapper reads that, rather than emptying it
    let converted = r#"<p>Over all <span class="mwe-math-element"><math display="inline" data-latex="{\displaystyle n}">{\displaystyle n}</math></span> cells and <math><mi>m</mi></math>.</p>"#;
    assert_eq!(
        latexes(&page(converted, true)),
        vec![r"{\displaystyle n}", "m"]
    );
    assert_eq!(
        latexes(&page(converted, false))[0],
        "",
        "the control empties it"
    );
    let display = r#"<div><span class="mwe-math-element"><img class="mwe-math-fallback-image-display" src="x.svg" alt="{\displaystyle E=mc^{2}}"></span></div>"#;
    assert!(is_block(&page(display, true), r"{\displaystyle E=mc^{2}}"));
}

// --- 8. `data-tex` ------------------------------------------------------------------------------------------------

#[test]
fn data_tex_is_read_without_its_delimiters() {
    let body = concat!(
        r#"<p>Of <span class="mathjax-formula" data-tex="$\mathbb{N} \times T$"><math><mrow><mi>ℕ</mi><mo>×</mo><mi>T</mi></mrow></math></span>"#,
        r#" with <span class="mathjax-formula" data-tex="$L^2$"><math><msup><mi>L</mi><mn>2</mn></msup></math></span> norms"#,
        r#" and <span data-tex="$p=2$">p=2</span>.</p><div><span data-tex="$$\sum_i x_i$$">x</span></div>"#
    );
    let html = page(body, true);
    assert_eq!(
        latexes(&html),
        vec![r"\mathbb{N} \times T", "L^2", "p=2", r"\sum_i x_i"],
        "{html}"
    );
    assert!(is_block(&html, r"\sum_i x_i"), "{html}");
    let out = fragment(r#"<span class="mathjax-formula" data-tex="$\{G\}_F$"><math><msub><mi>G</mi><mi>F</mi></msub></math></span>"#).unwrap();
    assert_eq!(latexes(&out), vec![r"\{G\}_F"]);
    // a flag says nothing of the formula: Habr's formula images carry `data-tex="inline"` and their TeX in the alt
    let flagged = r#"<p>So <img data-tex="inline" src="f.svg" alt="x^2"> holds.</p>"#;
    assert_eq!(latexes(&page(flagged, true)), vec!["x^2"]);
}

// --- 9. WP-KaTeX, Quill, Confluence -------------------------------------------------------------------------------

#[test]
fn wp_katex_quill_and_confluence_write_their_tex() {
    let body = concat!(
        r#"<p>The ratios <span class="katex-eq" data-katex-display="false">ROE = \frac{NI}{E}</span> split.</p>"#,
        r#"<p><span class="katex-eq" data-katex-display="true">\mathbf{y}_{t}</span></p>"#,
        r#"<span class="wp-katex-eq katex-display" data-display="true"> E = 10^{-4} </span>"#,
        r#"<p>And <span class="ql-formula" data-value="V=\frac{B h}{3}"><span contenteditable="false"><span class="katex"><span class="katex-html"><span class="base"><span class="mord">V</span></span></span></span></span></span>.</p>"#,
        r#"<div><script type="math/tex; mode=display" data-latex-markup="S_{tk} = S^{IB}">//<![CDATA[ \begin{array}{l} S_{tk} \end{array} //]]></script></div>"#
    );
    let html = page(body, true);
    assert_eq!(
        latexes(&html),
        vec![
            r"ROE = \frac{NI}{E}",
            r"\mathbf{y}_{t}",
            "E = 10^{-4}",
            r"V=\frac{B h}{3}",
            "S_{tk} = S^{IB}"
        ],
        "{html}"
    );
    assert!(
        is_block(&html, r"\mathbf{y}_{t}") && is_block(&html, "E = 10^{-4}"),
        "{html}"
    );
    assert!(!is_block(&html, r"ROE = \frac{NI}{E}"), "{html}");
    let cdata = page(
        r#"<p>So <script type="math/tex">//<![CDATA[ x^2 //]]></script>.</p>"#,
        true,
    );
    assert_eq!(latexes(&cdata), vec!["x^2"]);
}

/// Rendered in a browser, a WP-KaTeX span holds KaTeX's output: its annotation is the TeX, not its glyphs' text.
#[test]
fn a_rendered_wp_katex_span_reads_its_annotation() {
    let body = r#"<p>So <span class="katex-eq" data-katex-display="false"><span class="katex"><span class="katex-mathml"><math><semantics><mi>x</mi><annotation encoding="application/x-tex">x_1</annotation></semantics></math></span><span class="katex-html">x1</span></span></span>.</p>"#;
    assert_eq!(latexes(&page(body, true))[0], "x_1");
}

// --- 10. Annotation encodings -----------------------------------------------------------------------------------------

#[test]
fn an_annotation_in_any_tex_encoding_is_tex() {
    for encoding in ["LaTeX", "TeX", "application/x-latex", "text/x-tex"] {
        let body = format!(
            r#"<p>The set <math><semantics><msup><mi>ℝ</mi><mi>n</mi></msup><annotation encoding="{encoding}">\mathbb{{R}}^n</annotation></semantics></math> holds.</p>"#
        );
        assert_eq!(
            latexes(&page(&body, true))[0],
            r"\mathbb{R}^n",
            "{encoding}"
        );
        assert_eq!(
            latexes(&fragment(&body).unwrap())[0],
            r"\mathbb{R}^n",
            "{encoding}"
        );
    }
}

// --- 11. A formula read from nothing is left as it came ------------------------------------------------------------

#[test]
fn the_page_path_leaves_a_formula_it_reads_nothing_from() {
    let body = r#"<p>Then <span class="katex"><span class="katex-html"><span>π</span><span>r2</span></span></span> and <span class="MathJax"><span>x+1</span></span>.</p>"#;
    let html = page(body, true);
    assert!(
        !html.contains("<math") && html.contains("<span>π</span>") && html.contains("x+1"),
        "{html}"
    );
    assert_eq!(
        latexes(&page(body, false)),
        vec!["", ""],
        "upstream empties both"
    );
}

// --- 12. Precedence ------------------------------------------------------------------------------------------------

/// TeX the page wrote beats MathML the page shipped, which beats a rebuild of the rendering.
#[test]
fn written_tex_beats_mathml_which_beats_a_rebuild() {
    // a MathJax 2 frame with assistive MathML and its TeX script: the script
    let script_first = concat!(
        r#"<p><span class="MathJax" id="MathJax-Element-1-Frame"><span class="math"><span class="mi">x</span></span>"#,
        r#"<span class="MJX_Assistive_MathML"><math><msup><mi>x</mi><mn>2</mn></msup></math></span></span>"#,
        r#"<script type="math/tex" id="MathJax-Element-1">x^2</script></p>"#
    );
    assert_eq!(latexes(&page(script_first, true)), vec!["x^2"]);
    // an SVG with assistive MathML and a `data-mml-node` tree: the MathML, converted
    let mathml_first = concat!(
        r#"<p><mjx-container class="MathJax" jax="SVG"><svg><g data-mml-node="math"><g data-mml-node="mi"><use data-c="79"></use></g></g></svg>"#,
        r#"<mjx-assistive-mml><math><msub><mi>x</mi><mn>1</mn></msub></math></mjx-assistive-mml></mjx-container></p>"#
    );
    assert_eq!(latexes(&page(mathml_first, true)), vec!["x_{1}"]);
}

// --- N3. `aria-hidden` formula parts ----------------------------------------------------------------------------

/// MathJax 3 and 4 hide their visual `mjx-math` (`aria-hidden`, class `NCM-N`), which upstream's
/// `[aria-hidden="true"]` row deleted before the rule ran; it is spared, and MathJax 4's TeX on it is read.
#[test]
fn a_hidden_mjx_math_reaches_the_rule() {
    let body = concat!(
        r#"<p>The width <mjx-container class="MathJax" jax="CHTML"><mjx-math data-latex=" W_{T.max} " class="NCM-N" aria-hidden="true">"#,
        r#"<mjx-msub><mjx-mi><mjx-c class="mjx-c1D44A">𝑊</mjx-c></mjx-mi><mjx-script><mjx-mi><mjx-c class="mjx-c1D447">𝑇</mjx-c></mjx-mi></mjx-script></mjx-msub>"#,
        r#"</mjx-math><mjx-speech aria-label="W sub T, math" role="img"></mjx-speech></mjx-container> is derived.</p>"#
    );
    assert_eq!(latexes(&parsed(body, true)), vec!["W_{T.max}"]);
    assert!(
        latexes(&parsed(body, false)).iter().all(|l| l.is_empty()),
        "the control"
    );
}

/// Only a formula's own parts are spared: an `aria-hidden` element of an article that a math attribute names is not.
#[test]
fn only_a_formulas_hidden_parts_are_spared() {
    let doc = Document::from(concat!(
        r#"<body><article data-math="true"><div id="a" aria-hidden="true">menu</div>"#,
        r#"<mjx-container><mjx-math id="b" aria-hidden="true"></mjx-math></mjx-container>"#,
        r#"<span class="katex"><span id="c" class="katex-html" aria-hidden="true"></span></span></article></body>"#
    ));
    let ids = |selector: &str| doc.select(selector).nodes()[0].id;
    let doomed = vec![ids("#a"), ids("#b"), ids("#c")];
    assert_eq!(spare_hidden_formula_parts(&doc, doomed), vec![ids("#a")]);
}

// --- N6. MathJax's interface ---------------------------------------------------------------------------------------

#[test]
fn mathjax_interface_is_removed_where_the_rule_runs() {
    let body = concat!(
        r#"<div id="MathJax_Message">Loading [MathJax]/extensions/TeX/AMSmath.js</div>"#,
        r#"<p>So <math><mi>x</mi></math> holds.</p><div class="MathJax_Menu"><div>Show Math As</div></div>"#
    );
    let html = page(body, true);
    assert!(
        !html.contains("Loading") && !html.contains("Show Math As"),
        "{html}"
    );
    assert_eq!(latexes(&html), vec!["x"]);
    let control = page(body, false);
    assert!(
        control.contains("Loading [MathJax]"),
        "the control: {control}"
    );
    // the message alone, no formula: it goes all the same
    let alone = page(
        r#"<p>Text.</p><div id="MathJax_Message">Typesetting math: 88%</div>"#,
        true,
    );
    assert!(!alone.contains("Typesetting"), "{alone}");
}

// --- end to end ------------------------------------------------------------------------------------------------------

/// A whole page: MathJax 2 frames each with their own script, a MathJax 3 SVG sized in `ex` that the small-image
/// removal no longer takes, and MathJax's status line gone.
#[test]
fn a_page_of_rendered_formulas_reaches_the_text() {
    let body = concat!(
        r#"<p>Since <span class="MathJax_Preview" style="display: none;"></span><span class="MathJax" id="MathJax-Element-1-Frame"><nobr><span class="math"><span class="mi">f</span></span></nobr></span>"#,
        r#"<script type="math/tex" id="MathJax-Element-1">f</script> commutes with <span class="MathJax_Preview" style="display: none;"></span>"#,
        r#"<span class="MathJax" id="MathJax-Element-2-Frame"><nobr><span class="math"><span class="mi">s</span></span></nobr></span><script type="math/tex" id="MathJax-Element-2">s^{0}_0</script>, it holds.</p>"#,
        r#"<p>A moment <mjx-container class="MathJax" jax="SVG"><svg alt="M_{0}" width="3.108ex" height="1.92ex" viewBox="0 -683 1373.6 848.6" role="img"><g data-mml-node="math"><g data-mml-node="mi"><use data-c="1D440"></use></g></g></svg></mjx-container> acts.</p>"#,
        r#"<div id="MathJax_Message">Typesetting math: 88%</div>"#
    );
    let html = parsed(body, true);
    assert_eq!(latexes(&html), vec!["f", "s^{0}_0", "M_{0}"], "{html}");
    assert!(!html.contains("Typesetting"), "{html}");
    let control = parsed(body, false);
    assert!(latexes(&control).len() < 3, "the control: {control}");
}

/// A wrapper writing its formula's TeX (`data-latex`) around KaTeX's HTML-only rendering keeps that TeX as its
/// `<math>`'s content: a heading flattened to its text reads the TeX, not the rebuild's glyphs.
#[test]
fn written_tex_keeps_the_rebuild_out_of_the_formula() {
    let body = format!(
        r#"<h3>Integral: <span class="katex-container" data-latex="\int \sin x\,dx">{}</span></h3>"#,
        katex_fraction(true)
    );
    let html = page(&body, true);
    assert_eq!(latexes(&html), vec![r"\int \sin x\,dx"]);
    assert!(!html.contains("<mfrac>"), "{html}");
}
