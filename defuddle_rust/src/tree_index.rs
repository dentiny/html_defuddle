//! One walk of a subtree that answers, for every element below its root, what the passes otherwise
//! learn by walking that element's own subtree or climbing its ancestors.
//!
//! defuddle asks the same questions of nested elements -- a wrapper, the wrapper inside it, the
//! article inside that -- and each question asked alone reads the element's whole subtree:
//! `textContent`, a `querySelector` for a paragraph or a script, its anchors' text, `closest()`.
//! Asked of every element in turn, that reads each node once per ancestor. One walk answers them:
//!
//! * An element's `textContent` is one contiguous slice of the root's -- the text nodes below it,
//!   in document order. The index keeps that text once, with the running word, CJK, comma and
//!   UTF-16 counts where each element opens and closes, so each measure of an element's text is a
//!   difference of two of them.
//! * The caller classifies each element once, into bits. How many elements below an element carry
//!   a bit is a difference of prefix sums over walk order, in which an element's descendants are
//!   exactly the elements after it up to where it closes; whether it or an ancestor carries one is
//!   handed down the walk.
//!
//! The index describes the tree as it was walked, and every pass reading one either changes
//! nothing while it reads or only removes what it is visiting, which changes the text of no
//! element it has still to visit: a removal changes only its ancestors', and they come first.

use std::cell::OnceCell;

use dom_query::{LocalName, NodeData, NodeId, NodeRef};

use crate::dom::{in_word_after, is_cjk, NodeMap};

/// The text read so far, measured as [`crate::dom::count_words`] and JavaScript's `length` read
/// it over the whole text from its start.
#[derive(Debug, Clone, Copy, Default)]
struct Run {
    offset: usize,
    /// Characters that start a word.
    word_starts: usize,
    cjk: usize,
    commas: usize,
    utf16: usize,
}

impl Run {
    /// Read `text`: [`count_words`]'s loop, the commas, and the UTF-16 units.
    ///
    /// ASCII is never CJK and is a word character exactly above U+0020, so eight ASCII bytes are
    /// read at once as the bytes of a `u64`: each byte's high bit marks whether it is a word
    /// character (adding 0x5F to a byte below 0x80 carries into its high bit exactly from 0x21 up,
    /// and into no other byte), a word starts at each marked byte whose predecessor is unmarked,
    /// and a comma is a byte that XOR 0x2C clears. Anything else is read a character at a time.
    ///
    /// [`count_words`]: crate::dom::count_words
    fn read(&mut self, text: &str, in_word: &mut bool) {
        const HIGH: u64 = 0x8080_8080_8080_8080;
        const LOW: u64 = 0x7f7f_7f7f_7f7f_7f7f;
        let bytes = text.as_bytes();
        let mut at = 0;
        while at < bytes.len() {
            if let Some(chunk) = bytes.get(at..at + 8) {
                let x = u64::from_le_bytes(chunk.try_into().expect("eight bytes"));
                if x & HIGH == 0 {
                    let word = (x + 0x5f5f_5f5f_5f5f_5f5f) & HIGH;
                    let before = (word << 8) | if *in_word { 0x80 } else { 0 };
                    self.word_starts += (word & !before).count_ones() as usize;
                    *in_word = word >> 63 != 0;
                    let z = x ^ 0x2c2c_2c2c_2c2c_2c2c;
                    let nonzero = ((z & LOW) + LOW) & HIGH;
                    self.commas += (HIGH & !nonzero).count_ones() as usize;
                    self.utf16 += 8;
                    at += 8;
                    continue;
                }
            }
            let b = bytes[at];
            if b < 0x80 {
                let word = b > 32;
                self.word_starts += usize::from(word && !*in_word);
                *in_word = word;
                self.commas += usize::from(b == b',');
                self.utf16 += 1;
                at += 1;
                continue;
            }
            let ch = text[at..].chars().next().expect("a character starts here");
            if is_cjk(ch as u32) {
                self.cjk += 1;
            } else if !*in_word {
                self.word_starts += 1;
            }
            *in_word = in_word_after(ch);
            self.utf16 += ch.len_utf16();
            at += ch.len_utf8();
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct Span {
    /// The place after the element's last descendant.
    end: u32,
    /// The nearest element above it within the root, `NONE` for one directly below the root.
    parent: u32,
    /// Whether that element is its parent node, rather than reached through a non-element one.
    direct: bool,
    open: Run,
    close: Run,
}

const NONE: u32 = u32::MAX;

/// See the module documentation. Places number the elements below the root in document order.
pub(crate) struct TreeIndex<'a> {
    text: String,
    nodes: Vec<NodeRef<'a>>,
    names: Vec<LocalName>,
    spans: Vec<Span>,
    bits: Vec<u32>,
    /// An element's bits or'ed with every element's above it.
    inherited: Vec<u32>,
    /// Per counted bit: how many elements before each place carry it, one entry past the end.
    counted: Vec<(u32, Vec<u32>)>,
    /// Per summed bit: the UTF-16 length of the text of the elements before each place carrying
    /// it, one entry past the end.
    summed: Vec<(u32, Vec<usize>)>,
    /// Per listed bit: the places of the elements carrying it, in order.
    listed: Vec<(u32, Vec<u32>)>,
    place: OnceCell<NodeMap<u32>>,
}

impl<'a> TreeIndex<'a> {
    /// Index every element below `root` -- not `root` itself -- as the tree stands.
    ///
    /// `classify(element, local name)` gives an element's bits. Each bit in `counted` can be
    /// counted below an element ([`Self::count_below`]), and each in `summed` has the text of the
    /// elements carrying it summed below one ([`Self::utf16_below`]).
    pub(crate) fn new(
        root: &NodeRef<'a>,
        mut classify: impl FnMut(&NodeRef<'a>, &str) -> u32,
        counted: u32,
        summed: u32,
    ) -> Self {
        let mut index = Self {
            text: String::new(),
            nodes: Vec::new(),
            names: Vec::new(),
            spans: Vec::new(),
            bits: Vec::new(),
            inherited: Vec::new(),
            counted: Vec::new(),
            summed: Vec::new(),
            listed: Vec::new(),
            place: OnceCell::new(),
        };
        let mut run = Run::default();
        let mut in_word = false;
        let tree = root.tree;
        // Every open node with children, element or not -- `textContent` reads text through any
        // node -- with the sibling the walk resumes at and its place, `NONE` for a non-element.
        let mut open: Vec<(Option<NodeId>, u32)> = Vec::new();
        let mut next = root.first_child().map(|n| n.id);
        loop {
            let Some(id) = next else {
                let Some((sibling, k)) = open.pop() else {
                    break;
                };
                index.close(k, &run);
                next = sibling;
                continue;
            };
            // One look at the node: its text or name, and both links.
            let (name, first_child, next_sibling) =
                tree.query_node_or(&id, (None, None, None), |tn| {
                    let name = match &tn.data {
                        NodeData::Text { contents } => {
                            index.text.push_str(contents);
                            run.read(contents, &mut in_word);
                            None
                        }
                        NodeData::Element(element) => Some(element.name.local.clone()),
                        _ => None,
                    };
                    (name, tn.first_child, tn.next_sibling)
                });
            run.offset = index.text.len();
            let k = match name {
                Some(name) => {
                    let node = NodeRef { id, tree };
                    let k = index.nodes.len() as u32;
                    let parent = open
                        .iter()
                        .rev()
                        .find(|(_, p)| *p != NONE)
                        .map_or(NONE, |(_, p)| *p);
                    let direct = open.last().is_none_or(|(_, p)| *p != NONE);
                    let bits = classify(&node, &name);
                    let above = if parent == NONE {
                        0
                    } else {
                        index.inherited[parent as usize]
                    };
                    index.nodes.push(node);
                    index.names.push(name);
                    index.spans.push(Span {
                        end: NONE,
                        parent,
                        direct,
                        open: run,
                        close: run,
                    });
                    index.bits.push(bits);
                    index.inherited.push(bits | above);
                    k
                }
                None => NONE,
            };
            match first_child {
                Some(child) => {
                    open.push((next_sibling, k));
                    next = Some(child);
                }
                None => {
                    index.close(k, &run);
                    next = next_sibling;
                }
            }
        }
        for bit in (0..32).map(|b| 1u32 << b).filter(|b| counted & b != 0) {
            let mut sums = Vec::with_capacity(index.nodes.len() + 1);
            let mut sum = 0u32;
            sums.push(sum);
            for bits in &index.bits {
                sum += u32::from(bits & bit != 0);
                sums.push(sum);
            }
            index.counted.push((bit, sums));
        }
        for bit in (0..32).map(|b| 1u32 << b).filter(|b| summed & b != 0) {
            let mut sums = Vec::with_capacity(index.nodes.len() + 1);
            let mut sum = 0usize;
            sums.push(sum);
            for (bits, span) in index.bits.iter().zip(&index.spans) {
                if bits & bit != 0 {
                    sum += span.close.utf16 - span.open.utf16;
                }
                sums.push(sum);
            }
            index.summed.push((bit, sums));
        }
        index
    }

    /// Keep, for each bit in `listed`, the places of the elements carrying it, so that those below
    /// an element are read off in order ([`Self::places_below`]).
    pub(crate) fn with_lists(mut self, listed: u32) -> Self {
        for bit in (0..32).map(|b| 1u32 << b).filter(|b| listed & b != 0) {
            let places = (0..self.bits.len() as u32)
                .filter(|&k| self.bits[k as usize] & bit != 0)
                .collect();
            self.listed.push((bit, places));
        }
        self
    }

    /// The places, in order, of the elements carrying `bit`, which must be a listed bit.
    pub(crate) fn places(&self, bit: u32) -> &[u32] {
        let (_, places) = self
            .listed
            .iter()
            .find(|(b, _)| *b == bit)
            .expect("a listed bit");
        places
    }

    /// The places, in order, of the elements below element `k` carrying `bit`, a listed bit.
    pub(crate) fn places_below(&self, k: usize, bit: u32) -> &[u32] {
        let places = self.places(bit);
        let end = self.end(k);
        let from = places.partition_point(|&p| p as usize <= k);
        let to = places.partition_point(|&p| (p as usize) < end);
        &places[from..to]
    }

    /// Element `k` closes, if it is one: everything walked since it opened lies below it.
    fn close(&mut self, k: u32, run: &Run) {
        if k == NONE {
            return;
        }
        let end = self.nodes.len() as u32;
        let span = &mut self.spans[k as usize];
        span.end = end;
        span.close = *run;
    }

    /// How many elements are below the root.
    pub(crate) fn len(&self) -> usize {
        self.nodes.len()
    }

    pub(crate) fn node(&self, k: usize) -> NodeRef<'a> {
        self.nodes[k]
    }

    /// The element's local name.
    pub(crate) fn name(&self, k: usize) -> &str {
        &self.names[k]
    }

    pub(crate) fn bits(&self, k: usize) -> u32 {
        self.bits[k]
    }

    /// The element's `textContent`.
    pub(crate) fn text(&self, k: usize) -> &str {
        let span = &self.spans[k];
        &self.text[span.open.offset..span.close.offset]
    }

    /// `count_words(text(k))`.
    pub(crate) fn words(&self, k: usize) -> usize {
        let span = &self.spans[k];
        let (open, close) = (&span.open, &span.close);
        // Read alone, the text starts outside any word; read within the whole text, its first
        // character may continue one, and was then not counted as starting it.
        let continued = self.text[..open.offset]
            .chars()
            .next_back()
            .is_some_and(in_word_after)
            && self.text[open.offset..close.offset]
                .chars()
                .next()
                .is_some_and(in_word_after);
        (close.cjk - open.cjk) + (close.word_starts - open.word_starts) + usize::from(continued)
    }

    /// The commas in `text(k)`.
    pub(crate) fn commas(&self, k: usize) -> usize {
        let span = &self.spans[k];
        span.close.commas - span.open.commas
    }

    /// `text(k)`'s length in UTF-16 code units.
    pub(crate) fn utf16(&self, k: usize) -> usize {
        let span = &self.spans[k];
        span.close.utf16 - span.open.utf16
    }

    /// The place after element `k`'s last descendant.
    pub(crate) fn end(&self, k: usize) -> usize {
        self.spans[k].end as usize
    }

    /// How many elements below element `k` carry `bit`, which must be one of the counted bits.
    pub(crate) fn count_below(&self, k: usize, bit: u32) -> usize {
        let (_, sums) = self
            .counted
            .iter()
            .find(|(b, _)| *b == bit)
            .expect("a counted bit");
        (sums[self.end(k)] - sums[k + 1]) as usize
    }

    /// The UTF-16 length of the text of each element below element `k` carrying `bit`, summed;
    /// `bit` must be one of the summed bits.
    pub(crate) fn utf16_below(&self, k: usize, bit: u32) -> usize {
        let (_, sums) = self
            .summed
            .iter()
            .find(|(b, _)| *b == bit)
            .expect("a summed bit");
        sums[self.end(k)] - sums[k + 1]
    }

    /// Whether element `k` or an element above it within the root carries `bit`.
    pub(crate) fn here_or_above(&self, k: usize, bit: u32) -> bool {
        self.inherited[k] & bit != 0
    }

    /// The nearest element above element `k`, within the root.
    #[cfg(test)]
    pub(crate) fn parent(&self, k: usize) -> Option<usize> {
        let parent = self.spans[k].parent;
        (parent != NONE).then_some(parent as usize)
    }

    /// Element `k`'s element children, in order: `element_children()`.
    ///
    /// Each element after `k` up to where `k` closes, stepping over each one's subtree, has `k` as
    /// its nearest element above; a child is one whose parent node it is, rather than an element
    /// below a non-element child of `k`.
    pub(crate) fn children(&self, k: usize) -> impl Iterator<Item = usize> + '_ {
        let end = self.end(k);
        let mut at = k + 1;
        std::iter::from_fn(move || {
            while at < end {
                let child = at;
                debug_assert_eq!(self.spans[child].parent as usize, k);
                at = self.end(child);
                if self.spans[child].direct {
                    return Some(child);
                }
            }
            None
        })
    }

    /// Whether element `a` contains element `b`, as `Node.contains` -- true for itself.
    pub(crate) fn contains(&self, a: usize, b: usize) -> bool {
        a <= b && b < self.end(a)
    }

    /// The place of `node`, if it is an element the walk reached.
    pub(crate) fn place_of(&self, node: &NodeRef<'_>) -> Option<usize> {
        self.place
            .get_or_init(|| {
                self.nodes
                    .iter()
                    .enumerate()
                    .map(|(k, n)| (n.id, k as u32))
                    .collect()
            })
            .get(&node.id)
            .map(|&k| k as usize)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dom::{closest_match, compile, contains, count_words};
    use dom_query::{Document, Matcher, Selection};

    const P: u32 = 1;
    const A: u32 = 2;
    const SCRIPT: u32 = 4;
    const SKIP: u32 = 8;

    fn pages() -> Vec<String> {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/fixtures/defuddle");
        let mut paths: Vec<_> = std::fs::read_dir(dir)
            .expect("the upstream fixtures")
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "html"))
            .collect();
        paths.sort();
        let mut pages = vec![
            "<body><div id=host><span>abc</span>def<b> \u{3042}g,h</b></div><nav><p>in, nav</p></nav></body>".to_string(),
            "<body><div>a<b>\u{3042}b</b>c<i>\u{4e00}</i>d</div><div>e\u{1}<u>f</u>\u{1f642}<s>g</s></div></body>".to_string(),
        ];
        pages.extend(
            paths
                .iter()
                .map(|p| std::fs::read_to_string(p).unwrap_or_default()),
        );
        pages
    }

    /// `Run::read`, a character at a time, as `count_words` reads.
    fn read_reference(run: &mut Run, text: &str, in_word: &mut bool) {
        for ch in text.chars() {
            let c = ch as u32;
            if is_cjk(c) {
                run.cjk += 1;
            } else if c > 32 && !*in_word {
                run.word_starts += 1;
            }
            *in_word = in_word_after(ch);
            if ch == ',' {
                run.commas += 1;
            }
            run.utf16 += ch.len_utf16();
        }
    }

    /// Eight bytes at a time counts as one character at a time: on random text of every byte
    /// that matters -- each control, space, comma, word byte and DEL, and multi-byte, CJK and
    /// astral characters -- read in pieces that split the eight-byte chunks anywhere.
    #[test]
    fn reading_eight_bytes_at_a_time_counts_as_one_character_at_a_time() {
        let pieces: Vec<String> = (0u8..128)
            .map(|b| (b as char).to_string())
            .chain(
                [
                    "\u{a0}",
                    "\u{e9}",
                    "\u{3042}",
                    "\u{4e00}",
                    "\u{ac00}",
                    "\u{1f642}",
                    "\u{2028}",
                    ",,",
                    "  ",
                    "ab",
                ]
                .map(String::from),
            )
            .collect();
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut rand = move |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % n as u64) as usize
        };
        for _ in 0..20_000 {
            let parts: Vec<String> = (0..rand(6) + 1)
                .map(|_| {
                    (0..rand(40))
                        .map(|_| pieces[rand(pieces.len())].as_str())
                        .collect()
                })
                .collect();
            let (mut fast, mut slow) = (Run::default(), Run::default());
            let mut fast_in = rand(2) == 1;
            let mut slow_in = fast_in;
            for part in &parts {
                fast.read(part, &mut fast_in);
                read_reference(&mut slow, part, &mut slow_in);
                assert_eq!(fast_in, slow_in, "{parts:?}");
            }
            assert_eq!(
                (fast.word_starts, fast.cjk, fast.commas, fast.utf16),
                (slow.word_starts, slow.cjk, slow.commas, slow.utf16),
                "{parts:?}"
            );
        }
    }

    /// Every answer of the index is the answer asking the element directly gives: text, its
    /// measures, children, parent, containment, counts below and bits here or above, on
    /// defuddle's fixtures and on markup built for the edges -- including a fragment node an edit
    /// put inside an element, whose elements are below it but not its children.
    #[test]
    fn the_index_answers_as_asking_each_element_does() {
        let skip: Matcher = compile("nav, aside, [role=dialog]").expect("compiles");
        let script: Matcher = compile("script, style").expect("compiles");
        let mut elements = 0usize;
        for (n, html) in pages().iter().enumerate() {
            let doc = Document::from(html.as_str());
            if n == 0 {
                let host = doc.select("#host").nodes()[0];
                let fragment = doc.tree.create_node(NodeData::Fragment);
                host.append_child(&fragment);
                let inner = doc.tree.new_element("p");
                inner.append_child(&doc.tree.new_text("frag, text").id);
                doc.tree.get_unchecked(&fragment).append_child(&inner.id);
                host.append_child(&doc.tree.new_text("").id);
            }
            for root in [doc.root()]
                .into_iter()
                .chain(doc.select("body").nodes().iter().copied())
            {
                let index = TreeIndex::new(
                    &root,
                    |node, local| {
                        let mut bits = 0;
                        if local == "p" {
                            bits |= P;
                        }
                        if local == "a" {
                            bits |= A;
                        }
                        if node.is_match(&script) {
                            bits |= SCRIPT;
                        }
                        if node.is_match(&skip) {
                            bits |= SKIP;
                        }
                        bits
                    },
                    P | SCRIPT,
                    A,
                );
                let all: Vec<_> = root.descendants_it().filter(|e| e.is_element()).collect();
                assert_eq!(index.len(), all.len());
                for (k, element) in all.iter().enumerate() {
                    assert_eq!(index.node(k).id, element.id);
                    assert_eq!(index.place_of(element), Some(k));
                    let text = element.text();
                    assert_eq!(index.text(k), &*text, "page {n}");
                    assert_eq!(index.words(k), count_words(&text), "page {n}");
                    assert_eq!(index.commas(k), text.matches(',').count());
                    assert_eq!(index.utf16(k), text.encode_utf16().count());
                    let below = |m: &Matcher| Selection::from(*element).select_matcher(m).length();
                    assert_eq!(index.count_below(k, P), below(&compile("p").unwrap()));
                    assert_eq!(index.count_below(k, SCRIPT), below(&script));
                    let anchors: usize = Selection::from(*element)
                        .select_matcher(&compile("a").unwrap())
                        .nodes()
                        .iter()
                        .map(|a| a.text().encode_utf16().count())
                        .sum();
                    assert_eq!(index.utf16_below(k, A), anchors);
                    let closest = closest_match(element, &skip);
                    let within = closest.is_some_and(|c| c.id != root.id && contains(&root, &c));
                    assert_eq!(index.here_or_above(k, SKIP), within, "page {n}");
                    let children: Vec<_> = index.children(k).map(|c| index.node(c).id).collect();
                    let expected: Vec<_> =
                        element.element_children().iter().map(|c| c.id).collect();
                    assert_eq!(children, expected, "page {n}");
                    let parent = element
                        .ancestors_it(None)
                        .find(|a| a.is_element())
                        .filter(|a| a.id != root.id);
                    assert_eq!(
                        index.parent(k).map(|p| index.node(p).id),
                        parent.map(|p| p.id)
                    );
                    for other in all.iter().step_by(1 + all.len() / 30) {
                        let o = index.place_of(other).expect("walked");
                        assert_eq!(index.contains(o, k), contains(other, element));
                    }
                }
                elements += all.len();
            }
        }
        assert!(elements > 35_000, "{elements}");
    }
}

#[cfg(test)]
mod bench {
    use super::*;
    use dom_query::Document;

    /// `cargo test --release --lib tree_index::bench -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn build_cost() {
        let fixtures = concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/fixtures/defuddle");
        let dir = std::env::var("BENCH_PAGES").unwrap_or_else(|_| fixtures.to_string());
        let mut paths: Vec<_> = std::fs::read_dir(dir)
            .unwrap()
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "html"))
            .collect();
        paths.sort();
        let docs: Vec<Document> = paths
            .iter()
            .map(|p| Document::from(std::fs::read_to_string(p).unwrap_or_default().as_str()))
            .collect();
        let rounds = 20;
        let (mut elements, mut text_bytes) = (0usize, 0usize);
        let t0 = std::time::Instant::now();
        for _ in 0..rounds {
            for doc in &docs {
                let index = TreeIndex::new(&doc.root(), |_, local| u32::from(local == "p"), 1, 0);
                elements += index.len();
                text_bytes += index.text.len();
            }
        }
        let build = t0.elapsed();
        let t1 = std::time::Instant::now();
        let mut walked = 0usize;
        for _ in 0..rounds {
            for doc in &docs {
                walked += doc
                    .root()
                    .descendants_it()
                    .filter(|n| n.is_element())
                    .count();
            }
        }
        let walk = t1.elapsed();
        let t2 = std::time::Instant::now();
        let mut text_len = 0usize;
        for _ in 0..rounds {
            for doc in &docs {
                text_len += doc.root().text().len();
            }
        }
        let text = t2.elapsed();
        println!(
            "build {:.1} ns/element ({:.2} ns/text byte); bare walk {:.1} ns/element; root text() {:.2} ns/byte; {} elements {} text bytes per round",
            build.as_nanos() as f64 / elements as f64,
            build.as_nanos() as f64 / text_bytes as f64,
            walk.as_nanos() as f64 / walked as f64,
            text.as_nanos() as f64 / text_len as f64,
            elements / rounds,
            text_bytes / rounds
        );
    }
}
