//! The record of the module optimizer (`ModuleSteps`): how the pipeline
//! that `Compile::optimize` runs, with `fold_fresh_aggregates` before it,
//! changed the module, from the text of the module before it to the text of
//! the module after it, as `ModuleWriter` writes them. It is meant for an
//! external checker, which replays it as `ModuleSteps::replay` does.
//!
//! A function is named as the module's text names it, without the `%`. A
//! function's text is its text in the module's text, from its `func` line to
//! its closing `}` line, each line ending in a newline. The record lists a
//! change of a function in one of two forms:
//!
//! - Line edits (`LineEdit`), which turn the function's text before the step
//!   into its text after it.
//! - For the steps of kind `InlineTrivial` and `InlineFull`, the call the
//!   step inlined (`InlineSite`): `rebuild` makes the caller's text after the
//!   step from its text before, the callee's text before and the site. A step
//!   of the inliner whose caller `rebuild` does not make is of kind
//!   `InlineDiff` and lists line edits, with its site.

use std::fmt;

use rustc_hash::{FxHashMap, FxHashSet};
use sonatina_ir::BlockId;

use super::lowering::{MachinePassKind, StepFacts, StepKind};

/// How the module optimizer changed the module: `FoldFresh`, then a pass for
/// each step of the pipeline (`Pipeline::run_recorded`), the passes of a step
/// of function passes one by one, in the order they ran.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModuleSteps {
    pub passes: Vec<ModulePass>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModulePass {
    pub kind: MachinePassKind,
    /// The declarations of the module after the pass, as `ModuleWriter`
    /// writes them (`decls_string`), if the pass changed them.
    pub decls: Option<String>,
    /// The functions the pass added, by name, with their whole text, in the
    /// order of the module; they follow the others in the module's text.
    pub added: Vec<(String, String)>,
    /// The functions the pass dropped, by name.
    pub removed: Vec<String>,
    /// The steps that changed some function, in order. Each lists a function
    /// at most once, in the order of the module, its change relative to its
    /// text after the steps before.
    pub steps: Vec<ModuleStep>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModuleStep {
    pub kind: StepKind,
    pub funcs: Vec<ModuleFuncStep>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModuleFuncStep {
    pub func: String,
    /// The line edits of the change, but for a step of kind `InlineTrivial`
    /// or `InlineFull`, which has none.
    pub edits: Vec<LineEdit>,
    /// For a step of kind `InlineTrivial`, `InlineFull` or `InlineDiff`.
    pub inline: Option<InlineSite>,
    /// What the step relied on, as in the section records; empty for the
    /// steps of the inliner.
    pub facts: StepFacts,
}

/// Lines `start..start + removed` of a text, numbered from 0, replaced by
/// `inserted`, whole lines each ending in a newline. The edits of a change
/// are in order of `start` and do not overlap or touch, and number the lines
/// of the text before all of them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LineEdit {
    pub start: u32,
    pub removed: u32,
    pub inserted: String,
}

/// A call the inliner replaced by its callee, in the caller, the one
/// function of its step. `rebuild` says what each field means.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InlineSite {
    pub callee: String,
    /// The call's block, and its line in the block, from 0.
    pub block: BlockId,
    pub index: u32,
    pub shape: InlineShape,
    /// For `Full`: each block of the callee the step copied, with the block
    /// of its copy, in the callee's order.
    pub blocks: Vec<IdRun>,
    /// Each result of a statement of the callee the step copied, with the
    /// result of its copy.
    pub values: Vec<IdRun>,
    /// For `Full`: the block that holds the rest of the call's block, unless
    /// the callee never returns.
    pub cont: Option<BlockId>,
    /// For `Full` with `cont`: the callee's blocks that end in `return`, in
    /// the order the phi of each result of the call lists them.
    pub returns: Vec<BlockId>,
    /// The text of what each result of the call stands for after the step:
    /// for `Remove` and `Splice` what the callee returns, for `Full` what the
    /// one `return` returns or the phi of the call's result. Empty for
    /// `SpliceTerm` and for `Full` without `cont`.
    pub results: Vec<String>,
}

/// The `len` ids from `callee` and those from `caller`, in step: callee id
/// `callee + i` with caller id `caller + i`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IdRun {
    pub callee: u32,
    pub caller: u32,
    pub len: u32,
}

impl IdRun {
    /// `pairs` as runs, in order.
    pub fn runs(pairs: impl IntoIterator<Item = (u32, u32)>) -> Vec<Self> {
        let mut runs: Vec<Self> = Vec::new();
        for (callee, caller) in pairs {
            match runs.last_mut() {
                Some(run) if run.callee + run.len == callee && run.caller + run.len == caller => {
                    run.len += 1
                }
                _ => runs.push(Self {
                    callee,
                    caller,
                    len: 1,
                }),
            }
        }
        runs
    }

    fn pairs(runs: &[Self]) -> impl Iterator<Item = (u32, u32)> + '_ {
        runs.iter()
            .flat_map(|run| (0..run.len).map(move |i| (run.callee + i, run.caller + i)))
    }
}

/// How the inliner replaced a call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InlineShape {
    /// The call is removed; its results are what the callee's one block
    /// returns, an argument or a constant (`InlineTrivial`).
    Remove,
    /// The call calls what the callee's one block calls and returns instead
    /// (`InlineTrivial`). The record writes its step as `InlineDiff`.
    Rewrite,
    /// The statements of the callee's one block go before the call, which is
    /// removed (`InlineTrivial`).
    Splice,
    /// The callee's one block, which ends without returning, replaces the
    /// call and the rest of its block (`InlineTrivial`).
    SpliceTerm,
    /// The callee's blocks are copied in (`InlineFull`).
    Full,
}

/// A record that does not replay: the pass, by its position and kind, and the
/// function it stopped at.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReplayError {
    pub pass: Option<(usize, MachinePassKind)>,
    pub func: Option<String>,
    pub message: String,
}

impl fmt::Display for ReplayError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.pass {
            Some((at, kind)) => write!(f, "pass {at} ({kind:?})")?,
            None => write!(f, "the module")?,
        }
        if let Some(func) = &self.func {
            write!(f, ", %{func}")?;
        }
        write!(f, ": {}", self.message)
    }
}

impl ModuleSteps {
    /// The text of the module the passes lead to from `before`, the text of
    /// the module before them: each pass's declarations in place of those
    /// before, then each step's change of each function it lists, then the
    /// functions it dropped gone and those it added after the rest.
    pub fn replay(&self, before: &str) -> Result<String, ReplayError> {
        let mut module = ModuleText::parse(before).map_err(|message| ReplayError {
            pass: None,
            func: None,
            message,
        })?;
        for (at, pass) in self.passes.iter().enumerate() {
            module.apply(pass).map_err(|(func, message)| ReplayError {
                pass: Some((at, pass.kind)),
                func,
                message,
            })?;
        }
        Ok(module.write())
    }

    /// Checks that the passes lead from `before` to `after`, the text of the
    /// module after them. An error names the first function whose text
    /// differs and the last pass that changed it.
    pub fn check(&self, before: &str, after: &str) -> Result<(), ReplayError> {
        let replayed = self.replay(before)?;
        if replayed == after {
            return Ok(());
        }
        let module = |text: &str| {
            ModuleText::parse(text).map_err(|message| ReplayError {
                pass: None,
                func: None,
                message,
            })
        };
        let (replayed, after) = (module(&replayed)?, module(after)?);
        let last_pass = |name: &str| {
            self.passes.iter().enumerate().rev().find(|(_, pass)| {
                pass.added.iter().any(|(func, _)| func == name)
                    || pass
                        .steps
                        .iter()
                        .any(|step| step.funcs.iter().any(|func| func.func == name))
            })
        };
        let differs = replayed
            .funcs
            .iter()
            .zip(&after.funcs)
            .find(|((name, text), (other, other_text))| name != other || text != other_text);
        Err(match differs {
            Some(((name, _), _)) => ReplayError {
                pass: last_pass(name).map(|(at, pass)| (at, pass.kind)),
                func: Some(name.clone()),
                message: "the replayed text differs from the text after the optimizer".into(),
            },
            None => ReplayError {
                pass: None,
                func: None,
                message: "the replayed module's declarations or functions differ from those \
                          after the optimizer"
                    .into(),
            },
        })
    }
}

/// A module's text, as `ModuleWriter` writes it, in its parts.
struct ModuleText {
    decls: String,
    /// The `declare` lines, by the function they declare.
    externs: Vec<(String, String)>,
    funcs: Vec<(String, String)>,
    /// The objects, after the functions.
    rest: String,
}

/// The name of the function a `func` or `declare` line declares.
fn func_name(line: &str) -> Result<String, String> {
    line.split_once('%')
        .and_then(|(_, rest)| rest.split_once('('))
        .map(|(name, _)| name.to_string())
        .ok_or_else(|| format!("no function name in `{}`", line.trim_end()))
}

impl ModuleText {
    fn parse(text: &str) -> Result<Self, String> {
        // The declarations end where the declarations of functions, or the
        // functions, begin.
        let start = ["\ndeclare ", "\nfunc "]
            .iter()
            .find_map(|head| text.find(head))
            .ok_or("the module has no function")?;
        let (decls, rest) = text.split_at(start + 1);
        let mut lines = rest.split_inclusive('\n').peekable();
        let mut externs = Vec::new();
        while let Some(line) = lines.next_if(|line| line.starts_with("declare ")) {
            externs.push((func_name(line)?, line.to_string()));
        }
        if !externs.is_empty() {
            lines.next_if_eq(&"\n");
        }
        let mut funcs = Vec::new();
        while let Some(head) = lines.next_if(|line| line.starts_with("func ")) {
            let mut text = head.to_string();
            loop {
                let line = lines
                    .next()
                    .ok_or_else(|| format!("`{}` does not end", head.trim_end()))?;
                text.push_str(line);
                if line == "}\n" {
                    break;
                }
            }
            lines.next_if_eq(&"\n");
            funcs.push((func_name(head)?, text));
        }
        Ok(Self {
            decls: decls.to_string(),
            externs,
            funcs,
            rest: lines.collect(),
        })
    }

    fn write(&self) -> String {
        let mut text = self.decls.clone();
        text.extend(self.externs.iter().map(|(_, line)| line.as_str()));
        if !self.externs.is_empty() && !self.funcs.is_empty() {
            text.push('\n');
        }
        for (_, func) in &self.funcs {
            text.push_str(func);
            text.push('\n');
        }
        text.push_str(&self.rest);
        text
    }

    fn text(&self, name: &str) -> Option<&String> {
        self.funcs
            .iter()
            .find(|(func, _)| func == name)
            .map(|(_, text)| text)
    }

    /// Applies `pass`; an error names the function it stopped at, if any.
    fn apply(&mut self, pass: &ModulePass) -> Result<(), (Option<String>, String)> {
        if let Some(decls) = &pass.decls {
            self.decls.clone_from(decls);
        }
        for step in &pass.steps {
            for func in &step.funcs {
                let fail = |message: String| (Some(func.func.clone()), message);
                let before = self
                    .text(&func.func)
                    .ok_or_else(|| fail("no such function".into()))?;
                let after = match (step.kind, &func.inline) {
                    (StepKind::InlineTrivial | StepKind::InlineFull, Some(site)) => {
                        let callee = self
                            .text(&site.callee)
                            .ok_or_else(|| fail(format!("no callee %{}", site.callee)))?;
                        rebuild(before, callee, site).map_err(fail)?
                    }
                    (StepKind::InlineTrivial | StepKind::InlineFull, None) => {
                        return Err(fail("an inline step without its call".into()));
                    }
                    _ => apply_edits(before, &func.edits).map_err(fail)?,
                };
                let (_, text) = self
                    .funcs
                    .iter_mut()
                    .find(|(name, _)| *name == func.func)
                    .expect("the function was found");
                *text = after;
            }
        }
        for removed in &pass.removed {
            if let Some(at) = self.funcs.iter().position(|(name, _)| name == removed) {
                self.funcs.remove(at);
            } else if let Some(at) = self.externs.iter().position(|(name, _)| name == removed) {
                self.externs.remove(at);
            } else {
                return Err((Some(removed.clone()), "no such function to drop".into()));
            }
        }
        self.funcs.extend(pass.added.iter().cloned());
        Ok(())
    }
}

/// `text` with `edits` applied.
pub fn apply_edits(text: &str, edits: &[LineEdit]) -> Result<String, String> {
    let lines: Vec<&str> = text.split_inclusive('\n').collect();
    let mut out = String::with_capacity(text.len());
    let mut at = 0;
    for edit in edits {
        let (start, end) = (
            edit.start as usize,
            edit.start as usize + edit.removed as usize,
        );
        if start < at || end > lines.len() {
            return Err(format!(
                "edit of lines {start}..{end} out of order or past the {} lines",
                lines.len()
            ));
        }
        out.extend(lines[at..start].iter().copied());
        out.push_str(&edit.inserted);
        at = end;
    }
    out.extend(lines[at..].iter().copied());
    Ok(out)
}

/// The line edits that turn `old` into `new`: the common first and last
/// lines are kept, then the lines that occur once in each and in the same
/// order in both, and so on between those; what is left between is
/// replaced. Deterministic, and touching edits are merged.
pub fn line_edits(old: &str, new: &str) -> Vec<LineEdit> {
    let a: Vec<&str> = old.split_inclusive('\n').collect();
    let b: Vec<&str> = new.split_inclusive('\n').collect();
    let mut edits: Vec<LineEdit> = Vec::new();
    diff_lines(&a, &b, 0, &mut edits);
    edits
}

fn diff_lines(a: &[&str], b: &[&str], offset: usize, edits: &mut Vec<LineEdit>) {
    let prefix = a.iter().zip(b).take_while(|(x, y)| x == y).count();
    let suffix = a[prefix..]
        .iter()
        .rev()
        .zip(b[prefix..].iter().rev())
        .take_while(|(x, y)| x == y)
        .count();
    let (a, b) = (&a[prefix..a.len() - suffix], &b[prefix..b.len() - suffix]);
    let offset = offset + prefix;
    if a.is_empty() && b.is_empty() {
        return;
    }
    // The lines that occur once in each, as (line in `a`, line in `b`), in
    // order of `a`; then the longest run of them in order in `b` too.
    let mut counts: FxHashMap<&str, (u32, u32, usize)> = FxHashMap::default();
    for (j, line) in b.iter().enumerate() {
        let entry = counts.entry(line).or_insert((0, 0, j));
        entry.1 += 1;
    }
    for line in a {
        if let Some(entry) = counts.get_mut(line) {
            entry.0 += 1;
        }
    }
    let pairs: Vec<(usize, usize)> = a
        .iter()
        .enumerate()
        .filter_map(|(i, line)| {
            let &(in_a, in_b, j) = counts.get(line)?;
            (in_a == 1 && in_b == 1).then_some((i, j))
        })
        .collect();
    let anchors = longest_increasing(&pairs);
    if anchors.is_empty() {
        let inserted = b.concat();
        match edits.last_mut() {
            Some(last) if (last.start + last.removed) as usize == offset => {
                last.removed += a.len() as u32;
                last.inserted.push_str(&inserted);
            }
            _ => edits.push(LineEdit {
                start: offset as u32,
                removed: a.len() as u32,
                inserted,
            }),
        }
        return;
    }
    let (mut i0, mut j0) = (0, 0);
    for (i, j) in anchors {
        diff_lines(&a[i0..i], &b[j0..j], offset + i0, edits);
        (i0, j0) = (i + 1, j + 1);
    }
    diff_lines(&a[i0..], &b[j0..], offset + i0, edits);
}

/// The longest subsequence of `pairs`, in order of their first, whose
/// seconds increase; the first such of the patience sort.
fn longest_increasing(pairs: &[(usize, usize)]) -> Vec<(usize, usize)> {
    // `tails[k]` is the pair ending the best run of length `k + 1` so far.
    let mut tails: Vec<usize> = Vec::new();
    let mut prev = vec![usize::MAX; pairs.len()];
    for (at, &(_, j)) in pairs.iter().enumerate() {
        let k = tails.partition_point(|&t| pairs[t].1 < j);
        if k > 0 {
            prev[at] = tails[k - 1];
        }
        if k == tails.len() {
            tails.push(at);
        } else {
            tails[k] = at;
        }
    }
    let mut run = Vec::with_capacity(tails.len());
    let mut at = tails.last().copied().unwrap_or(usize::MAX);
    while at != usize::MAX {
        run.push(pairs[at]);
        at = prev[at];
    }
    run.reverse();
    run
}

/// A function's text in its parts: its first line and each block, by id,
/// with its lines without their indentation and newline.
struct FuncText {
    head: String,
    blocks: Vec<(u32, Vec<String>)>,
}

impl FuncText {
    fn parse(text: &str) -> Result<Self, String> {
        let mut lines = text.split_inclusive('\n');
        let head = lines.next().ok_or("an empty function")?.to_string();
        let mut blocks: Vec<(u32, Vec<String>)> = Vec::new();
        for line in lines {
            if let Some(id) = line
                .strip_prefix("    block")
                .and_then(|rest| rest.strip_suffix(":\n"))
            {
                let id = id.parse().map_err(|_| format!("bad block line `{line}`"))?;
                blocks.push((id, Vec::new()));
            } else if let Some(inst) = line.strip_prefix("        ") {
                let (_, insts) = blocks.last_mut().ok_or("a statement outside a block")?;
                insts.push(inst.trim_end_matches('\n').to_string());
            } else if line != "\n" && line != "}\n" {
                return Err(format!("unexpected line `{}`", line.trim_end()));
            }
        }
        Ok(Self { head, blocks })
    }

    fn write(&self) -> String {
        let mut text = self.head.clone();
        for (at, (id, lines)) in self.blocks.iter().enumerate() {
            if at > 0 {
                text.push('\n');
            }
            text.push_str(&format!("    block{id}:\n"));
            for line in lines {
                text.push_str("        ");
                text.push_str(line);
                text.push('\n');
            }
        }
        text.push_str("}\n");
        text
    }

    fn block(&self, id: u32) -> Result<usize, String> {
        self.blocks
            .iter()
            .position(|&(block, _)| block == id)
            .ok_or_else(|| format!("no block{id}"))
    }

    /// The parameters, by value id.
    fn params(&self) -> Vec<u32> {
        let params = self.head.split_once('(').map_or("", |(_, params)| params);
        refs(params, Ref::Value).map(|(_, _, id)| id).collect()
    }

    /// Each use of a value of `subst` replaced by its text, in every line.
    fn substitute(&mut self, subst: &FxHashMap<u32, String>) {
        if subst.is_empty() {
            return;
        }
        for (_, lines) in &mut self.blocks {
            for line in lines {
                *line = map_refs(
                    line,
                    |id| Some(subst.get(&id).cloned().unwrap_or_else(|| format!("v{id}"))),
                    |id| Some(format!("block{id}")),
                )
                .expect("every reference maps");
            }
        }
    }

    /// The blocks the last line of block `at` may go to, in order, once each.
    fn succs(&self, at: usize) -> Vec<u32> {
        let mut succs = Vec::new();
        for (_, _, id) in self.blocks[at]
            .1
            .last()
            .into_iter()
            .flat_map(|line| refs(line, Ref::Block))
        {
            if !succs.contains(&id) {
                succs.push(id);
            }
        }
        succs
    }

    /// In the phis of block `id`: incoming block `from` named `to` instead,
    /// or, without `to`, the incoming values from `from` dropped; then each
    /// phi whose values other than its own result are all one value goes,
    /// its result replaced by that value throughout.
    fn repair_phis(&mut self, id: u32, from: u32, to: Option<u32>) -> Result<(), String> {
        let at = self.block(id)?;
        let mut line = 0;
        while let Some(phi) = self.blocks[at]
            .1
            .get(line)
            .and_then(|text| Phi::parse(text))
        {
            let args: Vec<_> = phi
                .args
                .into_iter()
                .filter_map(|(value, block)| match to {
                    _ if block != from => Some((value, block)),
                    Some(to) => Some((value, to)),
                    None => None,
                })
                .collect();
            self.blocks[at].1[line] = Phi {
                def: phi.def.clone(),
                args,
            }
            .write();
            line += 1;
        }
        // Each phi from the top that is trivial goes.
        let mut line = 0;
        while let Some(phi) = self.blocks[at]
            .1
            .get(line)
            .and_then(|text| Phi::parse(text))
        {
            let own = phi.value();
            let mut others = phi
                .args
                .iter()
                .map(|(value, _)| value)
                .filter(|&v| *v != own);
            match others.next() {
                Some(first) if others.all(|v| v == first) => {
                    let first = first.clone();
                    self.blocks[at].1.remove(line);
                    let id: u32 = own[1..].parse().map_err(|_| "bad phi")?;
                    self.substitute(&FxHashMap::from_iter([(id, first)]));
                }
                _ => line += 1,
            }
        }
        Ok(())
    }
}

/// A `phi` line: what it defines, as `vN.ty`, and each incoming value's text
/// with its block.
struct Phi {
    def: String,
    args: Vec<(String, u32)>,
}

impl Phi {
    fn parse(line: &str) -> Option<Self> {
        let (def, args) = line.split_once(" = phi ")?;
        let args = split_operands(args.strip_suffix(';')?)
            .into_iter()
            .map(|arg| {
                let (value, block) = arg.strip_prefix('(')?.strip_suffix(')')?.rsplit_once(' ')?;
                Some((
                    value.to_string(),
                    block.strip_prefix("block")?.parse().ok()?,
                ))
            })
            .collect::<Option<_>>()?;
        Some(Self {
            def: def.to_string(),
            args,
        })
    }

    fn value(&self) -> String {
        self.def
            .split_once('.')
            .map_or(&*self.def, |(value, _)| value)
            .to_string()
    }

    fn write(&self) -> String {
        let args: Vec<_> = self
            .args
            .iter()
            .map(|(value, block)| format!("({value} block{block})"))
            .collect();
        format!("{} = phi {};", self.def, args.join(" "))
    }
}

/// The operands of a statement, split at the spaces outside brackets.
fn split_operands(text: &str) -> Vec<&str> {
    let mut operands = Vec::new();
    let (mut depth, mut start) = (0i32, 0);
    for (at, c) in text.char_indices() {
        match c {
            '(' | '[' | '{' | '<' => depth += 1,
            ')' | ']' | '}' | '>' => depth -= 1,
            ' ' if depth == 0 => {
                if at > start {
                    operands.push(&text[start..at]);
                }
                start = at + 1;
            }
            _ => {}
        }
    }
    if start < text.len() {
        operands.push(&text[start..]);
    }
    operands
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Ref {
    Value,
    Block,
}

/// The references of `kind` in `line`, as (start, end, id): `v` and digits
/// after a space, a `(` or the start of the line for a value, `block` and
/// digits after a space for a block, followed by neither a letter, a digit
/// nor `_`.
fn refs(line: &str, kind: Ref) -> impl Iterator<Item = (usize, usize, u32)> + '_ {
    let bytes = line.as_bytes();
    let (prefix, before): (&[u8], &[u8]) = match kind {
        Ref::Value => (b"v", b" ("),
        Ref::Block => (b"block", b" "),
    };
    (0..bytes.len()).filter_map(move |start| {
        let ok_before = match start {
            0 => kind == Ref::Value,
            _ => before.contains(&bytes[start - 1]),
        };
        if !ok_before || !bytes[start..].starts_with(prefix) {
            return None;
        }
        let digits = start + prefix.len();
        let end = digits
            + bytes[digits..]
                .iter()
                .take_while(|b| b.is_ascii_digit())
                .count();
        let boundary = bytes
            .get(end)
            .is_none_or(|b| !(b.is_ascii_alphanumeric() || *b == b'_'));
        if end == digits || !boundary {
            return None;
        }
        Some((start, end, line[digits..end].parse().ok()?))
    })
}

/// `line` with each value and block reference replaced by the text `value`
/// and `block` give for its id; an error if one gives none.
fn map_refs(
    line: &str,
    value: impl Fn(u32) -> Option<String>,
    block: impl Fn(u32) -> Option<String>,
) -> Result<String, String> {
    let mut found: Vec<(usize, usize, String)> = Vec::new();
    for (start, end, id) in refs(line, Ref::Value) {
        found.push((
            start,
            end,
            value(id).ok_or_else(|| format!("no copy of v{id}"))?,
        ));
    }
    for (start, end, id) in refs(line, Ref::Block) {
        found.push((
            start,
            end,
            block(id).ok_or_else(|| format!("no copy of block{id}"))?,
        ));
    }
    found.sort_by_key(|&(start, ..)| start);
    let mut out = String::with_capacity(line.len());
    let mut at = 0;
    for (start, end, text) in found {
        out.push_str(&line[at..start]);
        out.push_str(&text);
        at = end;
    }
    out.push_str(&line[at..]);
    Ok(out)
}

/// A `call` line: the call's results, each as its value id and type, and its
/// arguments' texts.
struct Call<'a> {
    results: Vec<(u32, &'a str)>,
    args: Vec<&'a str>,
}

/// The `call` line `line` of the callee `callee`.
fn parse_call<'a>(line: &'a str, callee: &str) -> Result<Call<'a>, String> {
    let (defs, call) = match line.split_once(" = ") {
        Some((defs, call)) => (defs, call),
        None => ("", line),
    };
    let args = call
        .strip_prefix(&format!("call %{callee}"))
        .and_then(|args| args.strip_suffix(';'))
        .filter(|args| args.is_empty() || args.starts_with(' '))
        .ok_or_else(|| format!("`{line}` is not a call of %{callee}"))?;
    let defs = defs
        .strip_prefix('(')
        .and_then(|defs| defs.strip_suffix(')'))
        .map_or_else(|| vec![defs], |defs| defs.split(", ").collect());
    let results = defs
        .into_iter()
        .filter(|def| !def.is_empty())
        .map(|def| {
            let (value, ty) = def.split_once('.').ok_or("a result without a type")?;
            let id = value
                .strip_prefix('v')
                .and_then(|id| id.parse().ok())
                .ok_or("a result that is not a value")?;
            Ok((id, ty))
        })
        .collect::<Result<_, String>>()?;
    Ok(Call {
        results,
        args: split_operands(args),
    })
}

/// The texts a `return` line returns.
fn return_operands(line: &str) -> Option<Vec<String>> {
    let values = line.strip_prefix("return")?.strip_suffix(';')?;
    if values.is_empty() {
        return Some(Vec::new());
    }
    let values = values.strip_prefix(' ')?;
    Some(
        match values.strip_prefix('(').and_then(|v| v.strip_suffix(')')) {
            Some(values) => values.split(", ").map(str::to_string).collect(),
            None => vec![values.to_string()],
        },
    )
}

/// The text of `caller` after the step that inlined `site`, from its text
/// before and the text of the callee before. The call is line `site.index`
/// of block `site.block`, `call %callee a0 .. an;` with results `r0 .. rk`
/// (`rI.tI = call ...` or `(r0.t0, ..) = call ...`). A copied line of the
/// callee is the callee's line with each reference replaced: parameter `I`
/// by the text of `aI`, a value of `site.values` by `v` and its copy's id, a
/// block of `site.blocks` by `block` and its copy's id. Then, by shape:
///
/// - `Remove`: the call's line goes.
/// - `Splice`: the callee has one block, which ends in `return`; its other
///   lines, copied, go before the call's line, which goes.
/// - `SpliceTerm`: the callee has one block; its lines, copied, replace the
///   call's line and the lines after it.
/// - `Full`, with C the block `site.cont`, or a block of no other id if
///   none: the call's block keeps the lines before the call and then
///   `jump blockE;`, E the copy of the callee's first block. After it come
///   the copies of the blocks of `site.blocks`, in that order, each with the
///   lines of its block copied, but `return ...;`, which becomes
///   `jump blockC;`; then C, with the lines after the call. If `site.returns`
///   lists more than one block, C begins with a phi for each result of the
///   call, last result first: `rI'.tI = phi (xI1 blockR1') (xI2 blockR2')
///   ..;`, `rI'` the text of `site.results[I]`, `RJ` the blocks of
///   `site.returns` and `xIJ` operand `I` of `RJ`'s `return`, copied. In
///   each block S the call's block's last line may go to, in order, once
///   each: the phis' incoming block, the call's block, is C, and S's phis
///   are simplified. Without `site.cont`, every block that C reaches and the
///   call's block (now going to E) does not, from the first, C included, is
///   dropped: for each, in the order found from C (the blocks each one's
///   last line goes to, in order), the phis of each block it may go to that
///   stays lose their incoming value from it, and are simplified.
///
/// Last, but for `SpliceTerm` and `Full` without `site.cont`, each use of
/// `rI` is replaced by the text of `site.results[I]`. To simplify a block's
/// phis: from the first, a phi whose incoming values other than its own
/// result are all one value goes, and each use of its result is replaced by
/// that value. A value reference is `v` and digits after a space, a `(` or
/// the start of the line; a block reference is `block` and digits after a
/// space; either followed by neither a letter, a digit nor `_`.
pub fn rebuild(caller: &str, callee: &str, site: &InlineSite) -> Result<String, String> {
    let mut f = FuncText::parse(caller)?;
    let g = FuncText::parse(callee)?;
    let at = f.block(site.block.0)?;
    let index = site.index as usize;
    let call = f.blocks[at]
        .1
        .get(index)
        .ok_or_else(|| format!("no line {index} in block{}", site.block.0))?
        .clone();
    let Call { results, args } = parse_call(&call, &site.callee)?;
    let params = g.params();
    if params.len() != args.len() {
        return Err("the call's arguments are not the callee's parameters".into());
    }
    let values: FxHashMap<u32, u32> = IdRun::pairs(&site.values).collect();
    let blocks: FxHashMap<u32, u32> = IdRun::pairs(&site.blocks).collect();
    let copy = |line: &str| {
        map_refs(
            line,
            |id| {
                params
                    .iter()
                    .position(|&param| param == id)
                    .map(|i| args[i].to_string())
                    .or_else(|| values.get(&id).map(|copy| format!("v{copy}")))
            },
            |id| blocks.get(&id).map(|copy| format!("block{copy}")),
        )
    };
    let one_block = || match &g.blocks[..] {
        [(_, lines)] => Ok(lines),
        _ => Err("the callee has more than one block".to_string()),
    };
    let mut aliases = true;
    match site.shape {
        InlineShape::Remove => {
            f.blocks[at].1.remove(index);
        }
        InlineShape::Splice => {
            let (last, body) = one_block()?.split_last().ok_or("an empty callee")?;
            return_operands(last).ok_or("the callee does not return")?;
            let body = body
                .iter()
                .map(|line| copy(line))
                .collect::<Result<Vec<_>, _>>()?;
            f.blocks[at].1.splice(index..=index, body);
        }
        InlineShape::SpliceTerm => {
            let body = one_block()?
                .iter()
                .map(|line| copy(line))
                .collect::<Result<Vec<_>, _>>()?;
            f.blocks[at].1.truncate(index);
            f.blocks[at].1.extend(body);
            aliases = false;
        }
        InlineShape::Full => {
            let (entry, _) = g.blocks.first().ok_or("an empty callee")?;
            let entry = blocks
                .get(entry)
                .ok_or("the callee's entry is not copied")?;
            let call_block = site.block.0;
            let cont = site.cont.map_or(u32::MAX, |cont| cont.0);
            let post = f.blocks[at].1.split_off(index + 1);
            f.blocks[at].1.pop();
            f.blocks[at].1.push(format!("jump block{entry};"));
            let mut copies = Vec::new();
            for (block, new) in IdRun::pairs(&site.blocks) {
                let lines = &g.blocks[g.block(block)?].1;
                let lines = lines
                    .iter()
                    .map(|line| match return_operands(line) {
                        Some(_) => Ok(format!("jump block{cont};")),
                        None => copy(line),
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                copies.push((new, lines));
            }
            let mut cont_lines = Vec::new();
            if site.returns.len() > 1 {
                if site.results.len() != results.len() {
                    return Err("the results are not the call's".into());
                }
                for (i, (result, (_, ty))) in site.results.iter().zip(&results).enumerate().rev() {
                    let mut args = Vec::new();
                    for block in &site.returns {
                        let operand = g.blocks[g.block(block.0)?]
                            .1
                            .last()
                            .and_then(|line| return_operands(line))
                            .and_then(|mut operands| {
                                (i < operands.len()).then(|| operands.swap_remove(i))
                            })
                            .ok_or("a listed block does not return the result")?;
                        let copied = blocks.get(&block.0).ok_or("a listed block is not copied")?;
                        args.push((copy(&operand)?, *copied));
                    }
                    cont_lines.push(
                        Phi {
                            def: format!("{result}.{ty}"),
                            args,
                        }
                        .write(),
                    );
                }
            }
            cont_lines.extend(post);
            let n = copies.len();
            f.blocks.splice(at + 1..at + 1, copies);
            f.blocks.insert(at + n + 1, (cont, cont_lines));
            let cont_at = at + n + 1;
            for succ in f.succs(cont_at) {
                f.repair_phis(succ, call_block, Some(cont))?;
            }
            if site.cont.is_none() {
                aliases = false;
                // The blocks reachable from the entry.
                let mut reached = FxHashSet::default();
                let mut work = vec![f.blocks[0].0];
                while let Some(block) = work.pop() {
                    if reached.insert(block) {
                        work.extend(f.succs(f.block(block)?));
                    }
                }
                let mut dead = vec![cont];
                let mut next = 0;
                while let Some(&block) = dead.get(next) {
                    next += 1;
                    for succ in f.succs(f.block(block)?) {
                        if !reached.contains(&succ) && !dead.contains(&succ) {
                            dead.push(succ);
                        }
                    }
                }
                for &block in &dead {
                    for succ in f.succs(f.block(block)?) {
                        if reached.contains(&succ) {
                            f.repair_phis(succ, block, None)?;
                        }
                    }
                }
                f.blocks.retain(|(block, _)| !dead.contains(block));
            }
        }
        InlineShape::Rewrite => return Err("a rewritten call has no rebuild".into()),
    }
    if aliases {
        if site.results.len() != results.len() {
            return Err("the results are not the call's".into());
        }
        let subst: FxHashMap<u32, String> = results
            .iter()
            .map(|&(id, _)| id)
            .zip(site.results.iter().cloned())
            .collect();
        f.substitute(&subst);
    }
    Ok(f.write())
}

#[cfg(test)]
mod tests {
    use sonatina_ir::ir_writer::ModuleWriter;
    use sonatina_parser::parse_module;

    use super::*;

    /// The record of no pass leads from the text of a module to itself, and
    /// one that drops a function the module does not have does not replay.
    #[test]
    fn a_record_replays_on_the_text_of_the_module() {
        let parsed = parse_module(
            r#"
target = "evm-ethereum-osaka"

func private %f() {
    block0:
        return;
}

func private %g() {
    block0:
        return;
}
"#,
        )
        .unwrap();
        let text = ModuleWriter::new(&parsed.module).dump_string();
        let none = ModuleSteps { passes: Vec::new() };
        assert_eq!(none.replay(&text), Ok(text.clone()));
        assert_eq!(none.check(&text, &text), Ok(()));
        let drops = ModuleSteps {
            passes: vec![ModulePass {
                kind: MachinePassKind::DeadFuncElim,
                decls: None,
                added: Vec::new(),
                removed: vec!["h".to_string()],
                steps: Vec::new(),
            }],
        };
        let error = drops.replay(&text).unwrap_err();
        assert_eq!(
            (error.pass, error.func.as_deref()),
            (Some((0, MachinePassKind::DeadFuncElim)), Some("h"))
        );
    }

    /// The line edits of two texts turn the first into the second, in order
    /// and apart.
    #[test]
    fn line_edits_turn_one_text_into_the_other() {
        let lines = |text: &str| text.split(' ').map(|line| format!("{line}\n")).collect();
        let cases: [(String, String); 7] = [
            (lines("a b c"), lines("a b c")),
            (lines("a b c"), lines("x a b c")),
            (lines("a b c"), lines("a b")),
            (lines("a b c d e"), lines("a x c y e")),
            (String::new(), lines("a b")),
            (lines("a b"), String::new()),
            (lines("j a j b j"), lines("j b j a j j")),
        ];
        for (old, new) in cases {
            let edits = line_edits(&old, &new);
            assert_eq!(apply_edits(&old, &edits).as_ref(), Ok(&new), "{edits:?}");
            assert!(
                edits
                    .windows(2)
                    .all(|pair| pair[0].start + pair[0].removed < pair[1].start),
                "{edits:?}"
            );
        }
        assert!(line_edits("a\n", "a\n").is_empty());
    }
}
