//! Compact, stateful incremental scripting frontend (`MechScript v2`) for MechCore-RS.
//!
//! Compiles concise, loop- and macro-capable scripts directly into a standard `AssetDocument`
//! with 100% kernel operator coverage, multi-level FK `assembly` trees (Revolute & Prismatic),
//! mate anchors, custom densities, `def` reusable sub-assembly macros, and `raw_op` JSON escape hatch.

use crate::jigs::instantiate_jig;
use crate::schema::{
    AssemblyNode, AssetDocument, AttachFace, Axis3, BooleanKind, FeatureOp, JointSpec,
    LoftSection, MateConstraint, MateKind, JointCoupling, MotionAssertion, MirrorPlane, SemanticSelector, AxisAlign, RelationalPlacement};
use std::collections::HashMap;
use std::fs;
use std::path::{Component, Path};

const MAX_EXPR_DEPTH: usize = 64;
const MAX_LOOP_ITERS: i64 = 10_000;
const MAX_TOTAL_STMTS: usize = 50_000;

#[derive(Debug, Default)]
struct EvalBudget {
    stmts: usize,
}

impl EvalBudget {
    fn tick_stmt(&mut self) -> Result<(), String> {
        self.stmts += 1;
        if self.stmts > MAX_TOTAL_STMTS {
            return Err(format!("statement budget exceeded (max {MAX_TOTAL_STMTS})"));
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct MacroDef {
    pub params: Vec<String>,
    pub body: Vec<String>,
}

#[derive(Debug, Clone)]
pub enum ScriptVal {
    Num(f64),
    Str(String),
    List(Vec<ScriptVal>),
}

#[derive(Debug, Clone, Default)]
pub struct ScriptEnv {
    pub vars: HashMap<String, f64>,
    pub extra_vars: HashMap<String, ScriptVal>,
    pub macros: HashMap<String, MacroDef>,
}

impl ScriptVal {
    fn as_f64(&self) -> Result<f64, String> {
        match self {
            ScriptVal::Num(n) => {
                if !n.is_finite() {
                    return Err(format!("expected finite number, got {n}"));
                }
                Ok(*n)
            }
            _ => Err(format!("expected number, got {self:?}")),
        }
    }
    fn as_f32(&self) -> Result<f32, String> {
        Ok(self.as_f64()? as f32)
    }
    fn as_u32(&self) -> Result<u32, String> {
        let v = self.as_f64()?;
        if v < 0.0 || v > (u32::MAX as f64) {
            return Err(format!("expected non-negative integer, got {v}"));
        }
        Ok(v.round() as u32)
    }
    fn as_str(&self) -> Result<String, String> {
        match self {
            ScriptVal::Str(s) => Ok(s.clone()),
            ScriptVal::Num(n) => {
                if (n.fract()).abs() < 1e-6 {
                    Ok(format!("{}", *n as i64))
                } else {
                    Ok(format!("{n}"))
                }
            }
            _ => Err(format!("expected string, got {self:?}")),
        }
    }
    fn as_vec3(&self) -> Result<[f32; 3], String> {
        match self {
            ScriptVal::List(xs) if xs.len() == 3 => {
                Ok([xs[0].as_f32()?, xs[1].as_f32()?, xs[2].as_f32()?])
            }
            _ => Err(format!("expected [x,y,z], got {self:?}")),
        }
    }
    fn as_vec2(&self) -> Result<[f32; 2], String> {
        match self {
            ScriptVal::List(xs) if xs.len() == 2 => Ok([xs[0].as_f32()?, xs[1].as_f32()?]),
            _ => Err(format!("expected [a,b], got {self:?}")),
        }
    }
    fn as_rgb(&self) -> Result<[u8; 3], String> {
        let v = self.as_vec3()?;
        let is_normalized_float = v.iter().all(|&c| (0.0..=1.0).contains(&c))
            && v.iter().any(|&c| c > 0.0 && c < 1.0);
        let scale = if is_normalized_float { 255.0 } else { 1.0 };
        Ok([
            (v[0] * scale).round().clamp(0.0, 255.0) as u8,
            (v[1] * scale).round().clamp(0.0, 255.0) as u8,
            (v[2] * scale).round().clamp(0.0, 255.0) as u8,
        ])
    }
}

fn parse_axis(s: &str) -> Result<Axis3, String> {
    match s.trim().to_ascii_uppercase().as_str() {
        "X" => Ok(Axis3::X),
        "Y" => Ok(Axis3::Y),
        "Z" => Ok(Axis3::Z),
        other => Err(format!("invalid axis '{other}', expected X|Y|Z")),
    }
}

fn parse_mirror_plane(s: &str) -> Result<MirrorPlane, String> {
    match s.trim().to_ascii_uppercase().as_str() {
        "XY" => Ok(MirrorPlane::XY),
        "XZ" => Ok(MirrorPlane::XZ),
        "YZ" => Ok(MirrorPlane::YZ),
        other => Err(format!("invalid plane '{other}', expected XY|XZ|YZ")),
    }
}

fn parse_attach_face(s: &str) -> Result<AttachFace, String> {
    match s.trim().to_ascii_lowercase().as_str() {
        "top" | "+z" => Ok(AttachFace::Top),
        "bottom" | "-z" => Ok(AttachFace::Bottom),
        "front" | "-y" => Ok(AttachFace::Front),
        "back" | "+y" => Ok(AttachFace::Back),
        "right" | "+x" => Ok(AttachFace::Right),
        "left" | "-x" => Ok(AttachFace::Left),
        other => Err(format!("invalid face '{other}'")),
    }
}

fn parse_semantic_selector(s: &str) -> Result<SemanticSelector, String> {
    let raw = s.trim();
    if let Some(rest) = raw
        .strip_prefix("named:")
        .or_else(|| raw.strip_prefix("NAMED:"))
    {
        let pat = rest.trim();
        if pat.is_empty() {
            return Err("named edge selector cannot be empty".to_string());
        }
        return Ok(SemanticSelector::NamedEdge {
            name: pat.to_string(),
        });
    }
    if raw.contains('|') {
        return Ok(SemanticSelector::NamedEdge {
            name: raw.to_string(),
        });
    }
    match raw.to_ascii_lowercase().as_str() {
        "all" => Ok(SemanticSelector::All),
        "top" => Ok(SemanticSelector::Top),
        "bottom" => Ok(SemanticSelector::Bottom),
        "sides" => Ok(SemanticSelector::Sides),
        "top_rim" => Ok(SemanticSelector::TopRim),
        "bottom_rim" => Ok(SemanticSelector::BottomRim),
        "outer_rim" => Ok(SemanticSelector::OuterRim),
        "vertical" => Ok(SemanticSelector::Vertical),
        "horizontal" => Ok(SemanticSelector::Horizontal),
        "sharp" => Ok(SemanticSelector::SharpEdges { min_angle_deg: 30.0 }),
        other => Err(format!(
            "invalid semantic selector '{other}', expected all|top|bottom|sides|top_rim|bottom_rim|outer_rim|vertical|horizontal|sharp|named:<faceA|faceB>"
        )),
    }
}

fn unescape_quoted(inner: &str) -> String {
    let mut out = String::with_capacity(inner.len());
    let mut chars = inner.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            match chars.next() {
                Some('"') => out.push('"'),
                Some('\'') => out.push('\''),
                Some('\\') => out.push('\\'),
                Some('n') => out.push('\n'),
                Some('t') => out.push('\t'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(ch);
        }
    }
    out
}

fn split_top_level(s: &str, delim: char) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut depth_paren = 0i32;
    let mut depth_brack = 0i32;
    let mut in_quote: Option<char> = None;
    let mut prev_esc = false;
    for ch in s.chars() {
        if let Some(q) = in_quote {
            cur.push(ch);
            if ch == q && !prev_esc {
                in_quote = None;
                prev_esc = false;
            } else {
                prev_esc = ch == '\\' && !prev_esc;
            }
            continue;
        }
        match ch {
            '"' | '\'' => {
                in_quote = Some(ch);
                prev_esc = false;
                cur.push(ch);
            }
            '(' => {
                depth_paren += 1;
                cur.push(ch);
            }
            ')' => {
                depth_paren -= 1;
                cur.push(ch);
            }
            '[' => {
                depth_brack += 1;
                cur.push(ch);
            }
            ']' => {
                depth_brack -= 1;
                cur.push(ch);
            }
            c if c == delim && depth_paren == 0 && depth_brack == 0 => {
                out.push(cur.trim().to_string());
                cur.clear();
            }
            _ => cur.push(ch),
        }
    }
    if !cur.trim().is_empty() {
        out.push(cur.trim().to_string());
    }
    out
}

fn is_sci_exp_sign(s: &str, idx: usize) -> bool {
    let bytes = s.as_bytes();
    if idx < 2 || !matches!(bytes[idx - 1], b'e' | b'E') {
        return false;
    }
    let mut j = idx - 1;
    let mut has_digit = false;
    let mut dot_count = 0usize;
    while j > 0 {
        let b = bytes[j - 1];
        if b.is_ascii_digit() {
            has_digit = true;
            j -= 1;
        } else if b == b'.' && dot_count == 0 {
            dot_count += 1;
            j -= 1;
        } else {
            break;
        }
    }
    if !has_digit {
        return false;
    }
    if j > 0 && (bytes[j - 1].is_ascii_alphabetic() || bytes[j - 1] == b'_') {
        return false;
    }
    true
}

fn find_top_level_op(s: &str, ops: &[char]) -> Option<(usize, char)> {
    let mut depth_p = 0i32;
    let mut depth_b = 0i32;
    let mut in_quote: Option<char> = None;
    let mut prev_esc = false;
    let mut last: Option<(usize, char)> = None;
    for (i, ch) in s.char_indices() {
        if let Some(q) = in_quote {
            if ch == q && !prev_esc {
                in_quote = None;
                prev_esc = false;
            } else {
                prev_esc = ch == '\\' && !prev_esc;
            }
            continue;
        }
        match ch {
            '"' | '\'' => {
                in_quote = Some(ch);
                prev_esc = false;
            }
            '(' => depth_p += 1,
            ')' => depth_p -= 1,
            '[' => depth_b += 1,
            ']' => depth_b -= 1,
            c if depth_p == 0 && depth_b == 0 && ops.contains(&c) => {
                if (c == '+' || c == '-') && is_sci_exp_sign(s, i) {
                    continue;
                }
                let prev_non_ws = s[..i].trim_end().chars().last();
                let is_unary = prev_non_ws.is_none()
                    || matches!(prev_non_ws, Some('+' | '-' | '*' | '/' | '(' | '[' | ','));
                if !is_unary {
                    last = Some((i, c));
                }
            }
            _ => {}
        }
    }
    last
}

fn eval_expr(raw: &str, vars: &HashMap<String, ScriptVal>) -> Result<ScriptVal, String> {
    eval_expr_inner(raw, vars, 0)
}

fn eval_expr_inner(
    raw: &str,
    vars: &HashMap<String, ScriptVal>,
    expr_depth: usize,
) -> Result<ScriptVal, String> {
    if expr_depth > MAX_EXPR_DEPTH {
        return Err(format!("expression nesting depth exceeded (max {MAX_EXPR_DEPTH})"));
    }
    let s = raw.trim();
    if s.is_empty() {
        return Err("empty expression".to_string());
    }
    if s.starts_with('(') && s.ends_with(')') {
        let mut depth = 0i32;
        let mut in_quote: Option<char> = None;
        let mut prev_esc = false;
        let mut wraps_all = true;
        for (i, ch) in s.char_indices() {
            if let Some(q) = in_quote {
                if ch == q && !prev_esc {
                    in_quote = None;
                    prev_esc = false;
                } else {
                    prev_esc = ch == '\\' && !prev_esc;
                }
                continue;
            }
            match ch {
                '"' | '\'' => {
                    in_quote = Some(ch);
                    prev_esc = false;
                }
                '(' => depth += 1,
                ')' => {
                    depth -= 1;
                    if depth == 0 && i + 1 < s.len() {
                        wraps_all = false;
                        break;
                    }
                }
                _ => {}
            }
        }
        if wraps_all && depth == 0 && in_quote.is_none() {
            return eval_expr_inner(&s[1..s.len() - 1], vars, expr_depth + 1);
        }
    }

    if let Some((idx, op)) = find_top_level_op(s, &['+', '-']) {
        let lhs = eval_expr_inner(&s[..idx], vars, expr_depth + 1)?;
        let rhs = eval_expr_inner(&s[idx + 1..], vars, expr_depth + 1)?;
        return match (op, &lhs, &rhs) {
            ('+', ScriptVal::Str(_), _) | ('+', _, ScriptVal::Str(_)) => {
                Ok(ScriptVal::Str(format!("{}{}", lhs.as_str()?, rhs.as_str()?)))
            }
            ('+', ScriptVal::Num(a), ScriptVal::Num(b)) => {
                let res = a + b;
                if !res.is_finite() {
                    return Err(format!("non-finite addition result in '{s}'"));
                }
                Ok(ScriptVal::Num(res))
            }
            ('-', ScriptVal::Num(a), ScriptVal::Num(b)) => {
                let res = a - b;
                if !res.is_finite() {
                    return Err(format!("non-finite subtraction result in '{s}'"));
                }
                Ok(ScriptVal::Num(res))
            }
            _ => Err(format!("invalid binary op '{op}' on {lhs:?} and {rhs:?}")),
        };
    }

    if let Some((idx, op)) = find_top_level_op(s, &['*', '/']) {
        let lhs = eval_expr_inner(&s[..idx], vars, expr_depth + 1)?;
        let rhs = eval_expr_inner(&s[idx + 1..], vars, expr_depth + 1)?;
        return match (op, lhs, rhs) {
            ('*', ScriptVal::Num(a), ScriptVal::Num(b)) => {
                let res = a * b;
                if !res.is_finite() {
                    return Err(format!("non-finite multiplication result in '{s}'"));
                }
                Ok(ScriptVal::Num(res))
            }
            ('/', ScriptVal::Num(a), ScriptVal::Num(b)) => {
                if b == 0.0 || !b.is_finite() {
                    return Err(format!("division by zero in '{s}'"));
                }
                let res = a / b;
                if !res.is_finite() {
                    return Err(format!("non-finite division result in '{s}'"));
                }
                Ok(ScriptVal::Num(res))
            }
            _ => Err(format!("invalid binary op '{op}' in '{s}'")),
        };
    }

    if let Some(rest) = s.strip_prefix('-') {
        if let ScriptVal::Num(n) = eval_expr_inner(rest, vars, expr_depth + 1)? {
            return Ok(ScriptVal::Num(-n));
        }
    }
    if let Some(rest) = s.strip_prefix('+') {
        return eval_expr_inner(rest, vars, expr_depth + 1);
    }

    if ((s.starts_with('"') && s.ends_with('"')) || (s.starts_with('\'') && s.ends_with('\'')))
        && s.len() >= 2
    {
        return Ok(ScriptVal::Str(unescape_quoted(&s[1..s.len() - 1])));
    }

    if s.starts_with('[') && s.ends_with(']') {
        let inner = &s[1..s.len() - 1];
        let mut items = Vec::new();
        for part in split_top_level(inner, ',') {
            items.push(eval_expr_inner(&part, vars, expr_depth + 1)?);
        }
        return Ok(ScriptVal::List(items));
    }

    if let Some(open) = s.find('(') {
        if s.ends_with(')') {
            let fname = s[..open].trim();
            let arg_s = &s[open + 1..s.len() - 1];
            let args: Result<Vec<ScriptVal>, String> = split_top_level(arg_s, ',')
                .iter()
                .map(|a| eval_expr_inner(a, vars, expr_depth + 1))
                .collect();
            let args = args?;
            let n0 = args.first().ok_or("missing math arg")?.as_f64()?;
            let res = match fname {
                "sin" => n0.to_radians().sin(),
                "cos" => n0.to_radians().cos(),
                "tan" => n0.to_radians().tan(),
                "asin" => {
                    if !(-1.0..=1.0).contains(&n0) {
                        return Err(format!("asin domain error: {n0}"));
                    }
                    n0.asin().to_degrees()
                }
                "acos" => {
                    if !(-1.0..=1.0).contains(&n0) {
                        return Err(format!("acos domain error: {n0}"));
                    }
                    n0.acos().to_degrees()
                }
                "sqrt" => {
                    if n0 < 0.0 {
                        return Err(format!("sqrt domain error: {n0}"));
                    }
                    n0.sqrt()
                }
                "abs" => n0.abs(),
                "min" => {
                    let n1 = args.get(1).ok_or("min requires 2 args")?.as_f64()?;
                    n0.min(n1)
                }
                "max" => {
                    let n1 = args.get(1).ok_or("max requires 2 args")?.as_f64()?;
                    n0.max(n1)
                }
                _ => return Err(format!("unknown function '{fname}' in expression")),
            };
            if !res.is_finite() {
                return Err(format!("non-finite result in {fname}({n0})"));
            }
            return Ok(ScriptVal::Num(res));
        }
    }

    if s == "pi" {
        return Ok(ScriptVal::Num(std::f64::consts::PI));
    }
    if let Some(v) = vars.get(s) {
        return Ok(v.clone());
    }
    if let Ok(n) = s.parse::<f64>() {
        if !n.is_finite() {
            return Err(format!("non-finite numeric literal '{s}'"));
        }
        return Ok(ScriptVal::Num(n));
    }
    Err(format!("cannot evaluate expression '{s}'"))
}

fn op_references_self(op: &FeatureOp) -> bool {
    match op {
        FeatureOp::MeshBevel { id, source_id, .. }
        | FeatureOp::MeshShell { id, source_id, .. }
        | FeatureOp::MeshSimplify { id, source_id, .. }
        | FeatureOp::WindingRepair { id, source_id, .. }
        | FeatureOp::Subdivide { id, source_id, .. }
        | FeatureOp::Mirror { id, source_id, .. }
        | FeatureOp::LinearArray { id, source_id, .. }
        | FeatureOp::PolarArray { id, source_id, .. } => id == source_id,
        FeatureOp::Boolean { id, target_id, .. } => id == target_id,
        _ => false,
    }
}

fn op_external_deps<'a>(op: &'a FeatureOp, self_id: &str) -> Vec<&'a str> {
    let mut deps = Vec::new();
    let mut push_if_ext = |s: &'a str| {
        if s != self_id && !deps.contains(&s) {
            deps.push(s);
        }
    };
    match op {
        FeatureOp::Boolean { target_id, tool_id, .. } => {
            push_if_ext(target_id.as_str());
            push_if_ext(tool_id.as_str());
        }
        FeatureOp::MeshBevel { source_id, .. }
        | FeatureOp::MeshShell { source_id, .. }
        | FeatureOp::MeshSimplify { source_id, .. }
        | FeatureOp::WindingRepair { source_id, .. }
        | FeatureOp::Subdivide { source_id, .. }
        | FeatureOp::Mirror { source_id, .. }
        | FeatureOp::LinearArray { source_id, .. }
        | FeatureOp::PolarArray { source_id, .. } => {
            push_if_ext(source_id.as_str());
        }
        FeatureOp::Cylinder { attach_on, .. }
        | FeatureOp::Box { attach_on, .. }
        | FeatureOp::Cone { attach_on, .. }
        | FeatureOp::Torus { attach_on, .. }
        | FeatureOp::RoundedBox { attach_on, .. }
        | FeatureOp::HollowBox { attach_on, .. }
        | FeatureOp::InvoluteGear { attach_on, .. }
        | FeatureOp::Extrude { attach_on, .. } => {
            if let Some(a) = attach_on {
                push_if_ext(a.target_id.as_str());
            }
        }
        _ => {}
    }
    deps
}

fn upsert_op(doc: &mut AssetDocument, new_op: FeatureOp) {
    if !op_references_self(&new_op) {
        let target_id = op_id(&new_op).map(|s| s.to_string());
        if let Some(tid) = target_id {
            if let Some(slot_idx) = doc.ops.iter().position(|o| op_id(o) == Some(tid.as_str())) {
                let same_kind =
                    std::mem::discriminant(&doc.ops[slot_idx]) == std::mem::discriminant(&new_op);
                let is_cyl = matches!(new_op, FeatureOp::Cylinder { .. });
                doc.ops[slot_idx] = new_op;
                if !same_kind {
                    let mut idx = 0usize;
                    doc.ops.retain(|o| {
                        let cur = idx;
                        idx += 1;
                        if cur == slot_idx {
                            return true;
                        }
                        if op_id(o) == Some(tid.as_str()) && op_references_self(o) {
                            return false;
                        }
                        if !is_cyl
                            && matches!(o, FeatureOp::PolarHolePattern { target_id: h_tid, .. } if h_tid == &tid)
                        {
                            return false;
                        }
                        true
                    });
                }
                return;
            }
        }
    }
    doc.ops.push(new_op);
}

fn op_id(op: &FeatureOp) -> Option<&str> {
    match op {
        FeatureOp::Cylinder { id, .. }
        | FeatureOp::Box { id, .. }
        | FeatureOp::Cone { id, .. }
        | FeatureOp::Torus { id, .. }
        | FeatureOp::Loft { id, .. }
        | FeatureOp::Revolve { id, .. }
        | FeatureOp::ProfileSweep { id, .. }
        | FeatureOp::Extrude { id, .. }
        | FeatureOp::Mirror { id, .. }
        | FeatureOp::LinearArray { id, .. }
        | FeatureOp::PolarArray { id, .. }
        | FeatureOp::RoundedBox { id, .. }
        | FeatureOp::HollowBox { id, .. }
        | FeatureOp::InvoluteGear { id, .. }
        | FeatureOp::HelixCoil { id, .. }
        | FeatureOp::ImportMesh { id, .. }
        | FeatureOp::SdfField { id, .. }
        | FeatureOp::WindingRepair { id, .. }
        | FeatureOp::Boolean { id, .. }
        | FeatureOp::SplineTubeSweep { id, .. }
        | FeatureOp::BotanicalLeafPrototype { id, .. }
        | FeatureOp::Subdivide { id, .. }
        | FeatureOp::MeshBevel { id, .. }
        | FeatureOp::MeshShell { id, .. }
        | FeatureOp::MeshSimplify { id, .. } => Some(id.as_str()),
        _ => None,
    }
}

fn upsert_node(doc: &mut AssetDocument, node: AssemblyNode) {
    if let Some(slot) = doc.assembly.iter_mut().find(|n| n.id == node.id) {
        *slot = node;
    } else {
        doc.assembly.push(node);
    }
}

fn parse_call(
    line: &str,
    vars: &HashMap<String, ScriptVal>,
) -> Result<(String, Vec<ScriptVal>, HashMap<String, ScriptVal>), String> {
    let open = line.find('(').ok_or_else(|| format!("expected call syntax in '{line}'"))?;
    if !line.ends_with(')') {
        return Err(format!("missing closing ')' in '{line}'"));
    }
    let name = line[..open].trim().to_string();
    let inner = &line[open + 1..line.len() - 1];
    let mut pos = Vec::new();
    let mut kw = HashMap::new();
    for item in split_top_level(inner, ',') {
        let eq_pos = {
            let mut dp = 0i32;
            let mut db = 0i32;
            let mut in_q: Option<char> = None;
            let mut prev_esc = false;
            let mut found = None;
            for (i, ch) in item.char_indices() {
                if let Some(q) = in_q {
                    if ch == q && !prev_esc {
                        in_q = None;
                        prev_esc = false;
                    } else {
                        prev_esc = ch == '\\' && !prev_esc;
                    }
                    continue;
                }
                match ch {
                    '"' | '\'' => {
                        in_q = Some(ch);
                        prev_esc = false;
                    }
                    '(' => dp += 1,
                    ')' => dp -= 1,
                    '[' => db += 1,
                    ']' => db -= 1,
                    '=' if dp == 0 && db == 0 => {
                        found = Some(i);
                        break;
                    }
                    _ => {}
                }
            }
            found
        };
        if let Some(eq) = eq_pos {
            let k = item[..eq].trim().to_string();
            let v = eval_expr(&item[eq + 1..], vars)?;
            kw.insert(k, v);
        } else {
            pos.push(eval_expr(&item, vars)?);
        }
    }
    Ok((name, pos, kw))
}

fn exec_stmt(
    stmt: &str,
    doc: &mut AssetDocument,
    vars: &mut HashMap<String, ScriptVal>,
    macros: &HashMap<String, MacroDef>,
    depth: usize,
    budget: &mut EvalBudget,
) -> Result<(), String> {
    if depth > 16 {
        return Err("macro recursion depth exceeded (max 16)".to_string());
    }
    let s = stmt.trim();
    if s.is_empty() || s.starts_with('#') {
        return Ok(());
    }
    budget.tick_stmt()?;
    if let Some(rest) = s.strip_prefix("let ") {
        let eq = rest.find('=').ok_or_else(|| format!("invalid let statement: '{s}'"))?;
        let name = rest[..eq].trim().to_string();
        let val = eval_expr(&rest[eq + 1..], vars)?;
        vars.insert(name, val);
        return Ok(());
    }

    let stages = split_top_level(s, '|');
    if stages.len() > 1 {
        let (cmd0, pos0, kw0) = parse_call(&stages[0], vars)?;
        let ops_len_before = doc.ops.len();
        let mut current_id = exec_single_call(&cmd0, pos0, kw0, doc, vars, macros, depth, budget)?;
        // When re-declaring an existing base part with a pipe chain (e.g. `box("b1", ...) | bevel(...)`),
        // prune stale self-referencing modifiers on `base_id` (without deleting a self-referencing stage0)
        // and insert subsequent pipe stages right after `base_idx` so downstream Booleans keep topological order.
        let mut insert_at: Option<usize> = None;
        if let Some(ref base_id) = current_id {
            let pushed_new = doc.ops.len() > ops_len_before;
            let stage0_idx = if pushed_new {
                Some(doc.ops.len() - 1)
            } else {
                doc.ops
                    .iter()
                    .position(|o| op_id(o) == Some(base_id.as_str()) && !op_references_self(o))
            };
            if let Some(mut base_idx) = stage0_idx {
                let stage0_is_self_ref = op_references_self(&doc.ops[base_idx]);
                if !stage0_is_self_ref {
                    let mut idx = 0usize;
                    let mut removed_before = 0usize;
                    doc.ops.retain(|o| {
                        let cur = idx;
                        idx += 1;
                        if cur == base_idx {
                            return true;
                        }
                        let drop = op_id(o) == Some(base_id.as_str()) && op_references_self(o);
                        if drop && cur < base_idx {
                            removed_before += 1;
                        }
                        !drop
                    });
                    base_idx -= removed_before;
                    if !pushed_new {
                        insert_at = Some(base_idx + 1);
                    }
                }
            }
        }
        let pipe_base_id = current_id.clone();
        for stage in &stages[1..] {
            budget.tick_stmt()?;
            let (cmd, mut pos, kw) = parse_call(stage, vars)?;
            let cid = current_id
                .clone()
                .ok_or_else(|| format!("pipe stage '{cmd}' has no upstream part id"))?;
            match cmd.as_str() {
                "sub" | "subtract" | "union" | "intersect" => {
                    if pos.is_empty() {
                        pos.push(ScriptVal::Str(cid.clone()));
                        pos.push(ScriptVal::Str(cid));
                    } else if pos.len() == 1 {
                        pos.insert(0, ScriptVal::Str(cid.clone()));
                        pos.insert(0, ScriptVal::Str(cid));
                    } else if pos.len() == 2 {
                        pos.insert(1, ScriptVal::Str(cid));
                    }
                }
                "bool" => {
                    if pos.is_empty() && !kw.contains_key("target") {
                        pos.push(ScriptVal::Str(cid.clone()));
                        pos.push(ScriptVal::Str(cid));
                    } else if pos.len() == 1 && !kw.contains_key("target") {
                        pos.push(ScriptVal::Str(cid));
                    }
                }
                "bevel" | "shell" | "simplify" | "decimate" | "subdiv" | "mirror" | "array" | "polar" => {
                    if pos.is_empty() && !kw.contains_key("src") && !kw.contains_key("source") {
                        pos.push(ScriptVal::Str(cid.clone()));
                        pos.push(ScriptVal::Str(cid));
                    } else if pos.len() == 1 && !kw.contains_key("src") && !kw.contains_key("source") {
                        pos.push(ScriptVal::Str(cid));
                    }
                }
                _ => {
                    if pos.is_empty() {
                        pos.push(ScriptVal::Str(cid));
                    }
                }
            }
            let len_before_stage = doc.ops.len();
            let next_id = exec_single_call(&cmd, pos, kw, doc, vars, macros, depth, budget)?;
            if let Some(mut pos_idx) = insert_at {
                if doc.ops.len() == len_before_stage + 1 {
                    let pushed = doc.ops.pop().unwrap();
                    let self_ref_id = pipe_base_id.as_deref().unwrap_or("");
                    let ext_deps = op_external_deps(&pushed, self_ref_id);
                    for dep in ext_deps {
                        if let Some(dep_idx) = doc.ops.iter().rposition(|o| op_id(o) == Some(dep)) {
                            pos_idx = pos_idx.max(dep_idx + 1);
                        }
                    }
                    let clamped = pos_idx.min(doc.ops.len());
                    doc.ops.insert(clamped, pushed);
                    insert_at = Some(clamped + 1);
                }
            }
            if next_id.is_some() {
                current_id = next_id;
            }
        }
        return Ok(());
    }

    let (cmd, pos, kw) = parse_call(s, vars)?;
    exec_single_call(&cmd, pos, kw, doc, vars, macros, depth, budget)?;
    Ok(())
}

fn exec_single_call(
    cmd: &str,
    pos: Vec<ScriptVal>,
    kw: HashMap<String, ScriptVal>,
    doc: &mut AssetDocument,
    vars: &mut HashMap<String, ScriptVal>,
    macros: &HashMap<String, MacroDef>,
    depth: usize,
    budget: &mut EvalBudget,
) -> Result<Option<String>, String> {
    // Check user-defined `def` macro call first
    if let Some(mdef) = macros.get(cmd) {
        let mut local_vars = vars.clone();
        for (idx, pname) in mdef.params.iter().enumerate() {
            if let Some(v) = kw.get(pname) {
                local_vars.insert(pname.clone(), v.clone());
            } else if let Some(v) = pos.get(idx) {
                local_vars.insert(pname.clone(), v.clone());
            } else {
                return Err(format!("macro '{cmd}' missing argument '{pname}'"));
            }
        }
        let body_refs: Vec<&str> = mdef.body.iter().map(|l| l.as_str()).collect();
        exec_block(&body_refs, doc, &mut local_vars, macros, depth + 1, budget)?;
        return Ok(None);
    }

    let get_opt_str = |k: &str| -> Result<Option<String>, String> {
        match kw.get(k) {
            Some(v) => Ok(Some(v.as_str()?)),
            None => Ok(None),
        }
    };
    let get_opt_rgb = |k: &str| -> Result<Option<[u8; 3]>, String> {
        match kw.get(k) {
            Some(v) => Ok(Some(v.as_rgb()?)),
            None => Ok(None),
        }
    };
    let get_opt_vec3 = |k: &str, def: [f32; 3]| -> Result<[f32; 3], String> {
        match kw.get(k) {
            Some(v) => v.as_vec3(),
            None => Ok(def),
        }
    };

    let mut produced_id: Option<String> = None;
    match cmd {
        "asset" => {
            if let Some(v) = pos.first() {
                doc.asset_id = v.as_str()?;
            }
            if let Some(m) = get_opt_str("mat")? {
                doc.material_preset = m;
            }
        }
        "del" => {
            let id = pos.first().ok_or("del(id) requires id")?.as_str()?;
            doc.ops.retain(|o| op_id(o) != Some(id.as_str()));
            doc.assembly.retain(|n| n.id != id);
            doc.assertions.retain(|a| match a {
                MotionAssertion::MinClearance { part_a, part_b, .. } => part_a != &id && part_b != &id,
                _ => true,
            });
            doc.allow_contact.retain(|p| p[0] != id && p[1] != id);
        }
        "load" => {
            let path_str = pos.first().ok_or("load(path) requires path")?.as_str()?;
            let trimmed = path_str.trim();
            if trimmed.is_empty() {
                return Err("load(path) requires non-empty path".to_string());
            }
            let p = Path::new(trimmed);
            if p.components().any(|c| matches!(c, Component::ParentDir)) {
                return Err(format!("load rejected path traversal in '{path_str}'"));
            }
            let is_json = p
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| e.eq_ignore_ascii_case("json"))
                .unwrap_or(false);
            if !is_json {
                return Err(format!("load only permits .json files, got '{path_str}'"));
            }
            let root = std::env::var_os("MECHCORE_WORKSPACE_DIR")
                .filter(|v| !v.is_empty())
                .map(std::path::PathBuf::from)
                .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| std::path::PathBuf::from(".")));
            let canon_root = root
                .canonicalize()
                .map_err(|e| format!("load workspace root error: {e}"))?;
            let candidate = if p.is_absolute() {
                p.to_path_buf()
            } else {
                canon_root.join(p)
            };
            let canon_target = candidate
                .canonicalize()
                .map_err(|e| format!("load '{path_str}' failed: {e}"))?;
            if !canon_target.starts_with(&canon_root) {
                return Err(format!("load rejected path escaping workspace root: '{path_str}'"));
            }
            let raw = fs::read_to_string(&canon_target)
                .map_err(|e| format!("load '{path_str}' failed: {e}"))?;
            let loaded: AssetDocument =
                serde_json::from_str(&raw).map_err(|e| format!("load JSON error: {e}"))?;
            *doc = loaded;
        }
        "jig" => {
            let name = pos.first().ok_or("jig(name) requires template name")?.as_str()?;
            let params_val = if let Some(ps) = get_opt_str("params")? {
                serde_json::from_str(&ps).map_err(|e| format!("jig params JSON error: {e}"))?
            } else {
                serde_json::Value::Object(serde_json::Map::new())
            };
            let jdoc = instantiate_jig(&name, &params_val)?;
            for op in jdoc.ops {
                upsert_op(doc, op);
            }
            for node in jdoc.assembly {
                upsert_node(doc, node);
            }
        }
        "raw_op" => {
            let raw = pos.first().ok_or("raw_op(json_str) requires JSON string")?.as_str()?;
            let op: FeatureOp = serde_json::from_str(&raw).map_err(|e| format!("raw_op JSON parse error: {e}"))?;
            produced_id = op_id(&op).map(|s| s.to_string());
            upsert_op(doc, op);
        }
        "anchor" => {
            let part = pos.first().ok_or("anchor(part, name, [x,y,z], axis=[nx,ny,nz])")?.as_str()?;
            let name = pos.get(1).ok_or("anchor requires name")?.as_str()?;
            let pt = pos.get(2).ok_or("anchor requires [x,y,z]")?.as_vec3()?;
            doc.part_anchors.entry(part.clone()).or_default().insert(name.clone(), pt);
            if let Some(ax_val) = kw.get("axis") {
                let ax = ax_val.as_vec3()?;
                doc.part_anchor_axes.entry(part).or_default().insert(name, ax);
            }
        }
        "couple" => {
            let driven_id = pos.first().ok_or("couple(driven_node, driver=..., ratio=...)")?.as_str()?;
            let driver_node_id = get_opt_str("driver")?.ok_or("couple requires driver=\"node_id\"")?;
            let kind = get_opt_str("kind")?.unwrap_or_else(|| "gear".to_string()).to_ascii_lowercase();
            let ratio = match kind.as_str() {
                "rack_pinion" | "rack" => {
                    let r = kw.get("r").or_else(|| kw.get("radius")).ok_or("rack_pinion couple requires r=radius_mm")?.as_f32()?;
                    r * std::f32::consts::PI / 180.0
                }
                "screw" | "leadscrew" => {
                    let pitch = kw.get("pitch").ok_or("screw couple requires pitch=mm_per_rev")?.as_f32()?;
                    pitch / 360.0
                }
                _ => kw.get("ratio").ok_or("couple requires ratio=")?.as_f32()?,
            };
            let offset = kw.get("offset").map(|v| v.as_f32()).transpose()?.unwrap_or(0.0);
            let node = doc
                .assembly
                .iter_mut()
                .find(|n| n.id == driven_id)
                .ok_or_else(|| format!("couple references unknown assembly node '{driven_id}' (declare node first)"))?;
            node.coupling = Some(JointCoupling { driver_node_id, ratio, offset });
        }
        "assert_no_collision" => {
            let margin_mm = kw.get("margin").or_else(|| pos.first()).map(|v| v.as_f32()).transpose()?.unwrap_or(0.05);
            doc.assertions.retain(|a| !matches!(a, MotionAssertion::NoCollision { .. }));
            doc.assertions.push(MotionAssertion::NoCollision { margin_mm });
        }
        "assert_clearance" => {
            let part_a = pos.first().ok_or("assert_clearance(part_a, part_b, min=...)")?.as_str()?;
            let part_b = pos.get(1).ok_or("assert_clearance requires part_b")?.as_str()?;
            let min_mm = kw.get("min").or_else(|| pos.get(2)).ok_or("assert_clearance requires min=mm")?.as_f32()?;
            doc.assertions.retain(|a| match a {
                MotionAssertion::MinClearance { part_a: ea, part_b: eb, .. } => {
                    !((ea == &part_a && eb == &part_b) || (ea == &part_b && eb == &part_a))
                }
                _ => true,
            });
            doc.assertions.push(MotionAssertion::MinClearance { part_a, part_b, min_mm });
        }
        "allow_contact" => {
            let part_a = pos.first().ok_or("allow_contact(part_a, part_b)")?.as_str()?;
            let part_b = pos.get(1).ok_or("allow_contact requires part_b")?.as_str()?;
            let exists = doc.allow_contact.iter().any(|p| {
                (p[0] == part_a && p[1] == part_b) || (p[0] == part_b && p[1] == part_a)
            });
            if !exists {
                doc.allow_contact.push([part_a, part_b]);
            }
        }
        "assert_connected" => {
            let max_gap_mm = kw.get("gap").or_else(|| pos.first()).map(|v| v.as_f32()).transpose()?.unwrap_or(0.2);
            doc.assertions.retain(|a| !matches!(a, MotionAssertion::Connected { .. }));
            doc.assertions.push(MotionAssertion::Connected { max_gap_mm });
        }
        "on" => {
            let node_id = pos.first().ok_or("on(node, target, face='top', gap=0)")?.as_str()?;
            let target_id = pos.get(1).ok_or("on requires target node id")?.as_str()?;
            let face = get_opt_str("face")?.or_else(|| pos.get(2).and_then(|v| v.as_str().ok())).unwrap_or_else(|| "top".to_string());
            let gap_mm = kw.get("gap").or_else(|| kw.get("offset")).map(|v| v.as_f32()).transpose()?.unwrap_or(0.0);
            let node = doc
                .assembly
                .iter_mut()
                .find(|n| n.id == node_id)
                .ok_or_else(|| format!("on() references unknown assembly node '{node_id}' (declare node first)"))?;
            let rel = node.relational.get_or_insert_with(|| RelationalPlacement {
                target_node_id: Some(target_id.clone()),
                on_face: None,
                gap_mm: 0.0,
                aligns: Vec::new(),
            });
            rel.target_node_id = Some(target_id);
            rel.on_face = Some(face);
            rel.gap_mm = gap_mm;
        }
        "align" => {
            let node_id = pos.first().ok_or("align(node, target, axis='X|Y|Z|XY', mode='min|center|max', offset=0)")?.as_str()?;
            let target_id = pos.get(1).ok_or("align requires target node id")?.as_str()?;
            let axis_str = get_opt_str("axis")?.or_else(|| pos.get(2).and_then(|v| v.as_str().ok())).ok_or("align requires axis='X|Y|Z|XY|XYZ'")?;
            let mode = get_opt_str("mode")?.or_else(|| pos.get(3).and_then(|v| v.as_str().ok())).unwrap_or_else(|| "center".to_string());
            let offset_mm = kw.get("offset").or_else(|| kw.get("gap")).map(|v| v.as_f32()).transpose()?.unwrap_or(0.0);
            let node = doc
                .assembly
                .iter_mut()
                .find(|n| n.id == node_id)
                .ok_or_else(|| format!("align() references unknown assembly node '{node_id}' (declare node first)"))?;
            let rel = node.relational.get_or_insert_with(|| RelationalPlacement {
                target_node_id: Some(target_id.clone()),
                on_face: None,
                gap_mm: 0.0,
                aligns: Vec::new(),
            });
            rel.target_node_id = Some(target_id);
            for ch in axis_str.to_ascii_uppercase().chars() {
                let ax = match ch {
                    'X' => 0u8,
                    'Y' => 1u8,
                    'Z' => 2u8,
                    _ => return Err(format!("align invalid axis '{axis_str}' (expected X/Y/Z)")),
                };
                rel.aligns.retain(|a| a.axis != ax);
                rel.aligns.push(AxisAlign { axis: ax, mode: mode.clone(), offset_mm });
            }
        }
        "density" => {
            let part = pos.first().ok_or("density(part, g_cm3)")?.as_str()?;
            let d = pos.get(1).ok_or("density requires value")?.as_f32()?;
            doc.part_densities.insert(part, d);
        }
        "cyl" => {
            let id = pos.first().ok_or("cyl requires id")?.as_str()?;
            produced_id = Some(id.clone());
            let radius = kw.get("r").ok_or("cyl requires r=")?.as_f32()?;
            let height = kw.get("h").ok_or("cyl requires h=")?.as_f32()?;
            let segments = kw.get("segs").map(|v| v.as_u32()).transpose()?.unwrap_or(48);
            let center = get_opt_vec3("at", [0.0, 0.0, 0.0])?;
            upsert_op(
                doc,
                FeatureOp::Cylinder {
                    id, radius, height, segments, center, attach_on: None,
                    color: get_opt_rgb("col")?, material: get_opt_str("mat")?,
                },
            );
        }
        "box" => {
            let id = pos.first().ok_or("box requires id")?.as_str()?;
            produced_id = Some(id.clone());
            let size = kw.get("size").or_else(|| pos.get(1)).ok_or("box requires size=[x,y,z]")?.as_vec3()?;
            let center = get_opt_vec3("at", [0.0, 0.0, 0.0])?;
            let fillet = kw.get("r").map(|v| v.as_f32()).transpose()?.unwrap_or(0.0);
            if fillet > 0.0 {
                let bevel_segments = kw.get("segs").map(|v| v.as_u32()).transpose()?.unwrap_or(2);
                upsert_op(
                    doc,
                    FeatureOp::RoundedBox {
                        id, size, fillet_radius: fillet, bevel_segments, center, attach_on: None,
                        color: get_opt_rgb("col")?, material: get_opt_str("mat")?,
                    },
                );
            } else {
                upsert_op(
                    doc,
                    FeatureOp::Box {
                        id, size, center, attach_on: None,
                        color: get_opt_rgb("col")?, material: get_opt_str("mat")?,
                    },
                );
            }
        }
        "cone" => {
            let id = pos.first().ok_or("cone requires id")?.as_str()?;
            produced_id = Some(id.clone());
            let bottom_radius = kw.get("r0").ok_or("cone requires r0=")?.as_f32()?;
            let top_radius = kw.get("r1").map(|v| v.as_f32()).transpose()?.unwrap_or(0.0);
            let height = kw.get("h").ok_or("cone requires h=")?.as_f32()?;
            let segments = kw.get("segs").map(|v| v.as_u32()).transpose()?.unwrap_or(36);
            upsert_op(
                doc,
                FeatureOp::Cone {
                    id, bottom_radius, top_radius, height, segments,
                    center: get_opt_vec3("at", [0.0, 0.0, 0.0])?,
                    attach_on: None, color: get_opt_rgb("col")?, material: get_opt_str("mat")?,
                },
            );
        }
        "torus" => {
            let id = pos.first().ok_or("torus requires id")?.as_str()?;
            produced_id = Some(id.clone());
            let major_radius = kw.get("R").or_else(|| kw.get("major")).ok_or("torus requires R=")?.as_f32()?;
            let minor_radius = kw.get("r").or_else(|| kw.get("minor")).ok_or("torus requires r=")?.as_f32()?;
            let major_segments = kw.get("segs").map(|v| v.as_u32()).transpose()?.unwrap_or(36);
            let minor_segments = kw.get("tube_segs").map(|v| v.as_u32()).transpose()?.unwrap_or(18);
            upsert_op(
                doc,
                FeatureOp::Torus {
                    id, major_radius, minor_radius, major_segments, minor_segments,
                    center: get_opt_vec3("at", [0.0, 0.0, 0.0])?,
                    attach_on: None, color: get_opt_rgb("col")?, material: get_opt_str("mat")?,
                },
            );
        }
        "hollow_box" => {
            let id = pos.first().ok_or("hollow_box requires id")?.as_str()?;
            produced_id = Some(id.clone());
            let size = kw.get("size").ok_or("hollow_box requires size=[x,y,z]")?.as_vec3()?;
            let wall_thickness = kw.get("t").ok_or("hollow_box requires t=")?.as_f32()?;
            let open_face = match get_opt_str("open")? {
                Some(f) => parse_attach_face(&f)?,
                None => AttachFace::Top,
            };
            upsert_op(
                doc,
                FeatureOp::HollowBox {
                    id, size, wall_thickness, open_face,
                    center: get_opt_vec3("at", [0.0, 0.0, 0.0])?,
                    attach_on: None, color: get_opt_rgb("col")?, material: get_opt_str("mat")?,
                },
            );
        }
        "gear" => {
            let id = pos.first().ok_or("gear requires id")?.as_str()?;
            produced_id = Some(id.clone());
            let module = kw.get("m").ok_or("gear requires m=")?.as_f32()?;
            let teeth = kw.get("z").ok_or("gear requires z=")?.as_u32()?;
            let thickness = kw.get("h").ok_or("gear requires h=")?.as_f32()?;
            let pressure_angle_deg = kw.get("pa").map(|v| v.as_f32()).transpose()?.unwrap_or(20.0);
            upsert_op(
                doc,
                FeatureOp::InvoluteGear {
                    id, module, teeth, thickness, pressure_angle_deg,
                    center: get_opt_vec3("at", [0.0, 0.0, 0.0])?,
                    attach_on: None, color: get_opt_rgb("col")?, material: get_opt_str("mat")?,
                },
            );
        }
        "coil" => {
            let id = pos.first().ok_or("coil requires id")?.as_str()?;
            produced_id = Some(id.clone());
            let major_radius = kw.get("R").ok_or("coil requires R=")?.as_f32()?;
            let wire_radius = kw.get("r").ok_or("coil requires r=")?.as_f32()?;
            let turns = kw.get("turns").ok_or("coil requires turns=")?.as_f32()?;
            let pitch = kw.get("pitch").ok_or("coil requires pitch=")?.as_f32()?;
            let radial_segments = kw.get("segs").map(|v| v.as_u32()).transpose()?.unwrap_or(16);
            upsert_op(
                doc,
                FeatureOp::HelixCoil {
                    id, major_radius, wire_radius, turns, pitch, radial_segments,
                    center: get_opt_vec3("at", [0.0, 0.0, 0.0])?,
                    color: get_opt_rgb("col")?, material: get_opt_str("mat")?,
                },
            );
        }
        "extrude" => {
            let id = pos.first().ok_or("extrude requires id")?.as_str()?;
            produced_id = Some(id.clone());
            let ScriptVal::List(poly_vals) = kw.get("poly").ok_or("extrude requires poly=[[x,y],...]")? else {
                return Err("extrude poly must be a list".to_string());
            };
            let mut polygon = Vec::with_capacity(poly_vals.len());
            for p in poly_vals {
                polygon.push(p.as_vec2()?);
            }
            let height = kw.get("h").ok_or("extrude requires h=")?.as_f32()?;
            upsert_op(
                doc,
                FeatureOp::Extrude {
                    id, polygon, height,
                    center: get_opt_vec3("at", [0.0, 0.0, 0.0])?,
                    attach_on: None, color: get_opt_rgb("col")?, material: get_opt_str("mat")?,
                },
            );
        }
        "tube" => {
            let id = pos.first().ok_or("tube requires id")?.as_str()?;
            produced_id = Some(id.clone());
            let ScriptVal::List(pt_vals) = kw.get("pts").ok_or("tube requires pts=[[x,y,z],...]")? else {
                return Err("tube pts must be a list".to_string());
            };
            let mut control_points = Vec::with_capacity(pt_vals.len());
            for p in pt_vals {
                control_points.push(p.as_vec3()?);
            }
            let radii = match kw.get("radii") {
                Some(ScriptVal::List(rs)) => {
                    let mut out = Vec::with_capacity(rs.len());
                    for r in rs {
                        out.push(r.as_f32()?);
                    }
                    out
                }
                _ => {
                    let r = kw.get("r").ok_or("tube requires r= or radii=[...]")?.as_f32()?;
                    vec![r; control_points.len()]
                }
            };
            let radial_segments = kw.get("segs").map(|v| v.as_u32()).transpose()?.unwrap_or(18);
            let subdivisions = kw.get("sub").map(|v| v.as_u32()).transpose()?.unwrap_or(8);
            upsert_op(
                doc,
                FeatureOp::SplineTubeSweep {
                    id, control_points, radii, radial_segments, subdivisions,
                    color: get_opt_rgb("col")?, material: get_opt_str("mat")?,
                },
            );
        }
        "rev" => {
            let id = pos.first().ok_or("rev requires id")?.as_str()?;
            produced_id = Some(id.clone());
            let ScriptVal::List(prof_vals) = kw.get("prof").ok_or("rev requires prof=[[r,h],...]")? else {
                return Err("rev prof must be a list".to_string());
            };
            let mut profile = Vec::with_capacity(prof_vals.len());
            for p in prof_vals {
                profile.push(p.as_vec2()?);
            }
            let axis = match kw.get("axis") {
                Some(v) => parse_axis(&v.as_str()?)?,
                None => Axis3::Z,
            };
            let segments = kw.get("segs").map(|v| v.as_u32()).transpose()?.unwrap_or(48);
            let center = get_opt_vec3("at", [0.0, 0.0, 0.0])?;
            upsert_op(
                doc,
                FeatureOp::Revolve {
                    id, profile, segments, axis, center,
                    color: get_opt_rgb("col")?, material: get_opt_str("mat")?,
                },
            );
        }
        "loft" => {
            let id = pos.first().ok_or("loft requires id")?.as_str()?;
            produced_id = Some(id.clone());
            let ScriptVal::List(sec_vals) = kw.get("secs").ok_or("loft requires secs=[[x,y,z,rx,ry,exp,axis],...]")? else {
                return Err("loft secs must be a list".to_string());
            };
            let mut sections = Vec::with_capacity(sec_vals.len());
            for sv in sec_vals {
                let ScriptVal::List(items) = sv else {
                    return Err("loft section must be [x,y,z,rx,ry,exp,axis]".to_string());
                };
                if items.len() < 7 {
                    return Err("loft section needs 7 elements [x,y,z,rx,ry,exp,axis]".to_string());
                }
                sections.push(LoftSection::SuperEllipse {
                    center: [items[0].as_f32()?, items[1].as_f32()?, items[2].as_f32()?],
                    rx: items[3].as_f32()?,
                    ry: items[4].as_f32()?,
                    exponent: items[5].as_f32()?,
                    axis: parse_axis(&items[6].as_str()?)?,
                });
            }
            let radial_segments = kw.get("segs").map(|v| v.as_u32()).transpose()?.unwrap_or(40);
            upsert_op(
                doc,
                FeatureOp::Loft {
                    id, sections, radial_segments, closed_caps: true,
                    color: get_opt_rgb("col")?, material: get_opt_str("mat")?,
                },
            );
        }
        "holes" => {
            let target_id = pos.first().ok_or("holes requires target_id")?.as_str()?;
            produced_id = Some(target_id.clone());
            let count = kw.get("n").ok_or("holes requires n=")?.as_u32()?;
            let bolt_circle_radius = kw.get("bcr").ok_or("holes requires bcr=")?.as_f32()?;
            let hole_radius = kw.get("r").ok_or("holes requires r=")?.as_f32()?;
            let height = kw.get("h").ok_or("holes requires h=")?.as_f32()?;
            let hole_segments = kw.get("segs").map(|v| v.as_u32()).transpose()?.unwrap_or(12);
            let center_bore_radius = kw.get("bore").map(|v| v.as_f32()).transpose()?;
            let new_op = FeatureOp::PolarHolePattern {
                target_id: target_id.clone(),
                count,
                bolt_circle_radius,
                hole_radius,
                height,
                hole_segments,
                center_bore_radius,
            };
            if let Some(slot) = doc.ops.iter_mut().find(|o| {
                matches!(o, FeatureOp::PolarHolePattern { target_id: tid, .. } if tid == &target_id)
            }) {
                *slot = new_op;
            } else {
                doc.ops.push(new_op);
            }
        }
        "mirror" => {
            let id = pos.first().ok_or("mirror requires id")?.as_str()?;
            produced_id = Some(id.clone());
            let source_id = kw.get("src").or_else(|| kw.get("source")).or_else(|| pos.get(1)).ok_or("mirror requires src=")?.as_str()?;
            let plane = parse_mirror_plane(&kw.get("plane").ok_or("mirror requires plane=")?.as_str()?)?;
            upsert_op(doc, FeatureOp::Mirror { id, source_id, plane });
        }
        "array" => {
            let id = pos.first().ok_or("array requires id")?.as_str()?;
            produced_id = Some(id.clone());
            let source_id = kw.get("src").or_else(|| kw.get("source")).or_else(|| pos.get(1)).ok_or("array requires src=")?.as_str()?;
            let count = kw.get("n").ok_or("array requires n=")?.as_u32()?;
            let step = kw.get("step").ok_or("array requires step=[x,y,z]")?.as_vec3()?;
            upsert_op(doc, FeatureOp::LinearArray { id, source_id, count, step });
        }
        "polar" => {
            let id = pos.first().ok_or("polar requires id")?.as_str()?;
            produced_id = Some(id.clone());
            let source_id = kw.get("src").or_else(|| kw.get("source")).or_else(|| pos.get(1)).ok_or("polar requires src=")?.as_str()?;
            let count = kw.get("n").ok_or("polar requires n=")?.as_u32()?;
            let axis = match kw.get("axis") {
                Some(v) => parse_axis(&v.as_str()?)?,
                None => Axis3::Z,
            };
            let center = get_opt_vec3("at", [0.0, 0.0, 0.0])?;
            upsert_op(doc, FeatureOp::PolarArray { id, source_id, count, axis, center });
        }
        "subdiv" => {
            let id = pos.first().ok_or("subdiv requires id")?.as_str()?;
            produced_id = Some(id.clone());
            let source_id = kw.get("src").or_else(|| kw.get("source")).or_else(|| pos.get(1)).ok_or("subdiv requires src=")?.as_str()?;
            let levels = kw.get("levels").map(|v| v.as_u32()).transpose()?.unwrap_or(1);
            let crease_angle_deg = kw.get("crease").map(|v| v.as_f32()).transpose()?.unwrap_or(42.0);
            upsert_op(doc, FeatureOp::Subdivide { id, source_id, levels, crease_angle_deg });
        }
        "bool" => {
            let id = pos.first().ok_or("bool requires id")?.as_str()?;
            produced_id = Some(id.clone());
            let target_id = kw.get("target").or_else(|| pos.get(1)).ok_or("bool requires target=")?.as_str()?;
            let tool_id = kw.get("tool").or_else(|| pos.get(2)).ok_or("bool requires tool=")?.as_str()?;
            let op_s = kw.get("op").ok_or("bool requires op=")?.as_str()?;
            let op = match op_s.to_ascii_lowercase().as_str() {
                "union" => BooleanKind::Union,
                "subtract" | "cut" => BooleanKind::Subtract,
                "intersect" => BooleanKind::Intersect,
                other => return Err(format!("unknown boolean op '{other}'")),
            };
            upsert_op(doc, FeatureOp::Boolean { id, op, target_id, tool_id, consume_operands: true });
        }
        "sub" | "subtract" | "union" | "intersect" => {
            let id = pos.first().ok_or("boolean op requires id")?.as_str()?;
            produced_id = Some(id.clone());
            let target_id = pos
                .get(1)
                .or_else(|| kw.get("target"))
                .ok_or("boolean op requires target")?
                .as_str()?;
            let tool_id = pos
                .get(2)
                .or_else(|| kw.get("tool"))
                .ok_or("boolean op requires tool")?
                .as_str()?;
            let consume_operands = kw
                .get("consume")
                .map(|v| v.as_f64())
                .transpose()?
                .map(|n| n != 0.0)
                .unwrap_or(true);
            let op = match cmd {
                "union" => BooleanKind::Union,
                "intersect" => BooleanKind::Intersect,
                _ => BooleanKind::Subtract,
            };
            upsert_op(doc, FeatureOp::Boolean { id, op, target_id, tool_id, consume_operands });
        }
        "bevel" => {
            let id = pos
                .first()
                .or_else(|| kw.get("id"))
                .ok_or("bevel requires id")?
                .as_str()?;
            produced_id = Some(id.clone());
            let source_id = pos
                .get(1)
                .or_else(|| kw.get("src"))
                .or_else(|| kw.get("source"))
                .ok_or("bevel requires source")?
                .as_str()?;
            let width = kw
                .get("width")
                .or_else(|| kw.get("w"))
                .map(|v| v.as_f32())
                .transpose()?
                .unwrap_or(2.0);
            let selector = match get_opt_str("selector")?.or(get_opt_str("sel")?) {
                Some(s) => parse_semantic_selector(&s)?,
                None => SemanticSelector::TopRim,
            };
            let segments = kw
                .get("segments")
                .or_else(|| kw.get("segs"))
                .map(|v| v.as_u32())
                .transpose()?
                .unwrap_or(2);
            let consume_source = kw
                .get("consume")
                .map(|v| v.as_f64())
                .transpose()?
                .map(|n| n != 0.0)
                .unwrap_or(true);
            upsert_op(
                doc,
                FeatureOp::MeshBevel {
                    id,
                    source_id,
                    selector,
                    width,
                    segments,
                    consume_source,
                },
            );
        }
        "shell" => {
            let id = pos
                .first()
                .or_else(|| kw.get("id"))
                .ok_or("shell requires id")?
                .as_str()?;
            produced_id = Some(id.clone());
            let source_id = pos
                .get(1)
                .or_else(|| kw.get("src"))
                .or_else(|| kw.get("source"))
                .ok_or("shell requires source")?
                .as_str()?;
            let wall_thickness = kw
                .get("thickness")
                .or_else(|| kw.get("t"))
                .map(|v| v.as_f32())
                .transpose()?
                .unwrap_or(2.4);
            let open_selector = match get_opt_str("open")?.or(get_opt_str("selector")?) {
                Some(s) => parse_semantic_selector(&s)?,
                None => SemanticSelector::Top,
            };
            let consume_source = kw
                .get("consume")
                .map(|v| v.as_f64())
                .transpose()?
                .map(|n| n != 0.0)
                .unwrap_or(true);
            upsert_op(
                doc,
                FeatureOp::MeshShell {
                    id,
                    source_id,
                    open_selector,
                    wall_thickness,
                    consume_source,
                },
            );
        }
        "simplify" | "decimate" => {
            let id = pos
                .first()
                .or_else(|| kw.get("id"))
                .ok_or("simplify requires id")?
                .as_str()?;
            produced_id = Some(id.clone());
            let source_id = match pos
                .get(1)
                .or_else(|| kw.get("src"))
                .or_else(|| kw.get("source"))
            {
                Some(v) => v.as_str()?,
                None => id.clone(),
            };
            let target_ratio = kw
                .get("ratio")
                .or_else(|| kw.get("target_ratio"))
                .map(|v| v.as_f32())
                .transpose()?
                .unwrap_or(0.5);
            let max_error = kw
                .get("err")
                .or_else(|| kw.get("max_error"))
                .map(|v| v.as_f32())
                .transpose()?
                .unwrap_or(0.1);
            let crease_angle_deg = kw
                .get("crease")
                .or_else(|| kw.get("crease_angle_deg"))
                .map(|v| v.as_f32())
                .transpose()?
                .unwrap_or(30.0);
            let preserve_boundaries = kw
                .get("keep_boundary")
                .or_else(|| kw.get("preserve_boundaries"))
                .map(|v| v.as_f64())
                .transpose()?
                .map(|n| n != 0.0)
                .unwrap_or(true);
            let consume_source = kw
                .get("consume")
                .map(|v| v.as_f64())
                .transpose()?
                .map(|n| n != 0.0)
                .unwrap_or(true);
            upsert_op(
                doc,
                FeatureOp::MeshSimplify {
                    id,
                    source_id,
                    target_ratio,
                    max_error,
                    preserve_boundaries,
                    crease_angle_deg,
                    consume_source,
                },
            );
        }
        "node" => {
            let id = pos.first().ok_or("node requires id")?.as_str()?;
            let parent_id = get_opt_str("parent")?;
            let part_id = get_opt_str("part")?;
            let translation = get_opt_vec3("at", [0.0, 0.0, 0.0])?;
            let rotation_deg = get_opt_vec3("rot", [0.0, 0.0, 0.0])?;
            let explode_dir = get_opt_vec3("exp", [0.0, 0.0, 0.0])?;
            let joint = if let Some(ax_s) = get_opt_str("joint")? {
                let axis = parse_axis(&ax_s)?;
                let angle_deg = kw.get("deg").map(|v| v.as_f32()).transpose()?.unwrap_or(0.0);
                let limits_deg = kw.get("lim").map(|v| v.as_vec2()).transpose()?;
                Some(JointSpec::Revolute { axis, pivot: [0.0, 0.0, 0.0], angle_deg, limits_deg })
            } else if let Some(ax_s) = get_opt_str("slide")? {
                let axis = parse_axis(&ax_s)?;
                let travel = kw.get("travel").map(|v| v.as_f32()).transpose()?.unwrap_or(0.0);
                let limits = kw.get("lim").map(|v| v.as_vec2()).transpose()?;
                Some(JointSpec::Prismatic { axis, travel, limits })
            } else {
                None
            };
            let parse_mate_kind = |k: &str| -> Result<MateKind, String> {
                match k.to_ascii_lowercase().as_str() {
                    "point" => Ok(MateKind::Point),
                    "coaxial" => Ok(MateKind::Coaxial),
                    "coplanar" => Ok(MateKind::Coplanar),
                    "flush" => Ok(MateKind::Flush),
                    "concentric_seat" | "seat" | "concentric" => Ok(MateKind::ConcentricSeat),
                    other => Err(format!("unknown mate_kind '{other}' (expected point|coaxial|coplanar|flush|concentric_seat)")),
                }
            };
            let offset_mm = kw
                .get("gap")
                .or_else(|| kw.get("offset"))
                .map(|v| v.as_f32())
                .transpose()?
                .unwrap_or(0.0);
            let explicit_kind = get_opt_str("mate_kind")?;
            let mate = match kw.get("mate") {
                Some(ScriptVal::List(xs)) if xs.len() == 2 || xs.len() == 3 => {
                    let kind = if xs.len() == 3 {
                        parse_mate_kind(&xs[2].as_str()?)?
                    } else if let Some(ref k) = explicit_kind {
                        parse_mate_kind(k)?
                    } else {
                        MateKind::Point
                    };
                    Some(MateConstraint {
                        parent_anchor: xs[0].as_str()?,
                        child_anchor: xs[1].as_str()?,
                        kind,
                        offset_mm,
                    })
                }
                Some(_) => return Err("mate must be [parent_anchor, child_anchor] or [parent_anchor, child_anchor, kind]".to_string()),
                None => None,
            };
            let coupling = if let Some(driver_node_id) = get_opt_str("driver")? {
                let ratio = kw.get("ratio").map(|v| v.as_f32()).transpose()?.unwrap_or(1.0);
                let offset = kw.get("couple_offset").map(|v| v.as_f32()).transpose()?.unwrap_or(0.0);
                Some(JointCoupling { driver_node_id, ratio, offset })
            } else {
                None
            };
            upsert_node(
                doc,
                AssemblyNode {
                    id, parent_id, part_id, translation, rotation_deg,
                    scale: [1.0, 1.0, 1.0], joint, mate, coupling, relational: None, explode_dir,
                },
            );
        }
        other => return Err(format!("unknown MechScript command '{other}'")),
    }
    Ok(produced_id)
}

fn exec_block(
    lines: &[&str],
    doc: &mut AssetDocument,
    val_vars: &mut HashMap<String, ScriptVal>,
    macros: &HashMap<String, MacroDef>,
    depth: usize,
    budget: &mut EvalBudget,
) -> Result<(), String> {
    if depth > 16 {
        return Err("block/macro nesting depth exceeded (max 16)".to_string());
    }
    let mut i = 0usize;
    while i < lines.len() {
        let line = lines[i];
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            i += 1;
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("for ") {
            let header = rest.strip_suffix(':').ok_or_else(|| format!("for loop missing ':' at line {}", i + 1))?;
            let parts: Vec<&str> = header.split(" in ").collect();
            if parts.len() != 2 {
                return Err(format!("invalid for syntax at line {}", i + 1));
            }
            let var_name = parts[0].trim().to_string();
            let range_parts: Vec<&str> = parts[1].trim().split("..").collect();
            if range_parts.len() != 2 {
                return Err(format!("for range must be start..end at line {}", i + 1));
            }
            let start = eval_expr(range_parts[0], val_vars)?.as_f64()?.round() as i64;
            let end = eval_expr(range_parts[1], val_vars)?.as_f64()?.round() as i64;
            let iters = end.saturating_sub(start);
            if iters > MAX_LOOP_ITERS {
                return Err(format!(
                    "for loop iteration count {iters} exceeds max {MAX_LOOP_ITERS} at line {}",
                    i + 1
                ));
            }
            let base_indent = line.len() - line.trim_start().len();

            let mut body: Vec<&str> = Vec::new();
            i += 1;
            while i < lines.len() {
                let bl = lines[i];
                let bt = bl.trim();
                if bt.is_empty() || bt.starts_with('#') {
                    i += 1;
                    continue;
                }
                let ind = bl.len() - bl.trim_start().len();
                if ind > base_indent {
                    body.push(bl);
                    i += 1;
                } else {
                    break;
                }
            }
            let prev_val = val_vars.get(&var_name).cloned();
            let mut loop_res = Ok(());
            for k in start..end {
                if let Err(e) = budget.tick_stmt() {
                    loop_res = Err(e);
                    break;
                }
                val_vars.insert(var_name.clone(), ScriptVal::Num(k as f64));
                if let Err(e) = exec_block(&body, doc, val_vars, macros, depth + 1, budget) {
                    loop_res = Err(e);
                    break;
                }
            }
            match prev_val {
                Some(v) => {
                    val_vars.insert(var_name, v);
                }
                None => {
                    val_vars.remove(&var_name);
                }
            }
            loop_res?;
            continue;
        }
        exec_stmt(trimmed, doc, val_vars, macros, depth, budget)?;
        i += 1;
    }
    Ok(())
}

/// Evaluates a MechScript v2 snippet incrementally onto `doc` and persistent `env` (vars + macros).

fn join_multiline_statements(script: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut buf = String::new();
    let mut depth: i32 = 0;
    for raw in script.lines() {
        let mut in_str: Option<char> = None;
        let mut escaped = false;
        let mut code_end = raw.len();
        for (idx, ch) in raw.char_indices() {
            if let Some(q) = in_str {
                if escaped {
                    escaped = false;
                } else if ch == '\\' {
                    escaped = true;
                } else if ch == q {
                    in_str = None;
                }
                continue;
            }
            match ch {
                '"' | '\'' => in_str = Some(ch),
                '#' => {
                    code_end = idx;
                    break;
                }
                '(' | '[' | '{' => depth += 1,
                ')' | ']' | '}' => depth -= 1,
                _ => {}
            }
        }
        let clean = &raw[..code_end];
        if buf.is_empty() {
            if depth > 0 {
                buf.push_str(clean.trim_end());
            } else {
                out.push(raw.to_string());
            }
        } else {
            let t = clean.trim();
            if !t.is_empty() {
                if !buf.ends_with('(') && !buf.ends_with('[') && !buf.ends_with('{') {
                    buf.push(' ');
                }
                buf.push_str(t);
            }
            if depth <= 0 {
                depth = 0;
                out.push(std::mem::take(&mut buf));
            }
        }
    }
    if !buf.is_empty() {
        out.push(buf);
    }
    out
}

pub fn eval_mechscript_env(
    script: &str,
    doc: &mut AssetDocument,
    env: &mut ScriptEnv,
) -> Result<(), String> {
    let mut val_vars: HashMap<String, ScriptVal> = env.extra_vars.clone();
    for (k, &v) in &env.vars {
        val_vars.insert(k.clone(), ScriptVal::Num(v));
    }

    let joined_lines: Vec<String> = join_multiline_statements(script);
    let lines: Vec<&str> = joined_lines.iter().map(|s| s.as_str()).collect();
    let mut exec_lines: Vec<&str> = Vec::new();
    let mut i = 0usize;
    while i < lines.len() {
        let line = lines[i];
        let base_indent = line.len() - line.trim_start().len();
        let trimmed = line.trim();
        if base_indent == 0 {
            if let Some(rest) = trimmed.strip_prefix("def ") {
                let header = rest.strip_suffix(':').ok_or_else(|| format!("def missing ':' at line {}", i + 1))?;
                let open = header.find('(').ok_or_else(|| format!("def missing '(' at line {}", i + 1))?;
                let close = header.rfind(')').ok_or_else(|| format!("def missing ')' at line {}", i + 1))?;
                if close < open {
                    return Err(format!("def has ')' before '(' at line {}", i + 1));
                }
                let mname = header[..open].trim().to_string();
                if mname.is_empty() {
                    return Err(format!("def missing macro name at line {}", i + 1));
                }
                let params: Vec<String> = header[open + 1..close]
                    .split(',')
                    .map(|p| p.trim().to_string())
                    .filter(|p| !p.is_empty())
                    .collect();
                let mut body = Vec::new();
                i += 1;
                while i < lines.len() {
                    let bl = lines[i];
                    let bt = bl.trim();
                    if bt.is_empty() || bt.starts_with('#') {
                        i += 1;
                        continue;
                    }
                    let ind = bl.len() - bl.trim_start().len();
                    if ind > base_indent {
                        body.push(bl.to_string());
                        i += 1;
                    } else {
                        break;
                    }
                }
                env.macros.insert(mname, MacroDef { params, body });
                continue;
            }
        }
        exec_lines.push(line);
        i += 1;
    }

    let mut budget = EvalBudget::default();
    exec_block(&exec_lines, doc, &mut val_vars, &env.macros, 0, &mut budget)?;

    env.vars.clear();
    env.extra_vars.clear();
    for (k, v) in val_vars {
        if let ScriptVal::Num(n) = v {
            env.vars.insert(k, n);
        } else {
            env.extra_vars.insert(k, v);
        }
    }
    Ok(())
}

/// Backwards-compatible wrapper for callers without persistent macro storage.
pub fn eval_mechscript(
    script: &str,
    doc: &mut AssetDocument,
    vars: &mut HashMap<String, f64>,
) -> Result<(), String> {
    let mut env = ScriptEnv {
        vars: vars.clone(),
        ..ScriptEnv::default()
    };
    eval_mechscript_env(script, doc, &mut env)?;
    *vars = env.vars;
    Ok(())
}
