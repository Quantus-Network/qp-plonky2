//! Bridge generator for the recorded leaf circuit (PLAN.md Step 9d).
//!
//! `Generated/LeafCircuit.lean` (Step 9b) proves the meaning of each of the gadget calls
//! `build_leaf_constraints` made. This module walks the recorded call sequence once more,
//! checking each call against the role it must play in `wormhole/circuit/src/circuit.rs`
//! (which named targets it reads, which constants, how the outputs chain), and renders
//! `formal/Plonky2Bridge/Generated/Leaf.lean`: the `LeafPublic` / `LeafWitness` read off the
//! wiring and `sound : Satisfies → Poseidon2Rows perm → Rleaf (spongeRO perm) (pub a) (wit a)`,
//! assembled from the lemmas of `Plonky2Bridge/Leaf.lean`.
//!
//! The walk is a structural check as much as a generator: a leaf circuit whose gadget
//! sequence drifts from the shape below fails here with the offending call.

use core::fmt::Write as _;
use std::collections::BTreeSet;

use plonky2::field::types::PrimeField64;
use plonky2::iop::target::Target;

use crate::circuit::lean_target;
use crate::gadget::{Call, Fact};
use crate::trace::{check_verifiers, load, traces_dir, LoadedTrace};

/// The leaf public-input layout (`qp-wormhole-inputs`).
mod layout {
    pub const LEAF_PI_LEN: usize = 11;
    pub const ASSET_ID: usize = 0;
    pub const NULLIFIER: usize = 1;
    pub const BLOCK_HASH: usize = 5;
    pub const BLOCK_NUMBER: usize = 9;
    pub const INPUT_AMOUNT: usize = 10;
}

const MAX_DEPTH: usize = 16;

/// A `(sub, mul, connect-to-zero)` triple: `(x - y) * flag = 0`.
#[derive(Clone, Copy, Debug)]
struct Gate {
    sub: usize,
    mul: usize,
    zero: usize,
}

/// For one limb of a Merkle level: `select(lo, c1, c0)`, `select(lo, c3, c2)`,
/// `select(hi, m23, m01)`, and `connect(chosen, cur)`.
#[derive(Clone, Copy, Debug)]
struct LimbSelect {
    sel_01: usize,
    sel_23: usize,
    sel_hi: usize,
    connect: usize,
}

#[derive(Debug)]
struct Level {
    pos_bits: [Target; 2],
    children: [[Target; 4]; 4],
    limb_selects: [LimbSelect; 4],
    hash: usize,
    /// `next_j = select(active[i], hash_j, cur_j)`.
    next: [usize; 4],
    cur: [Target; 4],
    next_out: [Target; 4],
}

#[derive(Debug)]
pub struct Shape {
    calls: Vec<Call>,
    /// `(target, value)` in the order of the export's `constants` (the `k{i}` of
    /// `leafCircuit_consts`).
    constants: Vec<(Target, u64)>,
    pis: Vec<Target>,
    secret: [Target; 4],
    transfer_count: [Target; 2],
    to_account: [Target; 4],
    root_hash: [Target; 4],
    active: [Target; MAX_DEPTH],
    header_parent_hash: [Target; 4],
    header_state_root: [Target; 4],
    header_extrinsics_root: [Target; 4],
    header_zk_tree_root: [Target; 4],
    header_digest: Vec<Target>,
    active_bool: [usize; MAX_DEPTH],
    pos_bool: [[usize; 2]; MAX_DEPTH],
    wa_hash: (usize, usize),
    wa_connect: [usize; 4],
    /// `range_check 32` on `tc0, tc1, asset_id, input_amount`.
    range32: [usize; 4],
    leaf_hash: usize,
    leaf_out: [Target; 4],
    /// For `i in 1..MAX_DEPTH`: `(and(active[i-1], active[i]), connect(·, active[i]))`.
    monotonic: [(usize, usize); MAX_DEPTH - 1],
    levels: Vec<Level>,
    bn_range: usize,
    secret_connect: [usize; 4],
    tc_connect: [usize; 2],
    account_connect: [usize; 4],
    zk_connect: [usize; 4],
    dummy_eq: [usize; 4],
    /// `and(e0, e1)`, `and(e2, e3)`, `and(·, ·)`.
    dummy_and: [usize; 3],
    dummy_sub: usize,
    /// `mul(is_dummy, input_amount)` and its `connect` to zero.
    dummy_input_mul: usize,
    dummy_input_zero: usize,
    null_hash: (usize, usize),
    null_bind: [Gate; 4],
    header_hash: usize,
    header_bind: [Gate; 4],
    root_bind: [Gate; 4],
}

struct Cursor<'a> {
    calls: &'a [Call],
    k: usize,
}

impl Cursor<'_> {
    fn expect<T>(
        &mut self,
        what: &str,
        f: impl Fn(&Fact) -> Option<T>,
    ) -> Result<(usize, T), String> {
        let k = self.k;
        let call = self
            .calls
            .get(k)
            .ok_or_else(|| format!("call {k}: expected {what}, but the trace ends"))?;
        self.k += 1;
        f(&call.fact)
            .map(|v| (k, v))
            .ok_or_else(|| format!("call {k}: expected {what}, got {:?}", call.fact))
    }

    fn select(
        &mut self,
        b: Target,
        x: Target,
        y: Target,
        what: &str,
    ) -> Result<(usize, Target), String> {
        self.expect(&format!("select for {what}"), |f| match *f {
            Fact::Select {
                b: b1,
                x: x1,
                y: y1,
                out,
            } if b1 == b && x1 == x && y1 == y => Some(out),
            _ => None,
        })
    }

    fn and(&mut self, b1: Target, b2: Target, what: &str) -> Result<(usize, Target), String> {
        self.expect(&format!("and for {what}"), |f| match *f {
            Fact::And { b1: x, b2: y, out } if x == b1 && y == b2 => Some(out),
            _ => None,
        })
    }

    fn sub(&mut self, x: Target, y: Target, what: &str) -> Result<(usize, Target), String> {
        self.expect(&format!("sub for {what}"), |f| match *f {
            Fact::Sub { x: x1, y: y1, out } if x1 == x && y1 == y => Some(out),
            _ => None,
        })
    }

    fn mul(&mut self, x: Target, y: Target, what: &str) -> Result<(usize, Target), String> {
        self.expect(&format!("mul for {what}"), |f| match *f {
            Fact::Mul { x: x1, y: y1, out } if x1 == x && y1 == y => Some(out),
            _ => None,
        })
    }

    fn is_equal(&mut self, x: Target, y: Target, what: &str) -> Result<(usize, Target), String> {
        self.expect(&format!("is_equal for {what}"), |f| match *f {
            Fact::IsEqual {
                x: x1,
                y: y1,
                equal,
                ..
            } if x1 == x && y1 == y => Some(equal),
            _ => None,
        })
    }

    fn connect(&mut self, x: Target, y: Target, what: &str) -> Result<usize, String> {
        self.expect(&format!("connect for {what}"), |f| match *f {
            Fact::Connect { x: x1, y: y1 } if x1 == x && y1 == y => Some(()),
            _ => None,
        })
        .map(|(k, ())| k)
    }

    fn range_check(&mut self, x: Target, bits: usize, what: &str) -> Result<usize, String> {
        self.expect(&format!("range_check {bits} for {what}"), |f| match *f {
            Fact::RangeCheck { x: x1, bits: b } if x1 == x && b == bits => Some(()),
            _ => None,
        })
        .map(|(k, ())| k)
    }

    fn assert_bool(&mut self, b: Target, what: &str) -> Result<usize, String> {
        self.expect(&format!("assert_bool for {what}"), |f| match *f {
            Fact::AssertBool { b: b1 } if b1 == b => Some(()),
            _ => None,
        })
        .map(|(k, ())| k)
    }

    fn poseidon2(&mut self, inputs: &[Target], what: &str) -> Result<(usize, [Target; 4]), String> {
        self.expect(&format!("poseidon2 for {what}"), |f| match f {
            Fact::Poseidon2 { rows, inputs: i } if i == inputs => {
                let last = *rows.last()?;
                Some([12, 13, 14, 15].map(|col| Target::wire(last, col)))
            }
            _ => None,
        })
    }

    /// `(x - y) * flag` connected to zero.
    fn gate(
        &mut self,
        x: Target,
        y: Target,
        flag: Target,
        zero: Target,
        what: &str,
    ) -> Result<Gate, String> {
        let (sub, diff) = self.sub(x, y, what)?;
        let (mul, prod) = self.mul(diff, flag, what)?;
        let zero = self.connect(prod, zero, what)?;
        Ok(Gate { sub, mul, zero })
    }
}

struct Consts {
    zero: Target,
    one: Target,
}

fn arr4(v: &[Target]) -> Result<[Target; 4], String> {
    <[Target; 4]>::try_from(v).map_err(|_| format!("expected 4 targets, found {}", v.len()))
}

impl Shape {
    pub fn read(t: &LoadedTrace) -> Result<Shape, String> {
        // The leaf is the base of the recursion: no `verify_proof` gadgets.
        check_verifiers(t, "", &[])?;
        let named = |name: &str| -> Result<&Vec<Target>, String> {
            t.ex.named
                .iter()
                .find(|(n, _)| n == name)
                .map(|(_, ts)| ts)
                .ok_or_else(|| format!("trace has no named targets {name:?}"))
        };
        let named4 = |name: &str| -> Result<[Target; 4], String> { arr4(named(name)?) };
        let pis = t.ex.public_inputs.clone();
        if pis.len() != layout::LEAF_PI_LEN {
            return Err(format!("expected 11 public inputs, found {}", pis.len()));
        }
        let secret = named4("secret")?;
        let transfer_count = <[Target; 2]>::try_from(named("transfer_count")?.as_slice())
            .map_err(|_| "transfer_count is not 2 targets".to_string())?;
        let to_account = named4("to_account")?;
        let account_id = named4("account_id")?;
        let root_hash = named4("root_hash")?;
        let active = <[Target; MAX_DEPTH]>::try_from(named("active")?.as_slice())
            .map_err(|_| format!("active is not {MAX_DEPTH} targets"))?;
        let raw_pos_bits = named("pos_bits")?;
        if raw_pos_bits.len() != MAX_DEPTH * 2 {
            return Err(format!(
                "expected {} pos_bits, found {}",
                MAX_DEPTH * 2,
                raw_pos_bits.len()
            ));
        }
        let pos_bits: [[Target; 2]; MAX_DEPTH] =
            core::array::from_fn(|i| [raw_pos_bits[2 * i], raw_pos_bits[2 * i + 1]]);
        let mut children = Vec::with_capacity(MAX_DEPTH);
        for i in 0..MAX_DEPTH {
            let level_children = named(&format!("children_{i}"))?;
            if level_children.len() != 16 {
                return Err(format!(
                    "children_{i} is not 16 targets, found {}",
                    level_children.len()
                ));
            }
            children.push([
                arr4(&level_children[0..4])?,
                arr4(&level_children[4..8])?,
                arr4(&level_children[8..12])?,
                arr4(&level_children[12..16])?,
            ]);
        }
        let header_parent_hash = named4("header_parent_hash")?;
        let header_state_root = named4("header_state_root")?;
        let header_extrinsics_root = named4("header_extrinsics_root")?;
        let header_zk_tree_root = named4("header_zk_tree_root")?;
        let header_digest = named("header_digest")?.clone();

        let constants: Vec<(Target, u64)> =
            t.ex.constants
                .iter()
                .map(|(x, v)| (*x, v.to_canonical_u64()))
                .collect();
        let const_target = |v: u64| -> Result<Target, String> {
            let hits: Vec<Target> = constants
                .iter()
                .filter(|(_, c)| *c == v)
                .map(|(x, _)| *x)
                .collect();
            match hits.as_slice() {
                [x] => Ok(*x),
                _ => Err(format!(
                    "expected exactly one constant target = {v}, found {}",
                    hits.len()
                )),
            }
        };
        let const_value = |x: Target| -> Result<u64, String> {
            constants
                .iter()
                .find(|(c, _)| *c == x)
                .map(|(_, v)| *v)
                .ok_or_else(|| format!("{} is not a constant target", lean_target(x)))
        };
        // The salts must be the `string_to_felts` encodings `WormholeSpec.wormholeSalt` /
        // `nullifierSalt` are defined as; `WA_of_hashes` / `Null_of_hashes` are stated on them.
        let check_salt = |name: &str, salt: &[u8; 8], inputs: &[Target]| -> Result<(), String> {
            let expected = [
                u64::from(u32::from_le_bytes([salt[0], salt[1], salt[2], salt[3]])),
                u64::from(u32::from_le_bytes([salt[4], salt[5], salt[6], salt[7]])),
                1,
            ];
            let found = [
                const_value(inputs[0])?,
                const_value(inputs[1])?,
                const_value(inputs[2])?,
            ];
            if found != expected {
                return Err(format!(
                    "{name} salt is {found:?}, but WormholeSpec defines it as {expected:?}"
                ));
            }
            Ok(())
        };
        let k = Consts {
            zero: const_target(0)?,
            one: const_target(1)?,
        };

        let mut c = Cursor {
            calls: &t.calls,
            k: 0,
        };

        // ZkMerkleProofData::new: booleanity of `active` and `pos_bits`.
        let mut active_bool = [0; MAX_DEPTH];
        for i in 0..MAX_DEPTH {
            active_bool[i] = c.assert_bool(active[i], &format!("active[{i}]"))?;
        }
        let mut pos_bool = [[0; 2]; MAX_DEPTH];
        for i in 0..MAX_DEPTH {
            pos_bool[i][0] = c.assert_bool(pos_bits[i][0], &format!("pos_bits[{i}][0]"))?;
            pos_bool[i][1] = c.assert_bool(pos_bits[i][1], &format!("pos_bits[{i}][1]"))?;
        }

        // UnspendableAccount: `H(H(salt ‖ secret))` connected to `account_id`.
        let (wa1, (wa_inputs, wa_mid)) =
            c.expect("the wormhole-address salt hash", |f| match f {
                Fact::Poseidon2 { rows, inputs } if inputs.len() == 7 => {
                    let last = *rows.last()?;
                    Some((
                        inputs.clone(),
                        [12, 13, 14, 15].map(|col| Target::wire(last, col)),
                    ))
                }
                _ => None,
            })?;
        check_salt("wormhole-address", b"wormhole", &wa_inputs)?;
        let wa_secret = arr4(&wa_inputs[3..])?;
        let (wa2, wa_out) = c.poseidon2(&wa_mid, "the wormhole-address outer hash")?;
        let mut wa_connect = [0; 4];
        for j in 0..4 {
            wa_connect[j] = c.connect(wa_out[j], account_id[j], "account_id")?;
        }

        // ZkLeaf::collect_32_bit_targets, then the leaf hash.
        let (leaf_tc, range32, leaf_hash, leaf_out) = {
            let (r0, tc0) = c.expect("range_check 32 of transfer_count[0]", |f| match *f {
                Fact::RangeCheck { x, bits: 32 } => Some(x),
                _ => None,
            })?;
            let (r1, tc1) = c.expect("range_check 32 of transfer_count[1]", |f| match *f {
                Fact::RangeCheck { x, bits: 32 } => Some(x),
                _ => None,
            })?;
            let r2 = c.range_check(pis[layout::ASSET_ID], 32, "asset_id")?;
            let r3 = c.range_check(pis[layout::INPUT_AMOUNT], 32, "input_amount")?;
            let mut inputs = to_account.to_vec();
            inputs.extend([tc0, tc1, pis[layout::ASSET_ID], pis[layout::INPUT_AMOUNT]]);
            let (kh, out) = c.poseidon2(&inputs, "the leaf hash")?;
            ([tc0, tc1], [r0, r1, r2, r3], kh, out)
        };

        // ZkMerkleProofData::constraints: monotonic active flags.
        let mut monotonic = [(0, 0); MAX_DEPTH - 1];
        for i in 1..MAX_DEPTH {
            let w = format!("monotonic active[{i}]");
            let (k_and, prev_and_curr) = c.and(active[i - 1], active[i], &w)?;
            let k_conn = c.connect(prev_and_curr, active[i], &w)?;
            monotonic[i - 1] = (k_and, k_conn);
        }

        // ZkMerkleProofData::constraints: 16 witnessed-children levels.
        let mut levels = Vec::with_capacity(MAX_DEPTH);
        let mut cur = leaf_out;
        for (i, ch) in children.into_iter().enumerate() {
            let [pos_lo, pos_hi] = pos_bits[i];
            let mut limb_selects = [LimbSelect {
                sel_01: 0,
                sel_23: 0,
                sel_hi: 0,
                connect: 0,
            }; 4];
            for e in 0..4 {
                let w = format!("level {i} limb {e}");
                let (sel_01, m01) = c.select(pos_lo, ch[1][e], ch[0][e], &format!("{w} lo 01"))?;
                let (sel_23, m23) = c.select(pos_lo, ch[3][e], ch[2][e], &format!("{w} lo 23"))?;
                let (sel_hi, chosen) = c.select(pos_hi, m23, m01, &format!("{w} hi"))?;
                let connect = c.connect(chosen, cur[e], &format!("{w} child"))?;
                limb_selects[e] = LimbSelect {
                    sel_01,
                    sel_23,
                    sel_hi,
                    connect,
                };
            }
            let mut inputs = Vec::with_capacity(16);
            for child in ch {
                inputs.extend(child);
            }
            let (hash, hout) = c.poseidon2(&inputs, &format!("level {i} node hash"))?;
            let mut next = [0; 4];
            let mut next_out = [k.zero; 4];
            for j in 0..4 {
                let (kk, o) = c.select(
                    active[i],
                    hout[j],
                    cur[j],
                    &format!("level {i} active limb {j}"),
                )?;
                next[j] = kk;
                next_out[j] = o;
            }
            levels.push(Level {
                pos_bits: [pos_lo, pos_hi],
                children: ch,
                limb_selects,
                hash,
                next,
                cur,
                next_out,
            });
            cur = next_out;
        }

        // BlockHeader::circuit_without_hash_binding.
        let bn_range = c.range_check(pis[layout::BLOCK_NUMBER], 32, "block_number")?;

        // connect_shared_targets.
        let mut secret_connect = [0; 4];
        for j in 0..4 {
            secret_connect[j] = c.connect(secret[j], wa_secret[j], "secret")?;
        }
        let mut tc_connect = [0; 2];
        for j in 0..2 {
            tc_connect[j] = c.connect(transfer_count[j], leaf_tc[j], "transfer_count")?;
        }
        let mut account_connect = [0; 4];
        for j in 0..4 {
            account_connect[j] = c.connect(account_id[j], to_account[j], "to_account")?;
        }
        let mut zk_connect = [0; 4];
        for j in 0..4 {
            zk_connect[j] = c.connect(header_zk_tree_root[j], root_hash[j], "zk_tree_root")?;
        }

        // Dummy detection and burn constraint.
        let mut dummy_eq = [0; 4];
        let mut de = [k.zero; 4];
        for j in 0..4 {
            let (kk, flag) = c.is_equal(pis[layout::BLOCK_HASH + j], k.zero, "block_hash == 0")?;
            dummy_eq[j] = kk;
            de[j] = flag;
        }
        let (ka, fa) = c.and(de[0], de[1], "dummy and(e0, e1)")?;
        let (kb, fb) = c.and(de[2], de[3], "dummy and(e2, e3)")?;
        let (kc, is_dummy) = c.and(fa, fb, "is_dummy")?;
        let (dummy_sub, not_dummy) = c.sub(k.one, is_dummy, "is_not_dummy = 1 - is_dummy")?;
        let (dummy_input_mul, dummy_input) = c.mul(
            is_dummy,
            pis[layout::INPUT_AMOUNT],
            "is_dummy * input_amount",
        )?;
        let dummy_input_zero = c.connect(dummy_input, k.zero, "is_dummy * input_amount == 0")?;

        // Nullifier double hash and conditional binding.
        let (n1, (null_salt, null_mid)) = c.expect("the nullifier salt hash", |f| match f {
            Fact::Poseidon2 { rows, inputs }
                if inputs.len() == 9
                    && inputs[3..7] == secret[..]
                    && inputs[7..9] == transfer_count[..] =>
            {
                let last = *rows.last()?;
                Some((
                    [inputs[0], inputs[1], inputs[2]],
                    [12, 13, 14, 15].map(|col| Target::wire(last, col)),
                ))
            }
            _ => None,
        })?;
        check_salt("nullifier", b"~nullif~", &null_salt)?;
        let (n2, null_out) = c.poseidon2(&null_mid, "the nullifier outer hash")?;
        let mut null_bind = [Gate {
            sub: 0,
            mul: 0,
            zero: 0,
        }; 4];
        for j in 0..4 {
            null_bind[j] = c.gate(
                pis[layout::NULLIFIER + j],
                null_out[j],
                not_dummy,
                k.zero,
                "nullifier binding",
            )?;
        }

        // Block header hash and conditional binding.
        let mut header_inputs = Vec::with_capacity(45);
        header_inputs.extend(header_parent_hash);
        header_inputs.push(pis[layout::BLOCK_NUMBER]);
        header_inputs.extend(header_state_root);
        header_inputs.extend(header_extrinsics_root);
        header_inputs.extend(header_zk_tree_root);
        header_inputs.extend(header_digest.iter().copied());
        let (header_hash, header_out) = c.poseidon2(&header_inputs, "the block-header hash")?;
        let mut header_bind = [Gate {
            sub: 0,
            mul: 0,
            zero: 0,
        }; 4];
        for j in 0..4 {
            header_bind[j] = c.gate(
                pis[layout::BLOCK_HASH + j],
                header_out[j],
                not_dummy,
                k.zero,
                "block_hash binding",
            )?;
        }

        // Conditional Merkle root binding.
        let mut root_bind = [Gate {
            sub: 0,
            mul: 0,
            zero: 0,
        }; 4];
        for j in 0..4 {
            root_bind[j] = c.gate(cur[j], root_hash[j], not_dummy, k.zero, "root binding")?;
        }

        if c.k != t.calls.len() {
            return Err(format!(
                "{} trailing calls after the root binding",
                t.calls.len() - c.k
            ));
        }

        Ok(Shape {
            calls: t.calls.clone(),
            constants,
            pis,
            secret,
            transfer_count,
            to_account,
            root_hash,
            active,
            header_parent_hash,
            header_state_root,
            header_extrinsics_root,
            header_zk_tree_root,
            header_digest,
            active_bool,
            pos_bool,
            wa_hash: (wa1, wa2),
            wa_connect,
            range32,
            leaf_hash,
            leaf_out,
            monotonic,
            levels,
            bn_range,
            secret_connect,
            tc_connect,
            account_connect,
            zk_connect,
            dummy_eq,
            dummy_and: [ka, kb, kc],
            dummy_sub,
            dummy_input_mul,
            dummy_input_zero,
            null_hash: (n1, n2),
            null_bind,
            header_hash,
            header_bind,
            root_bind,
        })
    }

    fn fact(&self, k: usize) -> &Fact {
        &self.calls[k].fact
    }

    /// The `k{i}` constant equations rewriting every constant target the fact mentions.
    fn const_rewrites(&self, k: usize) -> Vec<String> {
        let mut seen = BTreeSet::new();
        let mut out = Vec::new();
        for t in self.fact(k).named() {
            if let Some(i) = self.constants.iter().position(|(c, _)| *c == t) {
                if seen.insert(i) {
                    out.push(format!("k{i}"));
                }
            }
        }
        out
    }

    /// `have f{k} := leafCircuit_f{k} …` with its constants rewritten in.
    fn have_fact(&self, o: &mut String, k: usize) {
        let args = if self.fact(k).is_poseidon2() {
            "perm a h hp"
        } else {
            "a h"
        };
        let _ = writeln!(o, "  have f{k} := leafCircuit_f{k} {args}");
        let rw = self.const_rewrites(k);
        if !rw.is_empty() {
            let _ = writeln!(o, "  rw [{}] at f{k}", rw.join(", "));
        }
    }
}

fn a(t: Target) -> String {
    format!("a ({})", lean_target(t))
}

fn d4(ts: &[Target]) -> String {
    format!(
        "D4 ({})",
        ts.iter().map(|t| a(*t)).collect::<Vec<_>>().join(") (")
    )
}

fn val(t: Target) -> String {
    format!("({}).val", a(t))
}

fn level_term(lv: &Level) -> String {
    format!(
        "levelOfChildren ({}) ({}) ({}) ({}) ({}) ({})",
        a(lv.pos_bits[0]),
        a(lv.pos_bits[1]),
        d4(&lv.children[0]),
        d4(&lv.children[1]),
        d4(&lv.children[2]),
        d4(&lv.children[3]),
    )
}

/// Render the bridge module for the recorded leaf circuit.
pub fn render(shape: &Shape) -> String {
    let pis = &shape.pis;
    let mut o = String::new();
    macro_rules! w {
        ($($arg:tt)*) => { writeln!(o, $($arg)*).unwrap() }
    }

    w!("/-");
    w!("  AUTO-GENERATED by `constraint-exporter` (`src/leaf.rs`) from the recorded leaf circuit");
    w!("  trace `leaf_circuit.json`. Do not edit; regenerate with");
    w!("  `cargo run -p qp-plonky2-constraint-exporter --bin export-constraints`.");
    w!("");
    w!("  Step 9d — `Generated/LeafCircuit.lean` proves, from `Satisfies` on the wiring the real");
    w!(
        "  `CircuitBuilder` emitted plus `Poseidon2Rows perm`, the meaning of each of the {} gadget",
        shape.calls.len()
    );
    w!("  calls `build_leaf_constraints` made. This module reads `LeafPublic` off the 11 public");
    w!("  inputs and `LeafWitness` off the named witness targets, and assembles `Rleaf` from the");
    w!("  lemmas of `Plonky2Bridge/Leaf.lean`: the wormhole address and nullifier double hashes,");
    w!("  the leaf hash, the monotonic `active` flags, the sixteen witnessed-children Merkle");
    w!("  levels (`gatedWalk` = `computeRoot` over the first `activeDepth` levels), the dummy");
    w!("  flag, the dummy burn constraint `is_dummy * input_amount = 0` and the");
    w!("  `is_not_dummy`-gated bindings. The salts the circuit bakes in are checked by the");
    w!("  exporter against the spec's `wormholeSalt` / `nullifierSalt` encodings, which the hash");
    w!("  lemmas are stated on.");
    w!("-/");
    w!("import Plonky2Bridge.Leaf");
    w!("import Plonky2Bridge.LeafBuild");
    w!("import Plonky2Spec.Generated.LeafCircuit");
    w!("");
    w!("namespace Plonky2Bridge.LeafCircuit");
    w!("");
    w!("open Plonky2Spec (IsBool IsEqual bselect band rangeCheck)");
    w!("open Plonky2Spec.Wiring");
    w!("open Plonky2Spec.Generated");
    w!("open Plonky2Spec.Poseidon2 (St)");
    w!("open Plonky2Spec.Sponge (spongeHash)");
    w!("open Plonky2Bridge.Leaf");
    w!("open WormholeSpec (Digest LeafPublic LeafWitness MerkleLevel Rleaf goldilocks stepUp");
    w!("  computeRoot headerPreimage)");
    w!("");
    w!("variable {{p : ℕ}} [Fact p.Prime]");
    w!("");
    w!("set_option linter.unusedSimpArgs false");
    w!("");
    w!("/-! ### Reading the spec objects off the wiring -/");
    w!("");
    w!("/-- The leaf public inputs, decoded through `.val`. -/");
    w!("noncomputable def pub (a : Assignment p) : LeafPublic :=");
    w!("  {{ assetId := {},", val(pis[layout::ASSET_ID]));
    w!(
        "    nullifier := {},",
        d4(&pis[layout::NULLIFIER..layout::NULLIFIER + 4])
    );
    w!(
        "    blockHash := {},",
        d4(&pis[layout::BLOCK_HASH..layout::BLOCK_HASH + 4])
    );
    w!(
        "    blockNumber := {}, inputAmount := {} }}",
        val(pis[layout::BLOCK_NUMBER]),
        val(pis[layout::INPUT_AMOUNT])
    );
    w!("");
    w!("/-- The sixteen `active` flag targets, in level order. -/");
    w!("def actives (a : Assignment p) : List (ZMod p) :=");
    w!(
        "  [{}]",
        shape
            .active
            .iter()
            .map(|t| a(*t))
            .collect::<Vec<_>>()
            .join(", ")
    );
    w!("");
    w!("/-- The sixteen recorded Merkle levels, decoded from `pos_bits` and `children_i`. -/");
    w!("noncomputable def levels (a : Assignment p) : List MerkleLevel :=");
    w!(
        "  [{}]",
        shape
            .levels
            .iter()
            .map(level_term)
            .collect::<Vec<_>>()
            .join(",\n   ")
    );
    w!("");
    w!("/-- The leaf witness, decoded through `.val`: the named witness targets, the block-header");
    w!("    fields and the first `activeDepth` recorded levels. -/");
    w!("noncomputable def wit (a : Assignment p) : LeafWitness :=");
    w!("  {{ secret := {},", d4(&shape.secret));
    w!(
        "    transferCount := [{}, {}],",
        val(shape.transfer_count[0]),
        val(shape.transfer_count[1])
    );
    w!("    toAccount := {},", d4(&shape.to_account));
    w!("    parentHash := {},", d4(&shape.header_parent_hash));
    w!("    stateRoot := {},", d4(&shape.header_state_root));
    w!(
        "    extrinsicsRoot := {},",
        d4(&shape.header_extrinsics_root)
    );
    w!("    zkTreeRoot := {},", d4(&shape.header_zk_tree_root));
    w!(
        "    digestLogs := [{}],",
        shape
            .header_digest
            .iter()
            .map(|t| val(*t))
            .collect::<Vec<_>>()
            .join(", ")
    );
    w!("    depth := activeDepth (actives a),");
    w!("    levels := (levels a).take (activeDepth (actives a)),");
    w!("    rootHash := {} }}", d4(&shape.root_hash));
    w!("");
    w!("/-! ### The relation -/");
    w!("");
    w!("set_option maxHeartbeats 4000000 in");
    w!("/-- **The recorded leaf circuit satisfies `Rleaf`.** Every satisfying assignment whose");
    w!("    Poseidon2 rows compute `perm` decodes to an `Rleaf` instance on its public inputs and");
    w!("    witness, for the realized oracle `spongeRO perm`. -/");
    w!("theorem sound (perm : St p → St p) (hpg : goldilocks ≤ p)");
    w!("    (a : Assignment p) (h : Satisfies (leafCircuit p) a)");
    w!("    (hp : Poseidon2Rows perm (leafCircuit p) a) :");
    w!("    Rleaf (spongeRO perm) (pub a) (wit a) := by");
    w!(
        "  obtain ⟨{}⟩ := leafCircuit_consts a h",
        (0..shape.constants.len())
            .map(|i| format!("k{i}"))
            .collect::<Vec<_>>()
            .join(", ")
    );

    // Wormhole address.
    let (wa1, wa2) = shape.wa_hash;
    shape.have_fact(&mut o, wa1);
    shape.have_fact(&mut o, wa2);
    for k in shape.wa_connect {
        shape.have_fact(&mut o, k);
    }
    for k in shape.secret_connect {
        shape.have_fact(&mut o, k);
    }
    for k in shape.account_connect {
        shape.have_fact(&mut o, k);
    }
    w!("  have hWA := WA_of_hashes perm hpg f{wa1} f{wa2}");
    w!(
        "  rw [{}, {}] at hWA",
        shape
            .wa_connect
            .iter()
            .zip(shape.account_connect)
            .map(|(kc, ka)| format!("f{kc}, f{ka}"))
            .collect::<Vec<_>>()
            .join(", "),
        shape
            .secret_connect
            .iter()
            .map(|k| format!("← f{k}"))
            .collect::<Vec<_>>()
            .join(", ")
    );

    // Range checks and the leaf hash.
    for k in shape.range32 {
        shape.have_fact(&mut o, k);
    }
    shape.have_fact(&mut o, shape.bn_range);
    for k in shape.tc_connect {
        shape.have_fact(&mut o, k);
    }
    let tc_rw: Vec<String> = shape.tc_connect.iter().map(|k| format!("← f{k}")).collect();
    w!("  rw [{}] at f{}", tc_rw[0], shape.range32[0]);
    w!("  rw [{}] at f{}", tc_rw[1], shape.range32[1]);
    shape.have_fact(&mut o, shape.leaf_hash);
    w!("  have hleaf := leafHash_of_hash perm f{}", shape.leaf_hash);
    w!("  rw [{}] at hleaf", tc_rw.join(", "));

    // Monotonic active flags and depth bound.
    for k in shape.active_bool {
        shape.have_fact(&mut o, k);
    }
    for (k_and, k_conn) in shape.monotonic {
        shape.have_fact(&mut o, k_and);
        shape.have_fact(&mut o, k_conn);
    }
    let mut mono = format!("f{}", shape.active_bool[MAX_DEPTH - 1]);
    for i in (0..MAX_DEPTH - 1).rev() {
        let (k_and, k_conn) = shape.monotonic[i];
        mono = format!(
            "⟨f{}, f{k_and}.symm.trans f{k_conn}, {mono}⟩",
            shape.active_bool[i]
        );
    }
    w!("  have hmono : MonotonicBools (actives a) := {mono}");
    w!("  have hdepth : activeDepth (actives a) ≤ 16 := activeDepth_le (actives a)");

    // Merkle levels.
    for (i, lv) in shape.levels.iter().enumerate() {
        w!("  -- level {i}");
        w!(
            "  have hact{i} : {} = if {i} < activeDepth (actives a) then 1 else 0 :=",
            a(shape.active[i])
        );
        w!("    active_eq_indicator hmono {i} (show {i} < 16 by decide)");
        shape.have_fact(&mut o, shape.pos_bool[i][0]);
        shape.have_fact(&mut o, shape.pos_bool[i][1]);
        for ls in lv.limb_selects {
            shape.have_fact(&mut o, ls.sel_01);
            shape.have_fact(&mut o, ls.sel_23);
            shape.have_fact(&mut o, ls.sel_hi);
            shape.have_fact(&mut o, ls.connect);
        }
        shape.have_fact(&mut o, lv.hash);
        for k in lv.next {
            shape.have_fact(&mut o, k);
        }
        let mut args = vec![
            format!("f{}", shape.pos_bool[i][0]),
            format!("f{}", shape.pos_bool[i][1]),
        ];
        for ls in lv.limb_selects {
            args.extend([
                format!("f{}", ls.sel_01),
                format!("f{}", ls.sel_23),
                format!("f{}", ls.sel_hi),
                format!("f{}", ls.connect),
            ]);
        }
        args.push(format!("f{}", lv.hash));
        w!(
            "  have hstep{i} := stepUp_of_children perm {}",
            args.join(" ")
        );
        w!(
            "  have hlvl{i} : {} = (if {i} < activeDepth (actives a) then stepUp (spongeRO perm) ({}) ({}) else {}) :=",
            d4(&lv.next_out),
            d4(&lv.cur),
            level_term(lv),
            d4(&lv.cur)
        );
        w!(
            "    gatedStep (spongeRO perm) hact{i} rfl rfl hstep{i} {}",
            lv.next
                .iter()
                .map(|k| format!("f{k}"))
                .collect::<Vec<_>>()
                .join(" ")
        );
    }
    let last = shape.levels.last().unwrap();
    w!(
        "  have hwalk : gatedWalk (spongeRO perm) (activeDepth (actives a)) 0 ({}) (levels a) = {} :=",
        d4(&shape.leaf_out),
        d4(&last.next_out)
    );
    let mut chain =
        format!("gatedWalk_nil (spongeRO perm) (activeDepth (actives a)) {MAX_DEPTH} _");
    for i in (0..MAX_DEPTH).rev() {
        chain = format!(
            "(gatedWalk_step (spongeRO perm) (activeDepth (actives a)) {i} _ _ hlvl{i}).trans ({chain})"
        );
    }
    w!("    {chain}");
    w!("  rw [gatedWalk_eq, Nat.sub_zero] at hwalk");

    // Shared zk_tree_root connect, dummy flag, gated bindings.
    for k in shape.zk_connect {
        shape.have_fact(&mut o, k);
    }
    for k in shape.dummy_eq {
        shape.have_fact(&mut o, k);
    }
    for k in shape.dummy_and {
        shape.have_fact(&mut o, k);
    }
    shape.have_fact(&mut o, shape.dummy_sub);
    shape.have_fact(&mut o, shape.dummy_input_mul);
    shape.have_fact(&mut o, shape.dummy_input_zero);
    let de = shape.dummy_eq;
    let da = shape.dummy_and;
    w!(
        "  have hnd := notDummy_spec f{} f{} f{} f{} f{} f{} f{} f{}",
        de[0],
        de[1],
        de[2],
        de[3],
        da[0],
        da[1],
        da[2],
        shape.dummy_sub
    );
    w!(
        "  have hburn := dummyBurn_spec f{} f{} f{} f{} f{} f{} f{} f{} f{}",
        de[0],
        de[1],
        de[2],
        de[3],
        da[0],
        da[1],
        da[2],
        shape.dummy_input_mul,
        shape.dummy_input_zero
    );
    let (n1, n2) = shape.null_hash;
    shape.have_fact(&mut o, n1);
    shape.have_fact(&mut o, n2);
    w!("  have hnull := Null_of_hashes perm hpg f{n1} f{n2}");
    for g in shape
        .null_bind
        .iter()
        .chain(&shape.header_bind)
        .chain(&shape.root_bind)
    {
        shape.have_fact(&mut o, g.sub);
        shape.have_fact(&mut o, g.mul);
        shape.have_fact(&mut o, g.zero);
    }
    shape.have_fact(&mut o, shape.header_hash);
    w!("  have hhdr := H_of_hash perm f{}", shape.header_hash);
    w!("  simp only [List.map_cons, List.map_nil] at hhdr");

    // Assemble Rleaf.
    w!("  simp only [Rleaf, pub, wit, LeafPublic.isDummy, WormholeSpec.maxDepth]");
    w!(
        "  refine ⟨inRange32 hpg f{}, inRange32 hpg f{}, inRange32 hpg f{}, rfl, ?_, hWA,",
        shape.range32[3],
        shape.range32[2],
        shape.bn_range
    );
    w!("    levels_length rfl hdepth, hdepth, levels_pos ?_ _, hburn, ?_⟩");
    w!("  · intro t ht");
    w!("    simp only [List.mem_cons, List.not_mem_nil, or_false] at ht");
    w!("    rcases ht with rfl | rfl");
    w!("    · exact inRange32 hpg f{}", shape.range32[0]);
    w!("    · exact inRange32 hpg f{}", shape.range32[1]);
    w!("  · intro lvl hl");
    w!("    simp only [levels, List.mem_cons, List.not_mem_nil, or_false] at hl");
    w!(
        "    rcases hl with {} <;> exact levelOfChildren_pos_lt _ _ _ _ _ _",
        (0..MAX_DEPTH)
            .map(|_| "rfl")
            .collect::<Vec<_>>()
            .join(" | ")
    );
    w!("  · intro hreal");
    w!(
        "    have hflag : {} = 1 := hnd.2.mpr hreal",
        a_of_sub_out(shape)
    );
    let bind = |o: &mut String, name: &str, g: &Gate| {
        let _ = writeln!(
            o,
            "    have {name} := bind_of_gate f{} f{} f{} hflag",
            g.sub, g.mul, g.zero
        );
    };
    for (j, g) in shape.root_bind.iter().enumerate() {
        bind(&mut o, &format!("hroot{j}"), g);
    }
    for (j, g) in shape.null_bind.iter().enumerate() {
        bind(&mut o, &format!("hnb{j}"), g);
    }
    for (j, g) in shape.header_bind.iter().enumerate() {
        bind(&mut o, &format!("hhb{j}"), g);
    }
    w!("    refine ⟨?_, ?_, ?_, ?_⟩");
    w!("    · rw [hnb0, hnb1, hnb2, hnb3]; exact hnull");
    w!("    · rw [hhb0, hhb1, hhb2, hhb3]; exact hhdr");
    w!(
        "    · rw [{}]",
        shape
            .zk_connect
            .iter()
            .map(|k| format!("f{k}"))
            .collect::<Vec<_>>()
            .join(", ")
    );
    w!("    · rw [← hleaf, hwalk, hroot0, hroot1, hroot2, hroot3]");
    w!("");
    w!("/-! ### The leaf as a recursion-tree node (PLAN.md Step 10) -/");
    w!("");
    w!("/-- The 11 public inputs in registration order. -/");
    w!(
        "noncomputable def pi : Fin {} → Target :=",
        layout::LEAF_PI_LEN
    );
    let pi_items: Vec<String> = pis.iter().map(|&t| lean_target(t)).collect();
    w!("  ![{}]", pi_items.join(", "));
    w!("");
    w!("omit [Fact p.Prime] in");
    w!("theorem publicInputs_eq : (leafCircuit p).publicInputs = List.ofFn pi := rfl");
    w!("");
    w!("/-- `pub` as a function of the public-input values alone. -/");
    w!(
        "noncomputable def pubOf (v : Fin {} → ZMod p) : LeafPublic :=",
        layout::LEAF_PI_LEN
    );
    let v = |k: usize| format!("(v {k}).val");
    let vd4 = |k: usize| format!("D4 (v {k}) (v {}) (v {}) (v {})", k + 1, k + 2, k + 3);
    w!(
        "  {{ assetId := {}, nullifier := {},",
        v(layout::ASSET_ID),
        vd4(layout::NULLIFIER)
    );
    w!(
        "    blockHash := {}, blockNumber := {}, inputAmount := {} }}",
        vd4(layout::BLOCK_HASH),
        v(layout::BLOCK_NUMBER),
        v(layout::INPUT_AMOUNT)
    );
    w!("");
    w!("omit [Fact p.Prime] in");
    w!("theorem pub_eq (a : Assignment p) : pub a = pubOf (a ∘ pi) := rfl");
    w!("");
    w!("/-- **An accepted leaf proof attests `Rleaf`.** Through `proof_sound_leaf`");
    w!("    (`poseidon_transcript_oracle`, `fri_proximity_gap`, `algebraic_sampling`, `verifier_algebra_of`");
    w!("    on the certified `build_refines` and `build_hashes`), on the good events `hg` for the leaf's");
    w!("    proofs: the");
    w!("    accepted public inputs are those of an assignment satisfying the leaf's exported wiring,");
    w!("    hence (`sound`) an `Rleaf` instance. This is what `WormholeSpec.leaf_proof_sound` used to");
    w!("    assume. -/");
    w!("theorem accepted_sound (perm : St p → St p) (hpg : goldilocks ≤ p) (hg : GoodEvents perm tree)");
    w!("    {{ts : Fin {} → Target}} {{a : Assignment p}} (h : ProofAccepted perm tree ((List.ofFn ts).map a)) :", layout::LEAF_PI_LEN);
    w!("    ∃ w : LeafWitness, Rleaf (spongeRO perm) (pubOf (a ∘ ts)) w := by");
    w!("  obtain ⟨a', h', hp', hpis⟩ := proof_sound_leaf perm _ _ _ hg build_refines build_hashes h");
    w!("  rw [publicInputs_eq] at hpis");
    w!("  have hR := sound perm hpg a' h' hp'");
    w!("  rw [pub_eq, pis_eq hpis] at hR");
    w!("  exact ⟨wit a', hR⟩");
    w!("");
    w!("end Plonky2Bridge.LeafCircuit");
    o
}

/// `a (is_not_dummy wire)` as computed by `sub(1, is_dummy)`.
fn a_of_sub_out(shape: &Shape) -> String {
    match *shape.fact(shape.dummy_sub) {
        Fact::Sub { out, .. } => a(out),
        _ => unreachable!(),
    }
}

/// Build `formal/Plonky2Bridge/Generated/Leaf.lean` from the recorded leaf trace.
pub fn generate_leaf_bridge_lean() -> Result<String, String> {
    let t = load(&traces_dir().join("leaf_circuit.json"))?;
    if t.circuit != "leaf_circuit" {
        return Err(format!("unexpected trace circuit {:?}", t.circuit));
    }
    let shape = Shape::read(&t)?;
    Ok(render(&shape))
}
