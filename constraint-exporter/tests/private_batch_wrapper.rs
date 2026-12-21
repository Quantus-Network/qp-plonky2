//! The recorded private-batch wrappers (`trace.rs`, `private_wrapper.rs`) at every leaf count
//! with a trace: each vendored trace parses into the export + calls the generators expect, it
//! matches the `wormholeSpec` lake package when that has been fetched, `Shape::read`
//! recognises the wrapper's call structure (and rejects a perturbed one), and the checked-in
//! `Plonky2Spec/Generated/PrivateBatchWrapper{N}.lean` and
//! `Plonky2Bridge/Generated/Wrapper{N}.lean` are what they generate. See `../formal/PLAN.md`
//! Steps 8c and 8e.

use constraint_exporter::built::certify_circuit;
use constraint_exporter::circuit::GateKind;
use constraint_exporter::gadget::{Fact, FACT_GROUP};
use constraint_exporter::private_wrapper::{generate_private_wrapper_bridge_lean, Shape};
use constraint_exporter::trace::{
    assert_vendored_trace_matches_pinned, generate_private_batch_wrapper_modules, load, parse,
    traces_dir,
};
use plonky2::iop::target::Target;

mod common;

/// Recorded `(leaves, exit slots)`. `n = 8` is the production private batch.
const SIZES: [(usize, usize); 3] = [(2, 2), (4, 4), (8, 32)];

fn trace_name(n: usize) -> String {
    format!("private_batch_wrapper_n{n}.json")
}

fn wrapper(n: usize) -> constraint_exporter::trace::LoadedTrace {
    load(&traces_dir().join(trace_name(n))).expect("vendored wrapper trace")
}

fn slots(n: usize) -> usize {
    SIZES
        .iter()
        .find(|(leaves, _)| *leaves == n)
        .expect("recorded size")
        .1
}

/// The gadget calls `build_private_batch_constraints` makes for `n` leaves and `m` exit
/// slots: dummy checks (7 per leaf), the header scan (9), consistency (10), input total
/// (2), exit-amount range checks with the output total (2 per slot), the fee comparator
/// (7), dummy nullifiers with nullifier selects (6 per leaf), and pairwise emitted-nullifier
/// uniqueness (`8·n(n−1)/2`).
fn expected_calls(n: usize, m: usize) -> usize {
    7 * n + 9 * n + 10 * n + 2 * n + 2 * m + 7 + 6 * n + 8 * n * (n - 1) / 2
}

/// The vendored copies must be the files at the pinned `wormholeSpec` revision. The lake
/// package only exists after `lake build`/`lake update` in `formal/`, so this skips on the
/// Rust CI runners; the `formal` job runs it with `FORMAL_TRACES_STRICT=1` after
/// `lake build`, where a missing or differing file fails.
#[test]
fn vendored_trace_matches_pinned_package() {
    for (n, _) in SIZES {
        assert_vendored_trace_matches_pinned(&trace_name(n));
    }
}

#[test]
fn wrapper_trace_shape() {
    for (n, _) in SIZES {
        let m = slots(n);
        let t = wrapper(n);
        assert_eq!(t.circuit, format!("private_batch_wrapper_n{n}"));
        let kinds = |k: &GateKind| t.ex.rows.iter().filter(|r| r.0 == *k).count();
        assert_eq!(kinds(&GateKind::Poseidon2), 2 * n);
        // Fee, complement and difference, plus one per exit amount.
        assert_eq!(kinds(&GateKind::BaseSum2 { num_limbs: 59 }), 3 + m);
        assert!(t.ex.rows.iter().all(|r| !matches!(r.0, GateKind::Other(_))));
        assert!(t.ex.copies.len() > 2 * 64, "copies are chunked");
        // 8 header felts + m slots · 5 limbs + n nullifiers · 4 limbs.
        assert_eq!(t.ex.public_inputs.len(), 8 + 5 * m + 4 * n);
        let named: Vec<(&str, usize)> =
            t.ex.named
                .iter()
                .map(|(n, v)| (n.as_str(), v.len()))
                .collect();
        let mut expected: Vec<(String, usize)> =
            (0..n).map(|i| (format!("leaf_pis_{i}"), 11)).collect();
        expected.push(("volume_fee_bps".into(), 1));
        for k in 0..m {
            expected.push((format!("exit_amount_{k}"), 1));
            expected.push((format!("exit_account_{k}"), 4));
        }
        expected.extend((0..n).map(|i| (format!("dummy_pre_image_{i}"), 4)));
        assert_eq!(
            named,
            expected
                .iter()
                .map(|(s, k)| (s.as_str(), *k))
                .collect::<Vec<_>>()
        );

        // Each `hash_dummy_nullifier_pre_image` is a sponge on the preimage then a sponge on
        // that digest.
        let hashes: Vec<(usize, &[Target])> = t
            .calls
            .iter()
            .filter_map(|c| match &c.fact {
                Fact::Poseidon2 { rows, inputs } => Some((rows[0], &inputs[..])),
                _ => None,
            })
            .collect();
        assert_eq!(hashes.len(), 2 * n);
        for pair in hashes.chunks(2) {
            let [(r0, pre), (r1, mid)] = pair else {
                unreachable!()
            };
            assert!(pre
                .iter()
                .all(|t| matches!(t, Target::VirtualTarget { .. })));
            assert_eq!(
                *mid,
                (0..4)
                    .map(|i| Target::wire(*r0, 12 + i))
                    .collect::<Vec<_>>()
            );
            assert_eq!(*r1, r0 + 1);
        }
        let count = |f: fn(&Fact) -> bool| t.calls.iter().filter(|c| f(&c.fact)).count();
        // The witnessed fee, its complement and the fee difference, plus one per exit amount.
        assert_eq!(count(|f| matches!(f, Fact::RangeCheck { .. })), 3 + m);
        // Per leaf: the block and asset pins; per pair: the collision pin.
        assert_eq!(
            count(|f| matches!(f, Fact::Connect { .. })),
            2 * n + n * (n - 1) / 2
        );
        assert_eq!(count(|f| matches!(f, Fact::AssertBool { .. })), 0);
        assert_eq!(t.calls.len(), expected_calls(n, m));
        assert!(t.calls.len() > FACT_GROUP, "decode theorem is grouped");

        let shape = Shape::read(&t).expect("the trace has the wrapper's call structure");
        assert_eq!(shape.n, n);
        assert_eq!(shape.m, m);
    }
}

/// `Shape::read` walks the calls positionally, so it must notice when the structure it
/// assumes is not what was recorded — otherwise a changed wrapper would yield a bridge that
/// talks about the wrong wires (and only fails, less legibly, in Lean).
#[test]
fn shape_rejects_perturbed_traces() {
    let t = wrapper(2);
    // Swap the first two `is_equal`s of leaf 0's dummy check: the limbs no longer line up.
    let mut swapped = wrapper(2);
    swapped.calls.swap(0, 1);
    let err = Shape::read(&swapped).unwrap_err();
    assert!(
        err.contains("call 0: expected is_equal for dummy check of leaf 0 limb 0"),
        "{err}"
    );
    // Drop the last call: the emitted-nullifier uniqueness checks are incomplete.
    let mut short = wrapper(2);
    short.calls.pop();
    let err = Shape::read(&short).unwrap_err();
    assert!(
        err.contains(
            "call 86: expected connect(emitted_collision(0, 1), zero), but the trace ends"
        ),
        "{err}"
    );
    // An exit amount that lost its range check: the free witness is unbounded.
    let mut unchecked = wrapper(2);
    let k = t
        .calls
        .iter()
        .position(|c| matches!(c.fact, Fact::RangeCheck { bits: 32, .. }))
        .unwrap();
    unchecked.calls.remove(k);
    let err = Shape::read(&unchecked).unwrap_err();
    assert!(
        err.contains(&format!(
            "call {k}: expected range_check 32 for exit amount 0"
        )),
        "{err}"
    );
    // The fee that lost its own range check (the bug the leaf's checks used to mask).
    let mut fee = wrapper(2);
    let k = t
        .calls
        .iter()
        .position(|c| matches!(c.fact, Fact::RangeCheck { bits: 14, .. }))
        .unwrap();
    fee.calls.remove(k);
    let err = Shape::read(&fee).unwrap_err();
    assert!(
        err.contains(&format!(
            "call {k}: expected range_check 14 for volume_fee_bps"
        )),
        "{err}"
    );
    // Reorder the public inputs: the output layout check fires.
    let mut pis = wrapper(2);
    pis.ex.public_inputs.swap(1, 2);
    let err = Shape::read(&pis).unwrap_err();
    assert!(err.contains("recorded public inputs"), "{err}");
    // A consistency `connect` pinned to something other than `one`.
    let mut pin = wrapper(2);
    let k = t
        .calls
        .iter()
        .position(|c| matches!(c.fact, Fact::Connect { .. }))
        .unwrap();
    if let Fact::Connect { x, .. } = pin.calls[k].fact {
        pin.calls[k].fact = Fact::Connect { x, y: x };
    }
    let err = Shape::read(&pin).unwrap_err();
    assert!(
        err.contains("expected connect for connect(block_ok_0, one)"),
        "{err}"
    );
    // A folded `add(zero, x)` that does not return `x`.
    let mut fold = wrapper(2);
    let k = t
        .calls
        .iter()
        .position(|c| matches!(c.fact, Fact::Add { .. }))
        .unwrap();
    if let Fact::Add { x, y, .. } = fold.calls[k].fact {
        fold.calls[k].fact = Fact::Add { x, y, out: x };
    }
    let err = Shape::read(&fold).unwrap_err();
    assert!(err.contains("should fold to masked_input_0"), "{err}");
    // The recursion gadgets: one `verify_proof` per leaf, under the leaf key, on `leaf_pis_i`.
    let mut missing = wrapper(2);
    missing.ex.verifiers.pop();
    let err = Shape::read(&missing).unwrap_err();
    assert!(
        err.contains("expected 2 verify_proof gadgets, trace has 1"),
        "{err}"
    );
    let mut key = wrapper(2);
    key.ex.verifiers[1].0 = "private_batch_wrapper_n2".into();
    let err = Shape::read(&key).unwrap_err();
    assert!(
        err.contains("verifier 1 is for \"private_batch_wrapper_n2\", expected \"leaf_circuit\""),
        "{err}"
    );
    let mut targets = wrapper(2);
    targets.ex.verifiers[0].1.swap(0, 1);
    let err = Shape::read(&targets).unwrap_err();
    assert!(
        err.contains("verifier 0 public inputs are not the slot's pis_0 targets"),
        "{err}"
    );
}

#[test]
fn wrapper_lean_is_current() {
    for (n, _) in SIZES {
        let root = format!(
            "{}/../formal/Plonky2Spec/Generated",
            env!("CARGO_MANIFEST_DIR")
        );
        let complete = certify_circuit(&format!("private_batch_wrapper_n{n}")).unwrap();
        let generated_modules = generate_private_batch_wrapper_modules(n, &complete.trace).unwrap();
        for module in &generated_modules {
            let decode_path = format!("{root}/{}", module.relative);
            let on_disk = std::fs::read_to_string(&decode_path).unwrap_or_default();
            assert_eq!(
                on_disk, module.contents,
                "run export-constraints ({decode_path})"
            );
        }
        common::assert_split_manifest(
            &root,
            &generated_modules
                .iter()
                .map(|m| m.relative.clone())
                .collect::<Vec<_>>(),
        );
        let generated = generated_modules
            .iter()
            .map(|m| m.contents.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(generated.contains("import Plonky2Spec.WiringSponge\n"));
        assert!(generated.contains(&format!(
            "theorem privateBatchWrapper{n}_decode (perm : St p → St p) (a : Assignment p) \
             (h : Satisfies (privateBatchWrapper{n} p) a)\n    \
             (hp : Poseidon2Rows perm (privateBatchWrapper{n} p) a) :"
        )));
        assert_eq!(
            generated
                .matches("have hout0 := poseidon2Row_absorb perm hp")
                .count(),
            2 * n
        );
        assert!(
            !generated.contains("hout1"),
            "wrapper hashes are single-block"
        );

        let bridge_path = format!(
            "{}/../formal/Plonky2Bridge/Generated/Wrapper{n}.lean",
            env!("CARGO_MANIFEST_DIR")
        );
        let on_disk = std::fs::read_to_string(&bridge_path).unwrap();
        let generated = generate_private_wrapper_bridge_lean(n, &complete.trace).unwrap();
        assert_eq!(on_disk, generated, "run export-constraints ({bridge_path})");
        assert!(generated.contains(&format!("namespace Plonky2Bridge.Wrapper{n}\n")));
        assert!(generated.contains("RPrivateBatch (spongeRO perm) (leaves a) (us a) (out a) := by"));
        assert!(generated.contains("theorem end_to_end_wired"));
        assert!(generated.contains(&format!(
            "(hacc : ∀ i : Fin {n}, ProofAccepted perm LeafCircuit.tree ((List.ofFn (leafPis i)).map a))"
        )));
        assert!(
            generated.contains("refine private_batch_val_rows perm hpg (rows a) (out := out a)")
        );
        assert!(generated.contains("(h32 : ∀ q ∈ leaves a, inRange 32 q.inputAmount) :"));
        assert!(
            generated.contains("refine ⟨ffr, ?_, ?_⟩"),
            "the fee's own range check feeds `FeeCheck`"
        );
        assert_eq!(generated.matches("    · exact rc").count(), slots(n));
        assert!(!generated.contains("rounds"));
        assert!(!generated.contains("network"));
        assert!(generated.contains(&format!(
            "import Plonky2Bridge.PrivateWrapperBuild.Wrapper{n}"
        )));
        assert_eq!(
            generated
                .matches("(LeafCircuit.tree, List.ofFn (leafPis ")
                .count(),
            n,
            "one child membership per leaf in `accepted_sound`"
        );
        assert!(generated.contains(&format!(
            "def pi : Fin {} → Target :=",
            8 + 5 * slots(n) + 4 * n
        )));
        assert!(generated.contains("theorem accepted_sound"));
        assert!(
            generated.contains("RPrivateBatch (spongeRO perm) leaves us (outOf (a ∘ ts)) := by")
        );
        assert!(generated
            .contains("proof_sound perm _ _ _ _ hg build_refines build_hashes build_complete h"));
        assert!(!generated.contains("leaf_proof_sound"));
        assert!(!generated.contains("LeafProofAccepted"));
    }
}

#[test]
fn malformed_traces_are_rejected() {
    let base = r#"{"circuit":"t",
        "config":{"fri_config":{"cap_height":4,"num_query_rounds":19,"proof_of_work_bits":16,"rate_bits":6,
          "reduction_strategy":{"ConstantArityBits":[4,5]}},"max_quotient_degree_factor":8,"num_challenges":2,
          "num_constants":2,"num_routed_wires":80,"num_wires":135,"security_bits":128,
          "use_base_arithmetic_gate":true,"zero_knowledge":false},
        "digest":"","start":{"rows":0,"copies":0,"virtual_targets":0},"num_virtual_targets":2,
        "rows":[{"row":0,"gate":"ArithmeticGate { num_ops: 20 }","constants":[]}],
        "copies":[],"constants":[],"public_inputs":[],"named":[],"verifiers":[],"calls":[CALLS]}"#;
    let with = |calls: &str| parse(&base.replace("CALLS", calls));
    assert!(with("").is_ok());
    let err = with(
        r#"{"kind":"xor","args":["v0","v1"],"outs":["v2"],"fresh":[],"rows":[0,0],"copies":[0,0]}"#,
    )
    .unwrap_err();
    assert!(err.contains("unknown gadget call kind"), "{err}");
    let err = with(
        r#"{"kind":"add","args":["v0"],"outs":["v2"],"fresh":[],"rows":[0,0],"copies":[0,0]}"#,
    )
    .unwrap_err();
    assert!(err.contains("expected 2 targets"), "{err}");
    let err = with(
        r#"{"kind":"range_check","args":["v0"],"outs":[],"fresh":[],"rows":[0,0],"copies":[0,0]}"#,
    )
    .unwrap_err();
    assert!(err.contains("without bits"), "{err}");
    let err = with(
        r#"{"kind":"poseidon2_hash","args":["v0","v1","v2","v3"],"outs":["w5:12","w5:13","w5:14","w5:15"],"fresh":[],"rows":[5,6],"copies":[0,0]}"#,
    )
    .unwrap_err();
    assert!(err.contains("on a row the trace does not list"), "{err}");
    let err = with(
        r#"{"kind":"poseidon2_hash","args":["v0","v1","v2","v3"],"outs":["w0:12","w0:13","w0:14","w0:15"],"fresh":[],"rows":[0,1],"copies":[0,0]}"#,
    )
    .unwrap_err();
    assert!(err.contains("expected 1 Poseidon2Gate rows"), "{err}");
    let err = with(
        r#"{"kind":"add","args":["v0","v1"],"outs":["w0:2"],"fresh":[],"rows":[0,1],"copies":[0,3]}"#,
    )
    .unwrap_err();
    assert!(err.contains("copy range [0, 3] is out of bounds"), "{err}");
    let err = with(
        r#"{"kind":"split_le","args":["v0"],"outs":["w0:1"],"fresh":[],"bits":1,"rows":[0,0],"copies":[0,0]}"#,
    )
    .unwrap_err();
    assert!(err.contains("expected one BaseSumGate<2> row"), "{err}");
    let err = with(
        r#"{"kind":"split_low_high","args":["v0"],"outs":["v1","v2"],"fresh":[],"rows":[0,0],"copies":[0,0]}"#,
    )
    .unwrap_err();
    assert!(err.contains("not modelled"), "{err}");
    let err = parse(
        &base
            .replace("CALLS", "")
            .replace(r#""public_inputs":[]"#, r#""public_inputs":["x7"]"#),
    )
    .unwrap_err();
    assert!(err.contains("bad target"), "{err}");
}
