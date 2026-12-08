; Formal SMT-LIB2 invariants for segresnet-mlx.
; Every (check-sat) asserts the negation of an invariant and must return unsat.

(set-logic QF_FP)

; 1. sigmoid_threshold_mask: x >= 0 finite => 1 / (1 + exp(-x)) >= 0.5 in float32 RNE.
;    Because x >= 0 => -x <= 0 => 0 <= exp(-x) <= 1.
(push)
(declare-const x Float32)
(declare-const exp_neg_x Float32)
(define-const zero Float32 ((_ to_fp 8 24) RNE 0.0))
(define-const one Float32 ((_ to_fp 8 24) RNE 1.0))
(define-const half Float32 ((_ to_fp 8 24) RNE 0.5))
(assert (or (fp.isNormal x) (fp.isSubnormal x) (fp.isZero x)))
(assert (fp.geq x zero))
(assert (fp.geq exp_neg_x zero))
(assert (fp.leq exp_neg_x one))
(assert (not (fp.geq (fp.div RNE one (fp.add RNE one exp_neg_x)) half)))
(check-sat)
(pop)

; 2. sigmoid_threshold_mask margin: -1.0 <= x < -0.001 => 1 / (1 + exp(-x)) < 0.5 in float32 RNE.
;    Uses the exact analytical bound exp(-x) > 1 + (-x) for -x > 0, preserved by RNE monotonicity.
(push)
(declare-const x Float32)
(declare-const exp_neg_x Float32)
(define-const one Float32 ((_ to_fp 8 24) RNE 1.0))
(define-const neg_one Float32 ((_ to_fp 8 24) RNE -1.0))
(define-const margin Float32 ((_ to_fp 8 24) RNE -0.001))
(define-const half Float32 ((_ to_fp 8 24) RNE 0.5))
(assert (fp.geq x neg_one))
(assert (fp.lt x margin))
(assert (fp.geq exp_neg_x (fp.add RNE one (fp.neg x))))
(assert (not (fp.isNaN exp_neg_x)))
(assert (not (fp.lt (fp.div RNE one (fp.add RNE one exp_neg_x)) half)))
(check-sat)
(pop)

; 3. sigmoid_threshold_mask tail: x < -1.0 => exp(x) / (1 + exp(x)) < 0.5 in float32 RNE.
;    Because x < -1.0 => 0 <= exp(x) < exp(-1) < 0.37.
(push)
(declare-const exp_x Float32)
(define-const zero Float32 ((_ to_fp 8 24) RNE 0.0))
(define-const one Float32 ((_ to_fp 8 24) RNE 1.0))
(define-const tail_upper Float32 ((_ to_fp 8 24) RNE 0.37))
(define-const half Float32 ((_ to_fp 8 24) RNE 0.5))
(assert (fp.geq exp_x zero))
(assert (fp.leq exp_x tail_upper))
(assert (not (fp.lt (fp.div RNE exp_x (fp.add RNE one exp_x)) half)))
(check-sat)
(pop)

(reset)
(set-logic QF_LIA)

; 4. Single-window centered padding and crop bounds in BundlePredictor.predict_logits.
(push)
(declare-const size Int)
(declare-const roi Int)
(assert (> size 0))
(assert (<= size roi))
(define-fun pad_before () Int (div (- roi size) 2))
(define-fun pad_after () Int (div (+ (- roi size) 1) 2))
(assert (not (and
  (>= pad_before 0)
  (>= pad_after 0)
  (= (+ pad_before size pad_after) roi)
  (<= 0 (- pad_after pad_before))
  (<= (- pad_after pad_before) 1)
  (<= (+ pad_before size) roi)
)))
(check-sat)
(pop)

; 5. Renal priority merge equivalence (reverse overwrite == forward first-claim == argmax)
;    and background channel (a0) independence.
(push)
(declare-const a1 Bool)
(declare-const a2 Bool)
(declare-const a3 Bool)
(declare-const a4 Bool)
(declare-const a5 Bool)
(define-fun rev_merge () Int
  (ite a1 1 (ite a2 2 (ite a3 3 (ite a4 4 (ite a5 5 0))))))
(define-fun fwd_merge () Int
  (let ((l1 (ite a1 1 0)))
  (let ((l2 (ite (and (= l1 0) a2) 2 l1)))
  (let ((l3 (ite (and (= l2 0) a3) 3 l2)))
  (let ((l4 (ite (and (= l3 0) a4) 4 l3)))
  (ite (and (= l4 0) a5) 5 l4))))))
(define-fun argmax_merge () Int
  (let ((any_fg (or a1 a2 a3 a4 a5)))
  (let ((first_fg (ite a1 1 (ite a2 2 (ite a3 3 (ite a4 4 (ite a5 5 1)))))))
  (ite any_fg first_fg 0))))
(assert (not (and
  (= rev_merge fwd_merge)
  (= rev_merge argmax_merge)
  (<= 0 rev_merge)
  (<= rev_merge 5)
)))
(check-sat)
(pop)

; 6. Single-pass label validation soundness (_validate_mask).
(push)
(declare-const v Int)
(define-fun ind ((b Bool)) Int (ite b 1 0))
(define-fun hits () Int
  (+ (ind (= v 0)) (ind (= v 1)) (ind (= v 2))
     (ind (= v 3)) (ind (= v 4)) (ind (= v 5))))
(define-fun in_allowed () Bool
  (or (= v 0) (= v 1) (= v 2) (= v 3) (= v 4) (= v 5)))
(assert (not (= (= hits 1) in_allowed)))
(check-sat)
(pop)

; 7. Decoder skip stack indexing equivalence (popped stack == skips[-(stage + 2)]).
(push)
(declare-const num_up Int)
(declare-const stage Int)
(assert (>= num_up 1))
(assert (>= stage 0))
(assert (< stage num_up))
(define-fun pop_idx () Int (- (- num_up 1) stage))
(define-fun legacy_idx () Int (- (+ num_up 1) (+ stage 2)))
(assert (not (and
  (= pop_idx legacy_idx)
  (>= pop_idx 0)
  (< pop_idx num_up)
)))
(check-sat)
(pop)

(reset)
(set-logic QF_BV)

; 8. Spatial divisibility by divisor = 2^s for s in 1..10 and 0 < n <= 2^28:
;    stride-2 pad=1 3x3x3 conv halves n exactly, preserves residual 2^(s-1) divisibility,
;    and s upsamplings recover exact input spatial size n from positive bottleneck.
(push)
(declare-const n (_ BitVec 32))
(declare-const s (_ BitVec 32))
(define-const one (_ BitVec 32) (_ bv1 32))
(define-const zero (_ BitVec 32) (_ bv0 32))
(assert (bvugt n zero))
(assert (bvule n (_ bv268435456 32)))
(assert (bvuge s one))
(assert (bvule s (_ bv10 32)))
(define-fun divisor () (_ BitVec 32) (bvshl one s))
(define-fun mask () (_ BitVec 32) (bvsub divisor one))
(assert (= (bvand n mask) zero))
(define-fun out_conv () (_ BitVec 32) (bvadd (bvudiv (bvsub n one) (_ bv2 32)) one))
(define-fun half_n () (_ BitVec 32) (bvlshr n one))
(define-fun sub_mask () (_ BitVec 32) (bvsub (bvshl one (bvsub s one)) one))
(define-fun bottleneck () (_ BitVec 32) (bvlshr n s))
(define-fun restored () (_ BitVec 32) (bvshl bottleneck s))
(assert (not (and
  (= out_conv half_n)
  (bvugt out_conv zero)
  (= (bvand half_n sub_mask) zero)
  (bvugt bottleneck zero)
  (= restored n)
)))
(check-sat)
(pop)
