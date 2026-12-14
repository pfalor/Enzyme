; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -enzyme-detect-readthrow=0 -S | FileCheck %s

declare void @dgemm_64_(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64, i64)
declare double @__enzyme_fwddiff(...)

; Local primal buffer B initialized inside f_local_B with returnPrimal = false.
; Because A is active, forward-mode dgemm reads primal B to compute alpha * dA * B,
; so Enzyme must preserve the store to B (and must not emit a dead select/alloca
; for FirstUse<"beta1"> when only one gemm term runs).
define double @f_local_B(ptr %ta, ptr %tb, ptr %m, ptr %n, ptr %k, ptr %alpha, ptr %A, ptr %lda, ptr %beta) {
entry:
  %B = alloca double, align 8
  %C = alloca double, align 8
  store double 2.000000e+00, ptr %B, align 8
  store double 0.000000e+00, ptr %C, align 8
  call void @dgemm_64_(ptr %ta, ptr %tb, ptr %m, ptr %n, ptr %k, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %k, ptr %beta, ptr %C, ptr %m, i64 1, i64 1)
  %res = load double, ptr %C, align 8
  ret double %res
}

define double @local_B_active_A(ptr %ta, ptr %tb, ptr %m, ptr %n, ptr %k, ptr %alpha, ptr %A, ptr %dA, ptr %lda, ptr %beta) {
entry:
  %r = call double (...) @__enzyme_fwddiff(ptr @f_local_B, metadata !"enzyme_const", ptr %ta, metadata !"enzyme_const", ptr %tb, metadata !"enzyme_const", ptr %m, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %k, metadata !"enzyme_const", ptr %alpha, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %beta)
  ret double %r
}

; CHECK-LABEL: define double @local_B_active_A(
; CHECK: call {{(fast )?}}double @[[FWD:fwddiffef_local_B[^ (]*]](

; CHECK: define internal double @[[FWD]](
; CHECK-NOT: select i1
; CHECK: store double 2.000000e+00, ptr %B, align 8
; CHECK: call void @dgemm_64_(ptr %ta, ptr %tb, ptr %m, ptr %n, ptr %k, ptr %alpha, ptr %"A'", ptr %lda, ptr %B, ptr %k, ptr %beta, ptr %"C'ipa", ptr %m, i64 1, i64 1)
; CHECK: ret double
