// RUN: %eopt --pass-pipeline="builtin.module(print-activity-analysis{dataflow=false annotate=true})" %s --split-input-file 2>&1 | FileCheck %s

// isValueInactiveFromUsers records the values it finds to have an active use.
// These functions check that a search does not rely on that record once it no
// longer applies.

// The search from %a goes past the cast to integer before that cast is known
// to be inactive, and finds the returned result of the loop. Afterwards
// nothing reaches the return through %a anymore, so the search from %z, which
// gets back to %a around the loop, has to find that %z has no active use.

func.func @constant_later(%x: f64) -> f64 {
  %c0 = arith.constant 0 : index
  %c4 = arith.constant 4 : index
  %c1 = arith.constant 1 : index
  %r:2 = scf.for %iv = %c0 to %c4 step %c1 iter_args(%acc = %x, %out = %x) -> (f64, f64) {
    %a = arith.mulf %acc, %acc : f64
    %i = arith.fptosi %a : f64 to i64
    %o = arith.sitofp %i : i64 to f64
    %z = arith.addf %acc, %acc : f64
    scf.yield %z, %o : f64, f64
  }
  return %r#1 : f64
}

// CHECK:  func.func @constant_later(%[[X:.+]]: f64) -> f64 attributes {enzyme.arg_icv0 = false, enzyme.ici = false} {
// CHECK:    scf.for %{{.+}} = %{{.+}} to %{{.+}} step %{{.+}} iter_args(%[[ACC:.+]] = %[[X]], %{{.+}} = %[[X]]) -> (f64, f64) {
// CHECK-NEXT:      %[[A:.+]] = arith.mulf %[[ACC]], %[[ACC]] {enzyme.ici = false, enzyme.res_icv0 = false} : f64
// CHECK-NEXT:      %[[I:.+]] = arith.fptosi %[[A]] {enzyme.ici = true, enzyme.res_icv0 = true} : f64 to i64
// CHECK-NEXT:      %[[O:.+]] = arith.sitofp %[[I]] {enzyme.ici = true, enzyme.res_icv0 = true} : i64 to f64
// CHECK-NEXT:      %[[Z:.+]] = arith.addf %[[ACC]], %[[ACC]] {enzyme.ici = true, enzyme.res_icv0 = true} : f64
// CHECK-NEXT:      scf.yield {enzyme.ici = true} %[[Z]], %[[O]] : f64, f64
// CHECK-NEXT:    } {enzyme.arg_icv0 = true, enzyme.arg_icv1 = true, enzyme.arg_icv2 = true, enzyme.ici = false, enzyme.res_icv0 = true, enzyme.res_icv1 = false}

// -----

// While deciding the activity of %p, a hypothesis finds the store to be an
// active use of %s and %l, and then shows that the store, which writes to
// inactive memory, is inactive. The searches it makes after that have to take
// this into account although the store is not known to be inactive outside of
// the hypothesis yet.

func.func @constant_in_hypothesis(%x: f64 {enzyme.const}, %m: memref<f64> {enzyme.const}) -> f64 {
  %one = llvm.mlir.constant(1 : i64) : i64
  %p = llvm.alloca %one x f64 : (i64) -> !llvm.ptr
  %l = llvm.load %p : !llvm.ptr -> f64
  %d = arith.divf %l, %l : f64
  %s = arith.subf %d, %l : f64
  memref.store %s, %m[] : memref<f64>
  return %x : f64
}

// CHECK:  func.func @constant_in_hypothesis(%{{.+}}: f64 {enzyme.const}, %[[M:.+]]: memref<f64> {enzyme.const}) -> f64 attributes {enzyme.arg_icv0 = true, enzyme.arg_icv1 = true, enzyme.ici = true} {
// CHECK-NEXT:    %[[ONE:.+]] = llvm.mlir.constant(1 : i64) {enzyme.ici = true, enzyme.res_icv0 = true} : i64
// CHECK-NEXT:    %[[P:.+]] = llvm.alloca %[[ONE]] x f64 {enzyme.ici = true, enzyme.res_icv0 = true} : (i64) -> !llvm.ptr
// CHECK-NEXT:    %[[L:.+]] = llvm.load %[[P]] {enzyme.ici = true, enzyme.res_icv0 = true} : !llvm.ptr -> f64
// CHECK-NEXT:    %[[D:.+]] = arith.divf %[[L]], %[[L]] {enzyme.ici = true, enzyme.res_icv0 = true} : f64
// CHECK-NEXT:    %[[S:.+]] = arith.subf %[[D]], %[[L]] {enzyme.ici = true, enzyme.res_icv0 = true} : f64
// CHECK-NEXT:    memref.store %[[S]], %[[M]][] {enzyme.ici = true} : memref<f64>

// -----

// Whether the store is an active use of %r depends on whether the stored value
// is known to be inactive, which it is not yet during the search from %q but
// is during the search from %r.

func.func @store_of_inactive(%x: f64, %p: !llvm.ptr) -> f64 {
  %one = llvm.mlir.constant(1 : i64) : i64
  %q = llvm.getelementptr %p[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f64
  %i = arith.fptosi %x : f64 to i64
  %r = llvm.getelementptr %q[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f64
  llvm.store %i, %r : i64, !llvm.ptr
  return %x : f64
}

// CHECK:  func.func @store_of_inactive(%[[X:.+]]: f64, %[[P:.+]]: !llvm.ptr) -> f64 attributes {enzyme.arg_icv0 = false, enzyme.arg_icv1 = false, enzyme.ici = false} {
// CHECK-NEXT:    %[[ONE:.+]] = llvm.mlir.constant(1 : i64) {enzyme.ici = true, enzyme.res_icv0 = true} : i64
// CHECK-NEXT:    %[[Q:.+]] = llvm.getelementptr %[[P]][%[[ONE]]] {enzyme.ici = false, enzyme.res_icv0 = false} : (!llvm.ptr, i64) -> !llvm.ptr, f64
// CHECK-NEXT:    %[[I:.+]] = arith.fptosi %[[X]] {enzyme.ici = true, enzyme.res_icv0 = true} : f64 to i64
// CHECK-NEXT:    %[[R:.+]] = llvm.getelementptr %[[Q]][%[[I]]] {enzyme.ici = true, enzyme.res_icv0 = false} : (!llvm.ptr, i64) -> !llvm.ptr, f64
// CHECK-NEXT:    llvm.store %[[I]], %[[R]] {enzyme.ici = true} : i64, !llvm.ptr
