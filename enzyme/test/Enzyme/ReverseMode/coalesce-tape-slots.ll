; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-coalesce-tape=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s --check-prefix=NOCOALESCE; fi

declare ptr @__enzyme_augmentfwd(...)
declare void @__enzyme_reverse(...)
declare void @__enzyme_autodiff(...)

declare void @ext_opaque(ptr)
define void @opaque_use(ptr %x) noinline !enzyme_augment !0 !enzyme_gradient !1 {
  call void @ext_opaque(ptr %x)
  ret void
}
declare void @augment_opaque_use(ptr, ptr)
declare void @gradient_opaque_use(ptr, ptr)

; Three mutually exclusive branches each cache one overwritten double load.
; Coalescing collapses { double, double, double } (24 bytes) to { double }
; (8 bytes), keeping the 1-element struct so each consumer gets its own
; extractvalue instruction.
define void @mutually_exclusive_scalar(ptr %p, i32 %tag) noinline {
entry:
  switch i32 %tag, label %b2 [
    i32 0, label %b0
    i32 1, label %b1
  ]

b0:
  %v0 = load double, ptr %p, align 8
  %s0 = fmul double %v0, %v0
  store double %s0, ptr %p, align 8
  ret void

b1:
  %v1 = load double, ptr %p, align 8
  %s1 = fmul double %v1, %v1
  %s1b = fmul double %s1, %v1
  store double %s1b, ptr %p, align 8
  ret void

b2:
  %v2 = load double, ptr %p, align 8
  %a2 = fadd double %v2, 1.0
  %s2 = fmul double %a2, %v2
  store double %s2, ptr %p, align 8
  ret void
}

; Two mutually exclusive branches: %then caches (double, double), %else caches
; (double). Coalescing reuses slot 0 for %else's double -> { double, double }
; (16 bytes) instead of { double, double, double } (24 bytes).
define void @mutually_exclusive_pair(ptr %p, ptr %q, i1 %c) noinline {
entry:
  br i1 %c, label %then, label %else

then:
  %a = load double, ptr %p, align 8
  %b = load double, ptr %q, align 8
  %ab = fmul double %a, %b
  store double %ab, ptr %p, align 8
  store double %ab, ptr %q, align 8
  ret void

else:
  %e = load double, ptr %p, align 8
  %ee = fmul double %e, %e
  store double %ee, ptr %p, align 8
  ret void
}

; Sequential blocks (entry -> then) can both execute, so their cached doubles
; must NOT share a tape slot ({ double, double }, 16 bytes).
define void @sequential_not_coalesced(ptr %p, ptr %q, i1 %c) noinline {
entry:
  %a = load double, ptr %p, align 8
  %aa = fmul double %a, %a
  store double %aa, ptr %p, align 8
  br i1 %c, label %then, label %done

then:
  %b = load double, ptr %q, align 8
  %bb = fmul double %b, %b
  store double %bb, ptr %q, align 8
  br label %done

done:
  ret void
}

; Mutually exclusive branches inside a loop can execute on different iterations,
; so their cached values must NOT share a tape slot ({ ptr, ptr }).
define void @loop_branches_not_coalesced(ptr %p, ptr %q, i64 %n) noinline {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %latch ]
  %bit = trunc i64 %i to i1
  br i1 %bit, label %odd, label %even

odd:
  %vo = load double, ptr %p, align 8
  %so = fmul double %vo, %vo
  store double %so, ptr %p, align 8
  br label %latch

even:
  %ve = load double, ptr %q, align 8
  %se = fmul double %ve, %ve
  store double %se, ptr %q, align 8
  br label %latch

latch:
  %i.next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

; Non-anonymous (by-value) tape coalescing through inner calls.
define void @subcall_wrapper(ptr %p, ptr %q, i1 %c, i32 %tag) {
  call void @mutually_exclusive_pair(ptr %p, ptr %q, i1 %c)
  call void @mutually_exclusive_scalar(ptr %p, i32 %tag)
  %x = load double, ptr %p, align 8
  %xx = fmul double %x, %x
  store double %xx, ptr %p, align 8
  ret void
}

; Two mutually exclusive branches each cache a pointer to double (same Enzyme
; TypeTree): coalescing collapses { ptr, double, ptr, double } to { ptr, double }.
define void @mutually_exclusive_same_ptr(ptr %pp, ptr %qq, i1 %c) noinline {
entry:
  br i1 %c, label %then, label %else

then:
  %p1 = load ptr, ptr %pp, align 8
  %v1 = load double, ptr %p1, align 8
  %s1 = fmul double %v1, %v1
  store double %s1, ptr %p1, align 8
  store ptr null, ptr %pp, align 8
  ret void

else:
  %p2 = load ptr, ptr %qq, align 8
  %v2 = load double, ptr %p2, align 8
  %s2 = fmul double %v2, %v2
  store double %s2, ptr %p2, align 8
  store ptr null, ptr %qq, align 8
  ret void
}

; Two mutually exclusive branches cache opaque pointers with DIFFERENT Enzyme
; pointee layouts ({ double, i64 } vs { i64, double }). Their ptr slots must
; NOT be coalesced (or nested AD under strict aliasing sees a type conflict),
; while the two cached doubles still coalesce -> { ptr, double, ptr }.
define void @mutually_exclusive_diff_ptr(ptr %pp, ptr %qq, ptr %out, i1 %c) noinline {
entry:
  br i1 %c, label %then, label %else

then:
  %p1 = load ptr, ptr %pp, align 8
  %v1 = load double, ptr %p1, align 8
  %p1i = getelementptr inbounds i8, ptr %p1, i64 8
  %i1 = load i64, ptr %p1i, align 8
  %s1 = fmul double %v1, %v1
  store double %s1, ptr %p1, align 8
  store i64 %i1, ptr %out, align 8
  store ptr null, ptr %pp, align 8
  ret void

else:
  %p2 = load ptr, ptr %qq, align 8
  %i2 = load i64, ptr %p2, align 8
  %p2f = getelementptr inbounds i8, ptr %p2, i64 8
  %v2 = load double, ptr %p2f, align 8
  %s2 = fmul double %v2, %v2
  store double %s2, ptr %p2f, align 8
  store i64 %i2, ptr %out, align 8
  store ptr null, ptr %qq, align 8
  ret void
}

define void @caller(ptr %p, ptr %dp, ptr %q, ptr %dq, i32 %tag, i1 %c, i64 %n) {
  %t1 = call ptr (...) @__enzyme_augmentfwd(ptr @mutually_exclusive_scalar, metadata !"enzyme_dup", ptr %p, ptr %dp, i32 %tag)
  call void (...) @__enzyme_reverse(ptr @mutually_exclusive_scalar, metadata !"enzyme_dup", ptr %p, ptr %dp, i32 %tag, ptr %t1)
  %t2 = call ptr (...) @__enzyme_augmentfwd(ptr @mutually_exclusive_pair, metadata !"enzyme_dup", ptr %p, ptr %dp, metadata !"enzyme_dup", ptr %q, ptr %dq, i1 %c)
  call void (...) @__enzyme_reverse(ptr @mutually_exclusive_pair, metadata !"enzyme_dup", ptr %p, ptr %dp, metadata !"enzyme_dup", ptr %q, ptr %dq, i1 %c, ptr %t2)
  %t3 = call ptr (...) @__enzyme_augmentfwd(ptr @sequential_not_coalesced, metadata !"enzyme_dup", ptr %p, ptr %dp, metadata !"enzyme_dup", ptr %q, ptr %dq, i1 %c)
  call void (...) @__enzyme_reverse(ptr @sequential_not_coalesced, metadata !"enzyme_dup", ptr %p, ptr %dp, metadata !"enzyme_dup", ptr %q, ptr %dq, i1 %c, ptr %t3)
  %t4 = call ptr (...) @__enzyme_augmentfwd(ptr @loop_branches_not_coalesced, metadata !"enzyme_dup", ptr %p, ptr %dp, metadata !"enzyme_dup", ptr %q, ptr %dq, i64 %n)
  call void (...) @__enzyme_reverse(ptr @loop_branches_not_coalesced, metadata !"enzyme_dup", ptr %p, ptr %dp, metadata !"enzyme_dup", ptr %q, ptr %dq, i64 %n, ptr %t4)
  call void (...) @__enzyme_autodiff(ptr @subcall_wrapper, metadata !"enzyme_dup", ptr %p, ptr %dp, metadata !"enzyme_dup", ptr %q, ptr %dq, i1 %c, i32 %tag)
  %t5 = call ptr (...) @__enzyme_augmentfwd(ptr @mutually_exclusive_same_ptr, metadata !"enzyme_dup", ptr %p, ptr %dp, metadata !"enzyme_dup", ptr %q, ptr %dq, i1 %c)
  call void (...) @__enzyme_reverse(ptr @mutually_exclusive_same_ptr, metadata !"enzyme_dup", ptr %p, ptr %dp, metadata !"enzyme_dup", ptr %q, ptr %dq, i1 %c, ptr %t5)
  %t6 = call ptr (...) @__enzyme_augmentfwd(ptr @mutually_exclusive_diff_ptr, metadata !"enzyme_dup", ptr %p, ptr %dp, metadata !"enzyme_dup", ptr %q, ptr %dq, metadata !"enzyme_const", ptr %p, i1 %c)
  call void (...) @__enzyme_reverse(ptr @mutually_exclusive_diff_ptr, metadata !"enzyme_dup", ptr %p, ptr %dp, metadata !"enzyme_dup", ptr %q, ptr %dq, metadata !"enzyme_const", ptr %p, i1 %c, ptr %t6)
  %t7 = call ptr (...) @__enzyme_augmentfwd(ptr @mutually_exclusive_unknown_ptr, metadata !"enzyme_dup", ptr %p, ptr %dp, metadata !"enzyme_dup", ptr %q, ptr %dq, i1 %c)
  call void (...) @__enzyme_reverse(ptr @mutually_exclusive_unknown_ptr, metadata !"enzyme_dup", ptr %p, ptr %dp, metadata !"enzyme_dup", ptr %q, ptr %dq, i1 %c, ptr %t7)
  ret void
}

; Two mutually exclusive branches cache opaque pointers with UNKNOWN pointee
; types ({[-1]:Pointer}). Without pointee type knowledge they must NOT be
; coalesced ({ ptr, ptr, ptr, ptr }, 32 bytes).
define void @mutually_exclusive_unknown_ptr(ptr %pp, ptr %qq, i1 %c) noinline {
entry:
  br i1 %c, label %then, label %else

then:
  %p1 = load ptr, ptr %pp, align 8
  call void @opaque_use(ptr %p1)
  store ptr null, ptr %pp, align 8
  ret void

else:
  %p2 = load ptr, ptr %qq, align 8
  call void @opaque_use(ptr %p2)
  store ptr null, ptr %qq, align 8
  ret void
}

!0 = !{ptr @augment_opaque_use}
!1 = !{ptr @gradient_opaque_use}

; CHECK-LABEL: define internal ptr @augmented_mutually_exclusive_scalar(
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[M1:.+]] = tail call noalias nonnull dereferenceable(8) dereferenceable_or_null(8) ptr @malloc(i64 8)
; NOCOALESCE-LABEL: define internal ptr @augmented_mutually_exclusive_scalar(
; NOCOALESCE-NEXT: entry:
; NOCOALESCE-NEXT:   %{{.+}} = tail call noalias nonnull dereferenceable(24) dereferenceable_or_null(24) ptr @malloc(i64 24)
; CHECK:      b0:
; CHECK-NEXT:   %v0 = load double, ptr %p
; CHECK-NEXT:   store double %v0, ptr %[[M1]], align 8
; CHECK:      b1:
; CHECK-NEXT:   %v1 = load double, ptr %p
; CHECK-NEXT:   store double %v1, ptr %[[M1]], align 8
; CHECK:      b2:
; CHECK-NEXT:   %v2 = load double, ptr %p
; CHECK-NEXT:   store double %v2, ptr %[[M1]], align 8

; CHECK-LABEL: define internal void @diffemutually_exclusive_scalar(
; CHECK-NEXT: entry:
; CHECK-NEXT:   %truetape = load { double }, ptr %tapeArg, align 8
; CHECK-NEXT:   tail call void @free(ptr nonnull %tapeArg)
; CHECK:      invertb0:
; CHECK:        extractvalue { double } %truetape, 0
; CHECK:      invertb1:
; CHECK:        extractvalue { double } %truetape, 0
; CHECK:      invertb2:
; CHECK:        extractvalue { double } %truetape, 0

; CHECK-LABEL: define internal ptr @augmented_mutually_exclusive_pair(
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[M2:.+]] = tail call noalias nonnull dereferenceable(16) dereferenceable_or_null(16) ptr @malloc(i64 16)
; CHECK:      then:
; CHECK-NEXT:   %a = load double, ptr %p
; CHECK-NEXT:   store double %a, ptr %[[M2]], align 8
; CHECK-NEXT:   %b = load double, ptr %q
; CHECK-NEXT:   %[[GEP2:.+]] = getelementptr inbounds { double, double }, ptr %[[M2]], i32 0, i32 1
; CHECK-NEXT:   store double %b, ptr %[[GEP2]], align 8
; CHECK:      else:
; CHECK-NEXT:   %e = load double, ptr %p
; CHECK-NEXT:   store double %e, ptr %[[M2]], align 8

; CHECK-LABEL: define internal void @diffemutually_exclusive_pair(
; CHECK-NEXT: entry:
; CHECK-NEXT:   %truetape = load { double, double }, ptr %tapeArg, align 8
; CHECK-NEXT:   tail call void @free(ptr nonnull %tapeArg)
; CHECK:      invertthen:
; CHECK-DAG:    extractvalue { double, double } %truetape, 0
; CHECK-DAG:    extractvalue { double, double } %truetape, 1
; CHECK:      invertelse:
; CHECK:        extractvalue { double, double } %truetape, 0

; CHECK-LABEL: define internal ptr @augmented_sequential_not_coalesced(
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[M3:.+]] = tail call noalias nonnull dereferenceable(16) dereferenceable_or_null(16) ptr @malloc(i64 16)
; CHECK-NEXT:   %a = load double, ptr %p
; CHECK-NEXT:   store double %a, ptr %[[M3]], align 8
; CHECK:      then:
; CHECK-NEXT:   %b = load double, ptr %q
; CHECK-NEXT:   %[[GEP3:.+]] = getelementptr inbounds { double, double }, ptr %[[M3]], i32 0, i32 1
; CHECK-NEXT:   store double %b, ptr %[[GEP3]], align 8

; CHECK-LABEL: define internal void @diffesequential_not_coalesced(
; CHECK-NEXT: entry:
; CHECK-NEXT:   %truetape = load { double, double }, ptr %tapeArg, align 8
; CHECK-NEXT:   tail call void @free(ptr nonnull %tapeArg)
; CHECK-NEXT:   %a = extractvalue { double, double } %truetape, 0
; CHECK:      invertthen:
; CHECK:        extractvalue { double, double } %truetape, 1

; CHECK-LABEL: define internal ptr @augmented_loop_branches_not_coalesced(
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[M4:.+]] = tail call noalias nonnull dereferenceable(16) dereferenceable_or_null(16) ptr @malloc(i64 16)
; CHECK:        store ptr %{{.+}}, ptr %[[M4]], align 8
; CHECK:        %[[GEP4:.+]] = getelementptr inbounds { ptr, ptr }, ptr %[[M4]], i32 0, i32 1
; CHECK-NEXT:   store ptr %{{.+}}, ptr %[[GEP4]], align 8

; CHECK-LABEL: define internal void @diffeloop_branches_not_coalesced(
; CHECK-NEXT: entry:
; CHECK-NEXT:   %truetape = load { ptr, ptr }, ptr %tapeArg, align 8
; CHECK-NEXT:   tail call void @free(ptr nonnull %tapeArg)
; CHECK-NEXT:   %{{.+}} = extractvalue { ptr, ptr } %truetape, 0
; CHECK-NEXT:   %{{.+}} = extractvalue { ptr, ptr } %truetape, 1

; CHECK-LABEL: define internal void @diffesubcall_wrapper(
; CHECK-NEXT: invert:
; CHECK-NEXT:   %[[SUBTAPE1:.+]] = call { double, double } @augmented_mutually_exclusive_pair.{{[0-9]+}}(ptr %p, ptr %"p'", ptr %q, ptr %"q'", i1 %c)
; CHECK-NEXT:   %[[SUBTAPE2:.+]] = call { double } @augmented_mutually_exclusive_scalar.{{[0-9]+}}(ptr %p, ptr %"p'", i32 %tag)
; CHECK:        call void @diffemutually_exclusive_scalar.{{[0-9]+}}(ptr %p, ptr %"p'", i32 %tag, { double } %[[SUBTAPE2]])
; CHECK-NEXT:   call void @diffemutually_exclusive_pair.{{[0-9]+}}(ptr %p, ptr %"p'", ptr %q, ptr %"q'", i1 %c, { double, double } %[[SUBTAPE1]])
; CHECK-NEXT:   ret void

; CHECK-LABEL: define internal ptr @augmented_mutually_exclusive_same_ptr(
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[M5:.+]] = tail call noalias nonnull dereferenceable(16) dereferenceable_or_null(16) ptr @malloc(i64 16)
; CHECK:      then:
; CHECK:        store ptr %"p1'ipl", ptr %[[M5]], align 8
; CHECK:      else:
; CHECK:        store ptr %"p2'ipl", ptr %[[M5]], align 8

; CHECK-LABEL: define internal void @diffemutually_exclusive_same_ptr(
; CHECK-NEXT: entry:
; CHECK-NEXT:   %truetape = load { ptr, double }, ptr %tapeArg, align 8
; CHECK-NEXT:   tail call void @free(ptr nonnull %tapeArg)
; CHECK:      invertthen:
; CHECK-DAG:    extractvalue { ptr, double } %truetape, 0
; CHECK-DAG:    extractvalue { ptr, double } %truetape, 1
; CHECK:      invertelse:
; CHECK-DAG:    extractvalue { ptr, double } %truetape, 0
; CHECK-DAG:    extractvalue { ptr, double } %truetape, 1

; CHECK-LABEL: define internal ptr @augmented_mutually_exclusive_diff_ptr(
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[M6:.+]] = tail call noalias nonnull dereferenceable(24) dereferenceable_or_null(24) ptr @malloc(i64 24)
; CHECK:      then:
; CHECK:        store ptr %"p1'ipl", ptr %[[M6]], align 8
; CHECK:      else:
; CHECK:        %[[GEP6:.+]] = getelementptr inbounds { ptr, ptr, double }, ptr %[[M6]], i32 0, i32 1
; CHECK-NEXT:   store ptr %"p2'ipl", ptr %[[GEP6]], align 8

; CHECK-LABEL: define internal void @diffemutually_exclusive_diff_ptr(
; CHECK-NEXT: entry:
; CHECK-NEXT:   %truetape = load { ptr, ptr, double }, ptr %tapeArg, align 8
; CHECK-NEXT:   tail call void @free(ptr nonnull %tapeArg)
; CHECK:      invertthen:
; CHECK-DAG:    extractvalue { ptr, ptr, double } %truetape, 0
; CHECK-DAG:    extractvalue { ptr, ptr, double } %truetape, 2
; CHECK:      invertelse:
; CHECK-DAG:    extractvalue { ptr, ptr, double } %truetape, 1
; CHECK-DAG:    extractvalue { ptr, ptr, double } %truetape, 2

; CHECK-LABEL: define internal ptr @augmented_mutually_exclusive_unknown_ptr(
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[M7:.+]] = tail call noalias nonnull dereferenceable(32) dereferenceable_or_null(32) ptr @malloc(i64 32)

; CHECK-LABEL: define internal void @diffemutually_exclusive_unknown_ptr(
; CHECK-NEXT: entry:
; CHECK-NEXT:   %truetape = load { ptr, ptr, ptr, ptr }, ptr %tapeArg, align 8
; CHECK-NEXT:   tail call void @free(ptr nonnull %tapeArg)
