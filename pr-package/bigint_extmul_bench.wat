(module
  (memory (export "mem") 1)

  ;; Minimal reproducer for disassembly inspection:
  ;; multiplies 4x u32 limbs in `a` by a splatted u32 limb `b_limb`.
  (func (export "extmul_pair_u") (param $a v128) (param $b_limb i32) (result v128)
    (local $bsplat v128)
    (local.set $bsplat (i32x4.splat (local.get $b_limb)))
    (i64x2.add
      (i64x2.extmul_low_i32x4_u (local.get $a) (local.get $bsplat))
      (i64x2.extmul_high_i32x4_u (local.get $a) (local.get $bsplat)))
  )

  ;; Initialize input limbs a[0..64) at offset 0 and b[0..64) at offset 256.
  (func $init (param $n_limbs i32)
    (local $i i32)
    (local $off i32)
    (local.set $i (i32.const 0))
    (loop $L
      (local.set $off (i32.shl (local.get $i) (i32.const 2)))
      (i32.store (local.get $off)
        (i32.xor
          (i32.mul (i32.add (local.get $i) (i32.const 1)) (i32.const 0x9e3779b9))
          (i32.const 0x85ebca6b)))
      (i32.store offset=256 (local.get $off)
        (i32.xor
          (i32.mul (i32.add (local.get $i) (i32.const 7)) (i32.const 0xc2b2ae35))
          (i32.const 0x27d4eb2f)))
      (local.set $i (i32.add (local.get $i) (i32.const 1)))
      (br_if $L (i32.lt_u (local.get $i) (local.get $n_limbs)))
    )
  )

  ;; SIMD schoolbook multiply-accumulate:
  ;;   a: n_vecs * 4 u32 limbs at offset 0
  ;;   b: n_b u32 limbs at offset 256
  ;;   acc: (n_vecs * 4 + n_b) u64 partial-product accumulators at offset 512
  (func $mulacc_simd (param $n_vecs i32) (param $n_b i32)
    (local $j i32)
    (local $i i32)
    (local $bsplat v128)
    (local $va v128)
    (local $acc_off i32)
    (local $a_off i32)
    (local $a_end i32)

    (local.set $a_end (i32.shl (local.get $n_vecs) (i32.const 4)))
    (local.set $j (i32.const 0))
    (loop $outer
      ;; Hoisted splat of b[j]
      (local.set $bsplat
        (i32x4.splat (i32.load offset=256 (i32.shl (local.get $j) (i32.const 2)))))
      (local.set $a_off (i32.const 0))
      ;; acc_off = 512 + 8 * j
      (local.set $acc_off (i32.add (i32.const 512) (i32.shl (local.get $j) (i32.const 3))))
      (loop $inner
        (local.set $va (v128.load (local.get $a_off)))
        (v128.store (local.get $acc_off)
          (i64x2.add
            (v128.load (local.get $acc_off))
            (i64x2.extmul_low_i32x4_u (local.get $va) (local.get $bsplat))))
        (v128.store offset=16 (local.get $acc_off)
          (i64x2.add
            (v128.load offset=16 (local.get $acc_off))
            (i64x2.extmul_high_i32x4_u (local.get $va) (local.get $bsplat))))
        (local.set $a_off (i32.add (local.get $a_off) (i32.const 16)))
        (local.set $acc_off (i32.add (local.get $acc_off) (i32.const 32)))
        (br_if $inner (i32.lt_u (local.get $a_off) (local.get $a_end)))
      )
      (local.set $j (i32.add (local.get $j) (i32.const 1)))
      (br_if $outer (i32.lt_u (local.get $j) (local.get $n_b)))
    )
  )

  ;; 256-bit (8 x u32 limbs = 2 x v128) BigInt multiply-accumulate benchmark
  (func (export "bench_256") (param $iters i32) (result i64)
    (local $k i32)
    (call $init (i32.const 8))
    (local.set $k (i32.const 0))
    (loop $L
      (call $mulacc_simd (i32.const 2) (i32.const 8))
      (local.set $k (i32.add (local.get $k) (i32.const 1)))
      (br_if $L (i32.lt_u (local.get $k) (local.get $iters)))
    )
    (i64.xor (i64.load offset=512 (i32.const 0)) (i64.load offset=512 (i32.const 120)))
  )

  ;; 2048-bit (64 x u32 limbs = 16 x v128) BigInt multiply-accumulate benchmark
  (func (export "bench_2048") (param $iters i32) (result i64)
    (local $k i32)
    (call $init (i32.const 64))
    (local.set $k (i32.const 0))
    (loop $L
      (call $mulacc_simd (i32.const 16) (i32.const 64))
      (local.set $k (i32.add (local.get $k) (i32.const 1)))
      (br_if $L (i32.lt_u (local.get $k) (local.get $iters)))
    )
    (i64.xor (i64.load offset=512 (i32.const 0)) (i64.load offset=512 (i32.const 1016)))
  )
)
