!> Pure numerical kernels: half-precision decoding, GGML block dequantization,
!> (quantized) matrix-vector products, RMSNorm, softmax, SwiGLU, RoPE and
!> grouped-query attention.  Kernels are `pure` and express their parallel
!> loops as `do concurrent` with explicit locality.  Because gfortran forbids
!> OpenMP directives on DO CONCURRENT (and GCC's auto-parallelizer cannot prove
!> the multi-loop K-quant bodies independent), `matvec` opens one OpenMP
!> parallel region and hands each thread a contiguous slice of output rows; the
!> slice itself is a `do concurrent` kernel.  Without -fopenmp the `!$` lines
!> are comments and everything runs on one thread.
module fortinfer_math
  use fortinfer_types
  !$ use omp_lib, only: omp_get_thread_num, omp_get_num_threads
  implicit none
  private

  public :: u8, half_to_single, bf16_to_single, f16_bytes
  public :: ggml_block_elems, ggml_block_bytes, ggml_type_supported, ggml_type_name
  public :: dequant_block, dequant_row, qrow_dot
  public :: matmul_w, matmul_f32_rows, matmul_q_rows
  public :: matvec, matvec_f32, matvec_q, matvec_q8_0, matvec_q4_k, matvec_q6_k
  public :: rmsnorm, rmsnorm_heads, softmax, silu, swiglu, geglu
  public :: rope_apply, attention_gqa, attention_gqa_heads, argmax
  public :: matvec_part, team_range, team_barrier, set_cpu_int8, quantize_x8
  public :: matvec_range, topk_desc, moe_route

  integer, parameter :: qk_max = 256   !< largest GGML block (K-quants)

  !> State of `team_barrier` (shared by the threads of one parallel region).
  integer :: team_count = 0, team_gen = 0
  !> CPU mat-vecs quantize the activation to int8 per 32 values (like
  !> llama.cpp's q8_0) and use integer dot products (AVX-512 VNNI / vpmaddwd
  !> with -march=native) for the types where that measured faster than the
  !> FP32 kernels on Zen 4: Q4_0, Q4_1, Q8_0, Q2_K (`use_int8`).  The int8
  !> kernels for Q5_0/Q5_1/Q3_K..Q6_K exist and are tested, but were 5-30 %
  !> slower, so those types stay on FP32.
  logical :: cpu_int8 = .true., cpu_int8_all = .false.

contains

  ! ------------------------------------------------------------------ bits --

  !> Unsigned value (0..255) of a byte.
  elemental integer(i32) function u8(b)
    integer(i8), intent(in) :: b
    u8 = iand(int(b, i32), 255_i32)
  end function u8

  !> IEEE-754 binary16 bit pattern (low 16 bits of h) to binary32.
  elemental real(sp) function half_to_single(h)
    integer(i32), intent(in) :: h
    integer(i32) :: sgn, ex, man, bits

    sgn = iand(h, 32768_i32)
    ex  = iand(ishft(h, -10), 31_i32)
    man = iand(h, 1023_i32)
    if (ex == 0) then
      ! zero or subnormal: value = man * 2^-24
      half_to_single = real(man, sp) * 5.9604644775390625e-8_sp
      if (sgn /= 0) half_to_single = -half_to_single
      return
    else if (ex == 31) then
      bits = ior(2139095040_i32, ishft(man, 13))           ! inf / nan
    else
      bits = ior(ishft(ex + 112_i32, 23), ishft(man, 13))  ! rebias 15 -> 127
    end if
    if (sgn /= 0) bits = ibset(bits, 31)
    half_to_single = transfer(bits, 1.0_sp)
  end function half_to_single

  !> bfloat16 bit pattern (low 16 bits of h) to binary32.
  elemental real(sp) function bf16_to_single(h)
    integer(i32), intent(in) :: h
    bf16_to_single = transfer(ishft(iand(h, 65535_i32), 16), 1.0_sp)
  end function bf16_to_single

  !> Little-endian fp16 stored in two bytes (quantization scales).  Branchless:
  !> for normal halves the exponent/mantissa bits shifted into binary32 position
  !> and scaled by 2^112 give the exact value; subnormals use the integer
  !> mantissa.  inf/NaN, which scales never hold, are not handled (use
  !> half_to_single for general data).
  elemental real(sp) function f16_bytes(lo, hi)
    integer(i8), intent(in) :: lo, hi
    integer(i32) :: h
    h = ior(u8(lo), ishft(u8(hi), 8))
    ! subnormal halves via the integer mantissa (flush-to-zero safe under -ffast-math)
    f16_bytes = merge(real(iand(h, 1023_i32), sp) * 5.9604644775390625e-8_sp, &
                      transfer(ishft(iand(h, 32767_i32), 13), 1.0_sp) * 5.192296858534828e33_sp, &
                      iand(h, 31744_i32) == 0)
    f16_bytes = transfer(ior(transfer(f16_bytes, 0_i32), ishft(iand(h, 32768_i32), 16)), 1.0_sp)
  end function f16_bytes

  ! ------------------------------------------------------- GGML type table --

  pure integer function ggml_block_elems(gtype)
    integer, intent(in) :: gtype
    select case (gtype)
    case (ggml_f32, ggml_f16, ggml_bf16)
      ggml_block_elems = 1
    case (ggml_q4_0, ggml_q4_1, ggml_q5_0, ggml_q5_1, ggml_q8_0)
      ggml_block_elems = 32
    case (ggml_q2_k, ggml_q3_k, ggml_q4_k, ggml_q5_k, ggml_q6_k)
      ggml_block_elems = 256
    case default
      ggml_block_elems = 0
    end select
  end function ggml_block_elems

  pure integer function ggml_block_bytes(gtype)
    integer, intent(in) :: gtype
    select case (gtype)
    case (ggml_f32);  ggml_block_bytes = 4
    case (ggml_f16);  ggml_block_bytes = 2
    case (ggml_bf16); ggml_block_bytes = 2
    case (ggml_q4_0); ggml_block_bytes = 18
    case (ggml_q4_1); ggml_block_bytes = 20
    case (ggml_q5_0); ggml_block_bytes = 22
    case (ggml_q5_1); ggml_block_bytes = 24
    case (ggml_q8_0); ggml_block_bytes = 34
    case (ggml_q2_k); ggml_block_bytes = 84
    case (ggml_q3_k); ggml_block_bytes = 110
    case (ggml_q4_k); ggml_block_bytes = 144
    case (ggml_q5_k); ggml_block_bytes = 176
    case (ggml_q6_k); ggml_block_bytes = 210
    case default;     ggml_block_bytes = 0
    end select
  end function ggml_block_bytes

  pure logical function ggml_type_supported(gtype)
    integer, intent(in) :: gtype
    ggml_type_supported = ggml_block_elems(gtype) > 0
  end function ggml_type_supported

  pure function ggml_type_name(gtype) result(name)
    integer, intent(in) :: gtype
    character(len=:), allocatable :: name
    select case (gtype)
    case (ggml_f32);  name = 'F32'
    case (ggml_f16);  name = 'F16'
    case (ggml_bf16); name = 'BF16'
    case (ggml_q4_0); name = 'Q4_0'
    case (ggml_q4_1); name = 'Q4_1'
    case (ggml_q5_0); name = 'Q5_0'
    case (ggml_q5_1); name = 'Q5_1'
    case (ggml_q8_0); name = 'Q8_0'
    case (ggml_q2_k); name = 'Q2_K'
    case (ggml_q3_k); name = 'Q3_K'
    case (ggml_q4_k); name = 'Q4_K'
    case (ggml_q5_k); name = 'Q5_K'
    case (ggml_q6_k); name = 'Q6_K'
    case default
      block
        character(len=12) :: buf
        write (buf, '(i0)') gtype
        name = 'type#' // trim(buf)
      end block
    end select
  end function ggml_type_name

  ! ------------------------------------------------------ dequantization ----

  !> 6-bit scale/min pair j (0-based) packed in the 12-byte K-quant header.
  pure subroutine scale_min_k4(j, sc, d, m)
    integer,      intent(in)  :: j
    integer(i32), intent(in)  :: sc(12)
    integer(i32), intent(out) :: d, m
    if (j < 4) then
      d = iand(sc(j + 1), 63_i32)
      m = iand(sc(j + 5), 63_i32)
    else
      d = ior(iand(sc(j + 5), 15_i32), ishft(ishft(sc(j - 3), -6), 4))
      m = ior(ishft(sc(j + 5), -4),    ishft(ishft(sc(j + 1), -6), 4))
    end if
  end subroutine scale_min_k4

  !> Dequantize one GGML block `blk` (block-sized types only) into `y`.
  pure subroutine dequant_block(blk, gtype, y)
    integer(i8), intent(in)  :: blk(:)
    integer,     intent(in)  :: gtype
    real(sp),    intent(out) :: y(:)
    real(sp)     :: d, dmin, d1, d2, m1, m2
    integer(i32) :: q, hh, qh, xh0, xh1, sc(12), s1, s2, mm1, mm2, u1, u2
    integer(i32) :: a, b, h, q1, q2, q3, q4
    integer      :: j, l, n, is, qo, yo, qlo, qho, sco, shift, part
    integer(i32) :: s3(16), hm

    select case (gtype)
    case (ggml_q8_0)
      d = f16_bytes(blk(1), blk(2))
      y(1:32) = d * real(blk(3:34), sp)

    case (ggml_q4_0)
      d = f16_bytes(blk(1), blk(2))
      do j = 1, 16
        q = u8(blk(2 + j))
        y(j)      = d * real(iand(q, 15_i32) - 8, sp)
        y(j + 16) = d * real(ishft(q, -4) - 8, sp)
      end do

    case (ggml_q4_1)
      d    = f16_bytes(blk(1), blk(2))
      dmin = f16_bytes(blk(3), blk(4))
      do j = 1, 16
        q = u8(blk(4 + j))
        y(j)      = d * real(iand(q, 15_i32), sp) + dmin
        y(j + 16) = d * real(ishft(q, -4), sp) + dmin
      end do

    case (ggml_q5_0, ggml_q5_1)
      d = f16_bytes(blk(1), blk(2))
      if (gtype == ggml_q5_0) then
        qo = 2; dmin = 0.0_sp
      else
        dmin = f16_bytes(blk(3), blk(4)); qo = 4
      end if
      qh = ior(ior(u8(blk(qo + 1)), ishft(u8(blk(qo + 2)), 8)), &
               ior(ishft(u8(blk(qo + 3)), 16), ishft(u8(blk(qo + 4)), 24)))
      do j = 0, 15
        q   = u8(blk(qo + 5 + j))
        xh0 = iand(ishft(ishft(qh, -j), 4), 16_i32)
        xh1 = iand(ishft(qh, -(j + 12)), 16_i32)
        if (gtype == ggml_q5_0) then
          y(j + 1)  = d * real(ior(iand(q, 15_i32), xh0) - 16, sp)
          y(j + 17) = d * real(ior(ishft(q, -4), xh1) - 16, sp)
        else
          y(j + 1)  = d * real(ior(iand(q, 15_i32), xh0), sp) + dmin
          y(j + 17) = d * real(ior(ishft(q, -4), xh1), sp) + dmin
        end if
      end do

    case (ggml_q2_k)
      ! scales(16): low nibble scale, high nibble min | qs(64) | d | dmin
      d    = f16_bytes(blk(81), blk(82))
      dmin = f16_bytes(blk(83), blk(84))
      yo = 0; is = 0
      do n = 0, 1                       ! two halves of 128, 32 packed bytes each
        do shift = 0, 6, 2
          do part = 0, 1                ! 16 bytes per (shift, part) -> one scale
            sco = u8(blk(is + 1)); is = is + 1
            d1 = d * real(iand(sco, 15_i32), sp); m1 = dmin * real(ishft(sco, -4), sp)
            do l = 1, 16
              q = iand(ishft(u8(blk(16 + n * 32 + part * 16 + l)), -shift), 3_i32)
              y(yo + l) = d1 * real(q, sp) - m1
            end do
            yo = yo + 16
          end do
        end do
      end do

    case (ggml_q3_k)
      ! hmask(32) | qs(64) | scales(12, 16 x 6-bit) | d
      d = f16_bytes(blk(109), blk(110))
      do j = 0, 15
        if (j < 8) then                 ! (merge would evaluate both bytes, one out of range)
          s3(j + 1) = iand(u8(blk(97 + j)), 15_i32)
        else
          s3(j + 1) = ishft(u8(blk(89 + j)), -4)
        end if
        s3(j + 1) = ior(s3(j + 1), ishft(iand(ishft(u8(blk(97 + 8 + mod(j, 4))), -2 * (j / 4)), 3_i32), 4)) - 32
      end do
      yo = 0; is = 0; hm = 1
      do n = 0, 1
        do shift = 0, 6, 2
          do part = 0, 1
            d1 = d * real(s3(is + 1), sp); is = is + 1
            do l = 1, 16
              q = iand(ishft(u8(blk(32 + n * 32 + part * 16 + l)), -shift), 3_i32)
              if (iand(u8(blk(part * 16 + l)), hm) == 0) q = q - 4
              y(yo + l) = d1 * real(q, sp)
            end do
            yo = yo + 16
          end do
          hm = ishft(hm, 1)
        end do
      end do

    case (ggml_q4_k)
      d    = f16_bytes(blk(1), blk(2))
      dmin = f16_bytes(blk(3), blk(4))
      sc   = u8(blk(5:16))
      qo = 16; yo = 0; is = 0
      do n = 1, 4
        call scale_min_k4(is,     sc, s1, mm1)
        call scale_min_k4(is + 1, sc, s2, mm2)
        d1 = d * real(s1, sp); m1 = dmin * real(mm1, sp)
        d2 = d * real(s2, sp); m2 = dmin * real(mm2, sp)
        do l = 1, 32
          q = u8(blk(qo + l))
          y(yo + l)      = d1 * real(iand(q, 15_i32), sp) - m1
          y(yo + 32 + l) = d2 * real(ishft(q, -4), sp) - m2
        end do
        qo = qo + 32; yo = yo + 64; is = is + 2
      end do

    case (ggml_q5_k)
      d    = f16_bytes(blk(1), blk(2))
      dmin = f16_bytes(blk(3), blk(4))
      sc   = u8(blk(5:16))
      qo = 48; yo = 0; is = 0; u1 = 1; u2 = 2
      do n = 1, 4
        call scale_min_k4(is,     sc, s1, mm1)
        call scale_min_k4(is + 1, sc, s2, mm2)
        d1 = d * real(s1, sp); m1 = dmin * real(mm1, sp)
        d2 = d * real(s2, sp); m2 = dmin * real(mm2, sp)
        do l = 1, 32
          q  = u8(blk(qo + l))
          hh = u8(blk(16 + l))
          a  = merge(16_i32, 0_i32, iand(hh, u1) /= 0)
          b  = merge(16_i32, 0_i32, iand(hh, u2) /= 0)
          y(yo + l)      = d1 * real(iand(q, 15_i32) + a, sp) - m1
          y(yo + 32 + l) = d2 * real(ishft(q, -4) + b, sp) - m2
        end do
        qo = qo + 32; yo = yo + 64; is = is + 2
        u1 = ishft(u1, 2); u2 = ishft(u2, 2)
      end do

    case (ggml_q6_k)
      d = f16_bytes(blk(209), blk(210))
      do n = 0, 1
        qlo = n * 64; qho = 128 + n * 32; sco = 192 + n * 8; yo = n * 128
        do l = 0, 31
          is = l / 16
          a = u8(blk(qlo + l + 1))
          b = u8(blk(qlo + l + 33))
          h = u8(blk(qho + l + 1))
          q1 = ior(iand(a, 15_i32), ishft(iand(h, 3_i32), 4)) - 32
          q2 = ior(iand(b, 15_i32), ishft(iand(ishft(h, -2), 3_i32), 4)) - 32
          q3 = ior(ishft(a, -4),    ishft(iand(ishft(h, -4), 3_i32), 4)) - 32
          q4 = ior(ishft(b, -4),    ishft(iand(ishft(h, -6), 3_i32), 4)) - 32
          y(yo + l + 1)  = d * real(blk(sco + is + 1), sp) * real(q1, sp)
          y(yo + l + 33) = d * real(blk(sco + is + 3), sp) * real(q2, sp)
          y(yo + l + 65) = d * real(blk(sco + is + 5), sp) * real(q3, sp)
          y(yo + l + 97) = d * real(blk(sco + is + 7), sp) * real(q4, sp)
        end do
      end do

    case default
      y = 0.0_sp
    end select
  end subroutine dequant_block

  !> Dequantize a full GGML row of `n` elements (any supported type).
  pure subroutine dequant_row(row, gtype, n, y)
    integer(i8), intent(in)  :: row(:)
    integer,     intent(in)  :: gtype, n
    real(sp),    intent(out) :: y(n)
    integer :: i, b, bs, bb

    select case (gtype)
    case (ggml_f32)
      y = transfer(row(1:4 * n), y)
    case (ggml_f16)
      do i = 1, n
        y(i) = f16_bytes(row(2 * i - 1), row(2 * i))
      end do
    case (ggml_bf16)
      do i = 1, n
        y(i) = bf16_to_single(ior(u8(row(2 * i - 1)), ishft(u8(row(2 * i)), 8)))
      end do
    case default
      bs = ggml_block_elems(gtype); bb = ggml_block_bytes(gtype)
      do b = 0, n / bs - 1
        call dequant_block(row(b * bb + 1:(b + 1) * bb), gtype, y(b * bs + 1:(b + 1) * bs))
      end do
    end select
  end subroutine dequant_row

  !> Dot product of a quantized GGML row with a dense vector, dequantizing one
  !> block at a time into a stack buffer (no full-row temporary).
  pure function qrow_dot(row, gtype, n, x) result(acc)
    integer(i8), intent(in) :: row(:)
    integer,     intent(in) :: gtype, n
    real(sp),    intent(in) :: x(n)
    real(sp) :: acc
    real(sp) :: tmp(qk_max)
    integer  :: i, b, bs, bb, xo

    acc = 0.0_sp
    select case (gtype)
    case (ggml_f16)
      do i = 1, n
        acc = acc + f16_bytes(row(2 * i - 1), row(2 * i)) * x(i)
      end do
    case (ggml_bf16)
      do i = 1, n
        acc = acc + bf16_to_single(ior(u8(row(2 * i - 1)), ishft(u8(row(2 * i)), 8))) * x(i)
      end do
    case default
      bs = ggml_block_elems(gtype); bb = ggml_block_bytes(gtype)
      do b = 0, n / bs - 1
        call dequant_block(row(b * bb + 1:(b + 1) * bb), gtype, tmp(1:bs))
        xo = b * bs
        do i = 1, bs
          acc = acc + tmp(i) * x(xo + i)
        end do
      end do
    end select
  end function qrow_dot

  ! ---------------------------------------------------------- mat-vec -------

  !> y = W x  for a weight of logical shape (n_in, n_out).
  !> Rows are split into one contiguous slice per OpenMP thread.
  subroutine matvec(w, x, y)
    type(qmatrix_t), intent(in)  :: w
    real(sp),        intent(in)  :: x(:)
    real(sp),        intent(out) :: y(:)
    real(sp), allocatable :: xs(:)
    integer :: k, tid, nt, chunk, j0, j1

    if (use_int8(w)) then
      call matvec_i8(w, x, y)
      return
    end if
    if (any(w%gtype == [ggml_q4_k, ggml_q5_k, ggml_q4_0, ggml_q4_1, ggml_q5_0, ggml_q5_1])) then
      allocate(xs(w%n_in / 32))
      do k = 1, size(xs)
        xs(k) = sum(x((k - 1) * 32 + 1:k * 32))
      end do
    else
      allocate(xs(0))
    end if

    !$omp parallel default(none) shared(w, x, y, xs) private(tid, nt, chunk, j0, j1)
    tid = 0; nt = 1
    !$ tid = omp_get_thread_num(); nt = omp_get_num_threads()
    chunk = (w%n_out + nt - 1) / nt
    j0 = tid * chunk + 1
    j1 = min(w%n_out, j0 + chunk - 1)
    if (j0 <= j1) call matvec_rows(w, x, xs, j0, j1, y(j0:j1))
    !$omp end parallel
  end subroutine matvec

  !> Thread `tid`'s contiguous share j0..j1 of 1..n (empty when j0 > j1).
  pure subroutine team_range(n, tid, nt, j0, j1)
    integer, intent(in)  :: n, tid, nt
    integer, intent(out) :: j0, j1
    integer :: chunk
    chunk = (n + nt - 1) / nt
    j0 = tid * chunk + 1
    j1 = min(n, j0 + chunk - 1)
  end subroutine team_range

  !> Spin barrier for the threads of one persistent parallel region.  On
  !> Windows (MinGW libgomp) an `!$omp parallel` region costs ~80 us and an
  !> `!$omp barrier` ~95 us, which is more than a whole 1024 x 1024 mat-vec, so
  !> decode runs one region per token and synchronises with this instead.
  subroutine team_barrier(nt)
    integer, intent(in) :: nt
    integer :: gen, c, g
    if (nt <= 1) return
    !$omp flush
    !$omp atomic read seq_cst
    gen = team_gen
    !$omp atomic capture seq_cst
    team_count = team_count + 1
    c = team_count
    !$omp end atomic
    if (c == nt) then
      !$omp atomic write seq_cst
      team_count = 0
      !$omp atomic update seq_cst
      team_gen = team_gen + 1
    else
      do
        !$omp atomic read seq_cst
        g = team_gen
        if (g /= gen) exit
      end do
    end if
    !$omp flush
  end subroutine team_barrier

  !> This thread's share of y = W x inside a parallel region (no fork/join).
  subroutine matvec_part(w, x, y, tid, nt)
    type(qmatrix_t), intent(in)    :: w
    real(sp),        intent(in)    :: x(:)
    real(sp),        intent(inout) :: y(:)
    integer,         intent(in)    :: tid, nt
    integer  :: j0, j1

    call team_range(w%n_out, tid, nt, j0, j1)
    if (j0 > j1) return
    call matvec_range(w, x, j0, j1, y(j0:j1))
  end subroutine matvec_part

  !> y(1:j1-j0+1) = rows j0..j1 of W x, on the calling thread.  Used for one
  !> expert's slice of a stacked MoE weight (rows (e-1)*n+1 .. e*n).
  subroutine matvec_range(w, x, j0, j1, y)
    type(qmatrix_t), intent(in)    :: w
    real(sp),        intent(in)    :: x(:)
    integer,         intent(in)    :: j0, j1
    real(sp),        intent(inout) :: y(:)
    real(sp) :: xs(w%n_in / 32)
    integer  :: k

    if (j0 > j1) return
    if (use_int8(w)) then
      call matvec_part_i8(w, x, y, j0, j1)
      return
    end if
    if (any(w%gtype == [ggml_q4_k, ggml_q5_k, ggml_q4_0, ggml_q4_1, ggml_q5_0, ggml_q5_1])) then
      do k = 1, size(xs)
        xs(k) = sum(x((k - 1) * 32 + 1:k * 32))
      end do
    end if
    call matvec_rows(w, x, xs, j0, j1, y(1:j1 - j0 + 1))
  end subroutine matvec_range

  !> Rows j0..j1 of W x, dispatched on the GGML type.
  pure subroutine matvec_rows(w, x, xs, j0, j1, y)
    type(qmatrix_t), intent(in)  :: w
    real(sp),        intent(in)  :: x(:), xs(:)
    integer,         intent(in)  :: j0, j1
    real(sp),        intent(out) :: y(:)
    select case (w%gtype)
    case (ggml_f32)
      call matvec_f32(w%f(:, j0:j1), x, y)
    case (ggml_q8_0)
      call matvec_q8_0(w%q(:, j0:j1), w%n_in, x, y)
    case (ggml_q4_k)
      call matvec_q4_k(w%q(:, j0:j1), w%n_in, x, xs, y)
    case (ggml_q6_k)
      call matvec_q6_k(w%q(:, j0:j1), w%n_in, x, y)
    case (ggml_q5_k)
      call matvec_q5_k(w%q(:, j0:j1), w%n_in, x, xs, y)
    case (ggml_q4_0)
      call matvec_q4x(w%q(:, j0:j1), w%n_in, 18, 2, 8, .false., x, xs, y)
    case (ggml_q4_1)
      call matvec_q4x(w%q(:, j0:j1), w%n_in, 20, 4, 0, .true., x, xs, y)
    case (ggml_q5_0)
      call matvec_q5x(w%q(:, j0:j1), w%n_in, 22, 2, 16, .false., x, xs, y)
    case (ggml_q5_1)
      call matvec_q5x(w%q(:, j0:j1), w%n_in, 24, 4, 0, .true., x, xs, y)
    case (ggml_q2_k)
      call matvec_q2_k(w%q(:, j0:j1), w%n_in, x, y)
    case (ggml_q3_k)
      call matvec_q3_k(w%q(:, j0:j1), w%n_in, x, y)
    case default
      call matvec_q(w%q(:, j0:j1), w%gtype, w%n_in, x, y)
    end select
  end subroutine matvec_rows

  !> Dense column-major mat-vec: y(j) = sum_i w(i,j) x(i).  Each output is an
  !> independent contiguous dot product, so columns are distributed across
  !> threads and the inner loop is unit-stride SIMD.
  pure subroutine matvec_f32(w, x, y)
    real(sp), intent(in)  :: w(:,:), x(:)
    real(sp), intent(out) :: y(:)
    integer  :: i, j, n_in
    real(sp) :: acc

    n_in = size(w, 1)
    do concurrent (j = 1:size(w, 2)) default(none) local(i, acc) shared(w, x, y, n_in)
      acc = 0.0_sp
      do i = 1, n_in
        acc = acc + w(i, j) * x(i)
      end do
      y(j) = acc
    end do
  end subroutine matvec_f32

  !> Quantized mat-vec: column j of q is GGML row j (row_bytes bytes).
  pure subroutine matvec_q(q, gtype, n_in, x, y)
    integer(i8), intent(in)  :: q(:,:)
    integer,     intent(in)  :: gtype, n_in
    real(sp),    intent(in)  :: x(:)
    real(sp),    intent(out) :: y(:)
    integer :: j

    do concurrent (j = 1:size(q, 2)) default(none) shared(q, gtype, n_in, x, y)
      y(j) = qrow_dot(q(:, j), gtype, n_in, x)
    end do
  end subroutine matvec_q

  ! Fused dequantize+dot kernels.  The loop bodies use scalars only (no block
  ! buffer), which keeps them inside what GCC's loop auto-parallelizer can
  ! prove independent; each output row j is one thread-private reduction.

  !> Q8_0: 32 x int8 per block, one fp16 scale.
  pure subroutine matvec_q8_0(q, n_in, x, y)
    integer(i8), intent(in)  :: q(:,:)
    integer,     intent(in)  :: n_in
    real(sp),    intent(in)  :: x(:)
    real(sp),    intent(out) :: y(:)
    integer  :: j, b, l, o, xo, nb
    real(sp) :: acc, s

    nb = n_in / 32
    do concurrent (j = 1:size(q, 2)) default(none) local(b, l, o, xo, acc, s) shared(q, x, y, nb)
      acc = 0.0_sp
      do b = 0, nb - 1
        o = b * 34; xo = b * 32
        s = 0.0_sp
        do l = 1, 32
          s = s + real(q(o + 2 + l, j), sp) * x(xo + l)
        end do
        acc = acc + f16_bytes(q(o + 1, j), q(o + 2, j)) * s
      end do
      y(j) = acc
    end do
  end subroutine matvec_q8_0

  !> Q4_0 / Q4_1: 32-weight blocks of bb bytes; fp16 d (and fp16 m when has_m),
  !> 16 bytes of nibbles at offset qo (low nibble = weight l, high = l + 16).
  !> w = d (q - off) + m, so the block contributes d sum(q x) + (m - d off) xs(b),
  !> with xs(b) = sum of x over block b.
  pure subroutine matvec_q4x(q, n_in, bb, qo, off, has_m, x, xs, y)
    integer(i8), intent(in)  :: q(:,:)
    integer,     intent(in)  :: n_in, bb, qo, off
    logical,     intent(in)  :: has_m
    real(sp),    intent(in)  :: x(:), xs(:)
    real(sp),    intent(out) :: y(:)
    integer      :: j, b, l, o, xo, nb
    real(sp)     :: acc, s, d, m

    ! The nibble ops stay in int8 (no widening to int32), which vectorizes better.
    ! Keep the scalar per-block sum here: a 16-lane vector accumulator (as in the
    ! K-quant kernels) halved Q4_0/Q4_1 decode in the threaded path (2026-12-03).
    nb = n_in / 32
    do concurrent (j = 1:size(q, 2)) default(none) local(b, l, o, xo, acc, s, d, m) &
        shared(q, x, xs, y, nb, bb, qo, off, has_m)
      acc = 0.0_sp
      do b = 0, nb - 1
        o = b * bb; xo = b * 32
        d = f16_bytes(q(o + 1, j), q(o + 2, j))
        m = 0.0_sp
        if (has_m) m = f16_bytes(q(o + 3, j), q(o + 4, j))
        s = 0.0_sp
        do l = 1, 16
          s = s + real(iand(q(o + qo + l, j), 15_i8), sp) * x(xo + l) &
                + real(ishft(q(o + qo + l, j), -4), sp) * x(xo + 16 + l)
        end do
        acc = acc + d * s + (m - d * real(off, sp)) * xs(b + 1)
      end do
      y(j) = acc
    end do
  end subroutine matvec_q4x

  !> Q5_0 / Q5_1: like matvec_q4x plus a 32-bit qh word at offset qo (bit l-1 is
  !> the fifth bit of weight l); the nibbles follow at qo + 4.
  pure subroutine matvec_q5x(q, n_in, bb, qo, off, has_m, x, xs, y)
    integer(i8), intent(in)  :: q(:,:)
    integer,     intent(in)  :: n_in, bb, qo, off
    logical,     intent(in)  :: has_m
    real(sp),    intent(in)  :: x(:), xs(:)
    real(sp),    intent(out) :: y(:)
    integer      :: j, b, l, o, xo, nb
    integer(i32) :: qh
    real(sp)     :: accs, d, m, av(16)

    nb = n_in / 32
    do concurrent (j = 1:size(q, 2)) default(none) local(b, l, o, xo, qh, accs, d, m, av) &
        shared(q, x, xs, y, nb, bb, qo, off, has_m)
      av = 0.0_sp; accs = 0.0_sp
      do b = 0, nb - 1
        o = b * bb; xo = b * 32
        d = f16_bytes(q(o + 1, j), q(o + 2, j))
        m = 0.0_sp
        if (has_m) m = f16_bytes(q(o + 3, j), q(o + 4, j))
        qh = ior(ior(iand(int(q(o + qo + 1, j), i32), 255_i32), ishft(iand(int(q(o + qo + 2, j), i32), 255_i32), 8)), &
                 ior(ishft(iand(int(q(o + qo + 3, j), i32), 255_i32), 16), ishft(int(q(o + qo + 4, j), i32), 24)))
        ! fifth bits: bit l-1 (l+15) of qh adds 16 to weight l (l + 16)
        do l = 1, 16
          av(l) = av(l) + d * ((real(iand(q(o + qo + 4 + l, j), 15_i8), sp) + &
                                merge(16.0_sp, 0.0_sp, btest(qh, l - 1))) * x(xo + l) &
                             + (real(ishft(q(o + qo + 4 + l, j), -4), sp) + &
                                merge(16.0_sp, 0.0_sp, btest(qh, l + 15))) * x(xo + 16 + l))
        end do
        accs = accs + (m - d * real(off, sp)) * xs(b + 1)
      end do
      y(j) = sum(av) + accs
    end do
  end subroutine matvec_q5x

  !> Q4_K: 256-element super-blocks, 8 sub-blocks with 6-bit scale/min.
  !> xs(k) = sum of x over 32-element group k (shared by all rows).
  pure subroutine matvec_q4_k(q, n_in, x, xs, y)
    integer(i8), intent(in)  :: q(:,:)
    integer,     intent(in)  :: n_in
    real(sp),    intent(in)  :: x(:), xs(:)
    real(sp),    intent(out) :: y(:)
    integer      :: j, b, n, l, o, xo, nb, g
    integer(i32) :: qq, sc_lo, sc_hi, mn_lo, mn_hi, a0, a1, a2, a3
    real(sp)     :: accs, d, dmin, f1, f2, av(32)

    nb = n_in / 256
    do concurrent (j = 1:size(q, 2)) default(none) &
        local(b, n, l, o, xo, g, qq, sc_lo, sc_hi, mn_lo, mn_hi, a0, a1, a2, a3, accs, d, dmin, f1, f2, av) &
        shared(q, x, xs, y, nb)
      av = 0.0_sp; accs = 0.0_sp
      do b = 0, nb - 1
        o = b * 144
        d    = f16_bytes(q(o + 1, j), q(o + 2, j))
        dmin = f16_bytes(q(o + 3, j), q(o + 4, j))
        do n = 0, 3
          ! sub-blocks 2n and 2n+1: unpack their 6-bit scale/min
          a0 = iand(int(q(o + 5 + 2 * n, j), i32), 255_i32)       ! sc[2n]
          a1 = iand(int(q(o + 6 + 2 * n, j), i32), 255_i32)       ! sc[2n+1]
          if (n < 2) then
            a2 = iand(int(q(o + 9 + 2 * n, j), i32), 255_i32)     ! sc[2n+4]
            a3 = iand(int(q(o + 10 + 2 * n, j), i32), 255_i32)    ! sc[2n+5]
            sc_lo = iand(a0, 63_i32); mn_lo = iand(a2, 63_i32)
            sc_hi = iand(a1, 63_i32); mn_hi = iand(a3, 63_i32)
          else
            ! j >= 4: d = (sc[j+4]&15) | ((sc[j-4]>>6)<<4); m = (sc[j+4]>>4) | ((sc[j]>>6)<<4)
            qq = iand(int(q(o + 5 + 2 * n + 4, j), i32), 255_i32)  ! sc[2n+4]
            sc_lo = ior(iand(qq, 15_i32), ishft(ishft(iand(int(q(o + 5 + 2 * n - 4, j), i32), 255_i32), -6), 4))
            mn_lo = ior(ishft(qq, -4), ishft(ishft(a0, -6), 4))
            qq = iand(int(q(o + 6 + 2 * n + 4, j), i32), 255_i32)  ! sc[2n+5]
            sc_hi = ior(iand(qq, 15_i32), ishft(ishft(iand(int(q(o + 6 + 2 * n - 4, j), i32), 255_i32), -6), 4))
            mn_hi = ior(ishft(qq, -4), ishft(ishft(a1, -6), 4))
          end if
          xo = b * 256 + n * 64
          g  = b * 8 + 2 * n + 1
          f1 = d * real(sc_lo, sp); f2 = d * real(sc_hi, sp)
          do l = 1, 32
            qq = iand(int(q(o + 16 + n * 32 + l, j), i32), 255_i32)
            av(l) = av(l) + f1 * real(iand(qq, 15_i32), sp) * x(xo + l) &
                          + f2 * real(ishft(qq, -4), sp) * x(xo + 32 + l)
          end do
          accs = accs - dmin * (real(mn_lo, sp) * xs(g) + real(mn_hi, sp) * xs(g + 1))
        end do
      end do
      y(j) = sum(av) + accs
    end do
  end subroutine matvec_q4_k

  !> Q5_K: Q4_K plus a fifth bit per weight: qh(32) at bytes 17..48, quants at
  !> 49..176; bit 2n (2n+1) of qh(l) belongs to the low (high) nibble of chunk n.
  pure subroutine matvec_q5_k(q, n_in, x, xs, y)
    integer(i8), intent(in)  :: q(:,:)
    integer,     intent(in)  :: n_in
    real(sp),    intent(in)  :: x(:), xs(:)
    real(sp),    intent(out) :: y(:)
    integer      :: j, b, n, l, o, xo, nb, g
    integer(i32) :: hh, qq, sc_lo, sc_hi, mn_lo, mn_hi, a0, a1, a2, a3
    real(sp)     :: accs, d, dmin, f1, f2, av(32)

    nb = n_in / 256
    do concurrent (j = 1:size(q, 2)) default(none) &
        local(b, n, l, o, xo, g, qq, hh, sc_lo, sc_hi, mn_lo, mn_hi, a0, a1, a2, a3, accs, d, dmin, f1, f2, av) &
        shared(q, x, xs, y, nb)
      av = 0.0_sp; accs = 0.0_sp
      do b = 0, nb - 1
        o = b * 176
        d    = f16_bytes(q(o + 1, j), q(o + 2, j))
        dmin = f16_bytes(q(o + 3, j), q(o + 4, j))
        do n = 0, 3
          ! sub-blocks 2n and 2n+1: unpack their 6-bit scale/min
          a0 = iand(int(q(o + 5 + 2 * n, j), i32), 255_i32)       ! sc[2n]
          a1 = iand(int(q(o + 6 + 2 * n, j), i32), 255_i32)       ! sc[2n+1]
          if (n < 2) then
            a2 = iand(int(q(o + 9 + 2 * n, j), i32), 255_i32)     ! sc[2n+4]
            a3 = iand(int(q(o + 10 + 2 * n, j), i32), 255_i32)    ! sc[2n+5]
            sc_lo = iand(a0, 63_i32); mn_lo = iand(a2, 63_i32)
            sc_hi = iand(a1, 63_i32); mn_hi = iand(a3, 63_i32)
          else
            ! j >= 4: d = (sc[j+4]&15) | ((sc[j-4]>>6)<<4); m = (sc[j+4]>>4) | ((sc[j]>>6)<<4)
            qq = iand(int(q(o + 5 + 2 * n + 4, j), i32), 255_i32)  ! sc[2n+4]
            sc_lo = ior(iand(qq, 15_i32), ishft(ishft(iand(int(q(o + 5 + 2 * n - 4, j), i32), 255_i32), -6), 4))
            mn_lo = ior(ishft(qq, -4), ishft(ishft(a0, -6), 4))
            qq = iand(int(q(o + 6 + 2 * n + 4, j), i32), 255_i32)  ! sc[2n+5]
            sc_hi = ior(iand(qq, 15_i32), ishft(ishft(iand(int(q(o + 6 + 2 * n - 4, j), i32), 255_i32), -6), 4))
            mn_hi = ior(ishft(qq, -4), ishft(ishft(a1, -6), 4))
          end if
          xo = b * 256 + n * 64
          g  = b * 8 + 2 * n + 1
          f1 = d * real(sc_lo, sp); f2 = d * real(sc_hi, sp)
          do l = 1, 32
            qq = iand(int(q(o + 48 + n * 32 + l, j), i32), 255_i32)
            hh = iand(int(q(o + 16 + l, j), i32), 255_i32)
            av(l) = av(l) + f1 * (real(iand(qq, 15_i32), sp) + merge(16.0_sp, 0.0_sp, btest(hh, 2 * n))) * x(xo + l) &
                          + f2 * (real(ishft(qq, -4), sp) + merge(16.0_sp, 0.0_sp, btest(hh, 2 * n + 1))) * x(xo + 32 + l)
          end do
          accs = accs - dmin * (real(mn_lo, sp) * xs(g) + real(mn_hi, sp) * xs(g + 1))
        end do
      end do
      y(j) = sum(av) + accs
    end do
  end subroutine matvec_q5_k

  !> Q6_K: 256-element super-blocks, 4+2 bit quants, 16 int8 sub-scales.
  pure subroutine matvec_q6_k(q, n_in, x, y)
    integer(i8), intent(in)  :: q(:,:)
    integer,     intent(in)  :: n_in
    real(sp),    intent(in)  :: x(:)
    real(sp),    intent(out) :: y(:)
    integer      :: j, b, n, l, o, xo, nb, hf, qlo, qho, sco, ll
    integer(i32) :: a, c, h
    real(sp)     :: d, f1, f2, f3, f4, av(16)

    nb = n_in / 256
    do concurrent (j = 1:size(q, 2)) default(none) &
        local(b, n, l, o, xo, hf, qlo, qho, sco, ll, a, c, h, d, f1, f2, f3, f4, av) &
        shared(q, x, y, nb)
      av = 0.0_sp
      do b = 0, nb - 1
        o = b * 210
        d = f16_bytes(q(o + 209, j), q(o + 210, j))
        do n = 0, 1
          qlo = o + n * 64; qho = o + 128 + n * 32; sco = o + 192 + n * 8
          xo  = b * 256 + n * 128
          do hf = 0, 1
            f1 = d * real(q(sco + hf + 1, j), sp); f2 = d * real(q(sco + hf + 3, j), sp)
            f3 = d * real(q(sco + hf + 5, j), sp); f4 = d * real(q(sco + hf + 7, j), sp)
            do l = 0, 15
              ll = hf * 16 + l
              a = iand(int(q(qlo + ll + 1, j), i32), 255_i32)
              c = iand(int(q(qlo + ll + 33, j), i32), 255_i32)
              h = iand(int(q(qho + ll + 1, j), i32), 255_i32)
              av(l + 1) = av(l + 1) &
                + f1 * real(ior(iand(a, 15_i32), ishft(iand(h, 3_i32), 4)) - 32, sp) * x(xo + ll + 1) &
                + f2 * real(ior(iand(c, 15_i32), ishft(iand(ishft(h, -2), 3_i32), 4)) - 32, sp) * x(xo + ll + 33) &
                + f3 * real(ior(ishft(a, -4), ishft(iand(ishft(h, -4), 3_i32), 4)) - 32, sp) * x(xo + ll + 65) &
                + f4 * real(ior(ishft(c, -4), ishft(iand(ishft(h, -6), 3_i32), 4)) - 32, sp) * x(xo + ll + 97)
            end do
          end do
        end do
      end do
      y(j) = sum(av)
    end do
  end subroutine matvec_q6_k

  !> Q2_K: 256-element super-blocks (84 bytes): scales(16) [low nibble scale,
  !> high nibble min], qs(64) holding four 2-bit planes, fp16 d and dmin.
  !> Weight n*128 + 32 jj + 16 p + l = d sc(is) q - dmin m(is), is = 8n + 2jj + p,
  !> q = bits 2jj..2jj+1 of qs(32n + 16p + l).
  pure subroutine matvec_q2_k(q, n_in, x, y)
    integer(i8), intent(in)  :: q(:,:)
    integer,     intent(in)  :: n_in
    real(sp),    intent(in)  :: x(:)
    real(sp),    intent(out) :: y(:)
    integer      :: j, b, n, jj, p, l, o, xo, nb, sc, qo
    real(sp)     :: d, dmin, f, mm, av(16)

    nb = n_in / 256
    do concurrent (j = 1:size(q, 2)) default(none) &
        local(b, n, jj, p, l, o, xo, sc, qo, d, dmin, f, mm, av) shared(q, x, y, nb)
      av = 0.0_sp
      do b = 0, nb - 1
        o = b * 84
        d    = f16_bytes(q(o + 81, j), q(o + 82, j))
        dmin = f16_bytes(q(o + 83, j), q(o + 84, j))
        do n = 0, 1
          do jj = 0, 3
            do p = 0, 1
              sc = u8(q(o + 1 + 8 * n + 2 * jj + p, j))
              f  = d * real(iand(sc, 15_i32), sp)
              mm = dmin * real(ishft(sc, -4), sp)
              xo = b * 256 + n * 128 + 32 * jj + 16 * p
              qo = o + 16 + 32 * n + 16 * p
              do l = 1, 16
                av(l) = av(l) + (f * real(iand(ishft(q(qo + l, j), -2 * jj), 3_i8), sp) - mm) * x(xo + l)
              end do
            end do
          end do
        end do
      end do
      y(j) = sum(av)
    end do
  end subroutine matvec_q2_k

  !> Q3_K: 256-element super-blocks (110 bytes): hmask(32), qs(64) with four
  !> 2-bit planes, 12 bytes of packed 6-bit scales, fp16 d.  Weight
  !> n*128 + 32 jj + 16 p + l = d (sc(is) - 32) (q - 4 [hmask bit 4n+jj clear]),
  !> is = 8n + 2jj + p, q = bits 2jj..2jj+1 of qs(32n + 16p + l).
  pure subroutine matvec_q3_k(q, n_in, x, y)
    integer(i8), intent(in)  :: q(:,:)
    integer,     intent(in)  :: n_in
    real(sp),    intent(in)  :: x(:)
    real(sp),    intent(out) :: y(:)
    integer      :: j, b, n, jj, p, l, o, xo, nb, is, lo4, hi2, qo, ho
    real(sp)     :: d, f(0:3), av(16)
    integer(i8)  :: qv, hv

    ! Branch-free (vectorizes): the hmask bit adds 4 instead of a merge(), and
    ! each qs / hmask byte is loaded once for its four planes (weights 32 apart).
    nb = n_in / 256
    do concurrent (j = 1:size(q, 2)) default(none) &
        local(b, n, jj, p, l, o, xo, is, lo4, hi2, qo, ho, d, f, av, qv, hv) shared(q, x, y, nb)
      av = 0.0_sp
      do b = 0, nb - 1
        o = b * 110
        d = f16_bytes(q(o + 109, j), q(o + 110, j))
        do n = 0, 1
          do p = 0, 1
            do jj = 0, 3
              is = 8 * n + 2 * jj + p
              if (is < 8) then
                lo4 = iand(u8(q(o + 97 + is, j)), 15_i32)
              else
                lo4 = ishft(u8(q(o + 89 + is, j)), -4)
              end if
              hi2 = iand(ishft(u8(q(o + 105 + iand(is, 3), j)), -2 * (is / 4)), 3_i32)
              f(jj) = d * real(ior(lo4, ishft(hi2, 4)) - 32, sp)
            end do
            xo = b * 256 + n * 128 + 16 * p
            qo = o + 32 + 32 * n + 16 * p
            ho = o + 16 * p
            do l = 1, 16
              qv = q(qo + l, j); hv = ishft(q(ho + l, j), -4 * n)
              av(l) = av(l) &
                + f(0) * real(iand(qv, 3_i8) + 4_i8 * iand(hv, 1_i8) - 4_i8, sp) * x(xo + l) &
                + f(1) * real(iand(ishft(qv, -2), 3_i8) + 4_i8 * iand(ishft(hv, -1), 1_i8) - 4_i8, sp) * x(xo + 32 + l) &
                + f(2) * real(iand(ishft(qv, -4), 3_i8) + 4_i8 * iand(ishft(hv, -2), 1_i8) - 4_i8, sp) * x(xo + 64 + l) &
                + f(3) * real(iand(ishft(qv, -6), 3_i8) + 4_i8 * iand(ishft(hv, -3), 1_i8) - 4_i8, sp) * x(xo + 96 + l)
            end do
          end do
        end do
      end do
      y(j) = sum(av)
    end do
  end subroutine matvec_q3_k

  ! ------------------------------------------- int8-activation mat-vecs ----

  !> on: int8 activations for the types where they are faster; all: for every
  !> type that has an int8 kernel (used by the unit tests).
  subroutine set_cpu_int8(on, all)
    logical, intent(in) :: on
    logical, intent(in), optional :: all
    cpu_int8 = on
    cpu_int8_all = .false.
    if (present(all)) cpu_int8_all = all
  end subroutine set_cpu_int8

  pure logical function use_int8(w)
    type(qmatrix_t), intent(in) :: w
    use_int8 = .false.
    if (.not. cpu_int8 .or. mod(w%n_in, 32) /= 0) return
    if (cpu_int8_all) then
      use_int8 = any(w%gtype == [ggml_q4_0, ggml_q4_1, ggml_q5_0, ggml_q5_1, ggml_q8_0]) .or. &
                 (mod(w%n_in, 256) == 0 .and. any(w%gtype == [ggml_q4_k, ggml_q5_k, ggml_q6_k, ggml_q2_k, ggml_q3_k]))
    else
      use_int8 = any(w%gtype == [ggml_q4_0, ggml_q4_1, ggml_q8_0]) .or. &
                 (mod(w%n_in, 256) == 0 .and. w%gtype == ggml_q2_k)
    end if
  end function use_int8

  !> x -> int8 per 32 values: x ~ dx(b) * xq, sx(b) = dx(b) * sum(xq of block b).
  pure subroutine quantize_x8(x, xq, dx, sx)
    real(sp),    intent(in)  :: x(:)
    integer(i8), intent(out) :: xq(:)
    real(sp),    intent(out) :: dx(:), sx(:)
    integer  :: b, l, o, s
    real(sp) :: amax, d, id
    do b = 1, size(x) / 32
      o = (b - 1) * 32
      amax = 0
      do l = 1, 32
        amax = max(amax, abs(x(o + l)))
      end do
      d = amax / 127.0_sp
      id = 0
      if (d > 0) id = 1.0_sp / d
      s = 0
      do l = 1, 32
        xq(o + l) = int(nint(x(o + l) * id), i8)
        s = s + int(xq(o + l))
      end do
      dx(b) = d
      sx(b) = d * real(s, sp)
    end do
  end subroutine quantize_x8

  subroutine matvec_i8(w, x, y)
    type(qmatrix_t), intent(in)  :: w
    real(sp),        intent(in)  :: x(:)
    real(sp),        intent(out) :: y(:)
    integer(i8), allocatable :: xq(:)
    real(sp),    allocatable :: dx(:), sx(:)
    integer :: tid, nt, j0, j1
    allocate(xq(w%n_in), dx(w%n_in / 32), sx(w%n_in / 32))
    call quantize_x8(x, xq, dx, sx)
    !$omp parallel default(none) shared(w, xq, dx, sx, y) private(tid, nt, j0, j1)
    tid = 0; nt = 1
    !$ tid = omp_get_thread_num(); nt = omp_get_num_threads()
    call team_range(w%n_out, tid, nt, j0, j1)
    if (j0 <= j1) call matvec_rows_i8(w, xq, dx, sx, j0, j1, y(j0:j1))
    !$omp end parallel
  end subroutine matvec_i8

  !> Rows j0..j1 of W x into y(1:j1-j0+1); each thread quantizes x itself
  !> (n_in values: cheaper than a barrier).
  subroutine matvec_part_i8(w, x, y, j0, j1)
    type(qmatrix_t), intent(in)    :: w
    real(sp),        intent(in)    :: x(:)
    real(sp),        intent(inout) :: y(:)
    integer,         intent(in)    :: j0, j1
    integer(i8) :: xq(w%n_in)
    real(sp)    :: dx(w%n_in / 32), sx(w%n_in / 32)
    call quantize_x8(x, xq, dx, sx)
    call matvec_rows_i8(w, xq, dx, sx, j0, j1, y(1:j1 - j0 + 1))
  end subroutine matvec_part_i8

  pure subroutine matvec_rows_i8(w, xq, dx, sx, j0, j1, y)
    type(qmatrix_t), intent(in)  :: w
    integer(i8),     intent(in)  :: xq(:)
    real(sp),        intent(in)  :: dx(:), sx(:)
    integer,         intent(in)  :: j0, j1
    real(sp),        intent(out) :: y(:)
    select case (w%gtype)
    case (ggml_q8_0)
      call mv8_q8_0(w%q(:, j0:j1), w%n_in, xq, dx, y)
    case (ggml_q4_0)
      call mv8_q4x(w%q(:, j0:j1), w%n_in, 18, 2, 8, .false., xq, dx, sx, y)
    case (ggml_q4_1)
      call mv8_q4x(w%q(:, j0:j1), w%n_in, 20, 4, 0, .true., xq, dx, sx, y)
    case (ggml_q5_0)
      call mv8_q5x(w%q(:, j0:j1), w%n_in, 22, 2, 16, .false., xq, dx, sx, y)
    case (ggml_q5_1)
      call mv8_q5x(w%q(:, j0:j1), w%n_in, 24, 4, 0, .true., xq, dx, sx, y)
    case (ggml_q4_k)
      call mv8_qk45(w%q(:, j0:j1), w%n_in, .false., xq, dx, sx, y)
    case (ggml_q5_k)
      call mv8_qk45(w%q(:, j0:j1), w%n_in, .true., xq, dx, sx, y)
    case (ggml_q6_k)
      call mv8_q6_k(w%q(:, j0:j1), w%n_in, xq, dx, y)
    case (ggml_q3_k)
      call mv8_q3_k(w%q(:, j0:j1), w%n_in, xq, dx, y)
    case (ggml_q2_k)
      call mv8_q2_k(w%q(:, j0:j1), w%n_in, xq, dx, y)
    end select
  end subroutine matvec_rows_i8

  ! Each kernel sums the integer products of one (sub-)block in an int32
  ! reduction (the loop GCC turns into vpdpbusd / vpmaddwd + vpaddd), then
  ! scales that one integer by the block's FP32 factor.  A per-lane FP32
  ! accumulator array instead stays in memory and runs ~4x slower.

  !> Q8_0 x int8: sum_b d_w(b) dx(b) sum_l q_l xq_l.
  pure subroutine mv8_q8_0(q, n_in, xq, dx, y)
    integer(i8), intent(in)  :: q(:,:), xq(:)
    integer,     intent(in)  :: n_in
    real(sp),    intent(in)  :: dx(:)
    real(sp),    intent(out) :: y(:)
    integer  :: j, b, l, o, xo, nb, is
    real(sp) :: acc
    nb = n_in / 32
    do concurrent (j = 1:size(q, 2)) default(none) local(b, l, o, xo, is, acc) shared(q, xq, dx, y, nb)
      acc = 0.0_sp
      do b = 0, nb - 1
        o = b * 34; xo = b * 32
        is = 0
        do l = 1, 32
          is = is + int(q(o + 2 + l, j), i32) * int(xq(xo + l), i32)
        end do
        acc = acc + f16_bytes(q(o + 1, j), q(o + 2, j)) * dx(b + 1) * real(is, sp)
      end do
      y(j) = acc
    end do
  end subroutine mv8_q8_0

  !> Q4_0 / Q4_1 x int8: w = d (q - off) + m  ->  d dx sum(q xq) + (m - d off) sx.
  pure subroutine mv8_q4x(q, n_in, bb, qo, off, has_m, xq, dx, sx, y)
    integer(i8), intent(in)  :: q(:,:), xq(:)
    integer,     intent(in)  :: n_in, bb, qo, off
    logical,     intent(in)  :: has_m
    real(sp),    intent(in)  :: dx(:), sx(:)
    real(sp),    intent(out) :: y(:)
    integer  :: j, b, l, o, xo, nb, is
    real(sp) :: d, m, acc
    nb = n_in / 32
    do concurrent (j = 1:size(q, 2)) default(none) local(b, l, o, xo, is, d, m, acc) &
        shared(q, xq, dx, sx, y, nb, bb, qo, off, has_m)
      acc = 0.0_sp
      do b = 0, nb - 1
        o = b * bb; xo = b * 32
        d = f16_bytes(q(o + 1, j), q(o + 2, j))
        m = 0.0_sp
        if (has_m) m = f16_bytes(q(o + 3, j), q(o + 4, j))
        is = 0
        do l = 1, 16
          is = is + int(iand(q(o + qo + l, j), 15_i8), i32) * int(xq(xo + l), i32) &
                  + int(iand(ishft(q(o + qo + l, j), -4), 15_i8), i32) * int(xq(xo + 16 + l), i32)
        end do
        acc = acc + d * dx(b + 1) * real(is, sp) + (m - d * real(off, sp)) * sx(b + 1)
      end do
      y(j) = acc
    end do
  end subroutine mv8_q4x

  !> Q5_0 / Q5_1 x int8: the fifth bit (from the 32-bit qh word) adds 16.
  pure subroutine mv8_q5x(q, n_in, bb, qo, off, has_m, xq, dx, sx, y)
    integer(i8), intent(in)  :: q(:,:), xq(:)
    integer,     intent(in)  :: n_in, bb, qo, off
    logical,     intent(in)  :: has_m
    real(sp),    intent(in)  :: dx(:), sx(:)
    real(sp),    intent(out) :: y(:)
    integer      :: j, b, l, o, xo, nb, is
    integer(i32) :: qh, qb
    real(sp)     :: d, m, acc
    nb = n_in / 32
    do concurrent (j = 1:size(q, 2)) default(none) local(b, l, o, xo, is, qh, qb, d, m, acc) &
        shared(q, xq, dx, sx, y, nb, bb, qo, off, has_m)
      acc = 0.0_sp
      do b = 0, nb - 1
        o = b * bb; xo = b * 32
        d = f16_bytes(q(o + 1, j), q(o + 2, j))
        m = 0.0_sp
        if (has_m) m = f16_bytes(q(o + 3, j), q(o + 4, j))
        qh = ior(ior(iand(int(q(o + qo + 1, j), i32), 255_i32), ishft(iand(int(q(o + qo + 2, j), i32), 255_i32), 8)), &
                 ior(ishft(iand(int(q(o + qo + 3, j), i32), 255_i32), 16), ishft(int(q(o + qo + 4, j), i32), 24)))
        is = 0
        do l = 1, 16                                      ! bit l-1 (l+15) of qh adds 16 to weight l (l+16)
          qb = iand(int(q(o + qo + 4 + l, j), i32), 255_i32)
          is = is + (iand(qb, 15_i32) + merge(16_i32, 0_i32, btest(qh, l - 1))) * int(xq(xo + l), i32) &
                  + (ishft(qb, -4) + merge(16_i32, 0_i32, btest(qh, l + 15))) * int(xq(xo + 16 + l), i32)
        end do
        acc = acc + d * dx(b + 1) * real(is, sp) + (m - d * real(off, sp)) * sx(b + 1)
      end do
      y(j) = acc
    end do
  end subroutine mv8_q5x

  !> 6-bit scale and min of sub-block k (0..7) of a Q4_K / Q5_K super-block
  !> whose 12 scale bytes start at column offset so.
  pure subroutine k4_scale_min(q, so, k, sc, mn)
    integer(i8), intent(in)  :: q(:)
    integer,     intent(in)  :: so, k
    integer(i32), intent(out) :: sc, mn
    integer(i32) :: a, c
    if (k < 4) then
      sc = iand(u8(q(so + 1 + k)), 63_i32)
      mn = iand(u8(q(so + 5 + k)), 63_i32)
    else
      a = u8(q(so + 5 + k))
      c = u8(q(so + 1 + k - 4))
      sc = ior(iand(a, 15_i32), ishft(ishft(c, -6), 4))
      mn = ior(ishft(a, -4), ishft(ishft(u8(q(so + 1 + k)), -6), 4))
    end if
  end subroutine k4_scale_min

  !> Q4_K / Q5_K x int8.  Each 64-weight chunk n holds sub-blocks 2n (low
  !> nibbles) and 2n+1 (high nibbles), one 32-value activation block each.
  pure subroutine mv8_qk45(q, n_in, five, xq, dx, sx, y)
    integer(i8), intent(in)  :: q(:,:), xq(:)
    integer,     intent(in)  :: n_in
    logical,     intent(in)  :: five
    real(sp),    intent(in)  :: dx(:), sx(:)
    real(sp),    intent(out) :: y(:)
    integer      :: j, b, n, l, o, xo, nb, g, bb, qo, s1, s2
    integer(i32) :: sc1, mn1, sc2, mn2, a, h
    real(sp)     :: d, dmin, acc
    nb = n_in / 256
    bb = merge(176, 144, five); qo = merge(48, 16, five)
    do concurrent (j = 1:size(q, 2)) default(none) &
        local(b, n, l, o, xo, g, s1, s2, sc1, mn1, sc2, mn2, a, h, d, dmin, acc) &
        shared(q, xq, dx, sx, y, nb, bb, qo, five)
      acc = 0.0_sp
      do b = 0, nb - 1
        o = b * bb
        d    = f16_bytes(q(o + 1, j), q(o + 2, j))
        dmin = f16_bytes(q(o + 3, j), q(o + 4, j))
        do n = 0, 3
          call k4_scale_min(q(:, j), o + 4, 2 * n,     sc1, mn1)
          call k4_scale_min(q(:, j), o + 4, 2 * n + 1, sc2, mn2)
          xo = b * 256 + n * 64
          g  = b * 8 + 2 * n + 1
          s1 = 0; s2 = 0
          if (five) then
            do l = 1, 32
              a = u8(q(o + qo + n * 32 + l, j)); h = u8(q(o + 16 + l, j))
              s1 = s1 + ior(iand(a, 15_i32), ishft(iand(ishft(h, -2 * n), 1_i32), 4)) * int(xq(xo + l), i32)
              s2 = s2 + ior(ishft(a, -4), ishft(iand(ishft(h, -2 * n - 1), 1_i32), 4)) * int(xq(xo + 32 + l), i32)
            end do
          else
            do l = 1, 32
              a = u8(q(o + qo + n * 32 + l, j))
              s1 = s1 + iand(a, 15_i32) * int(xq(xo + l), i32)
              s2 = s2 + ishft(a, -4) * int(xq(xo + 32 + l), i32)
            end do
          end if
          acc = acc + d * (real(sc1, sp) * dx(g) * real(s1, sp) + real(sc2, sp) * dx(g + 1) * real(s2, sp)) &
                    - dmin * (real(mn1, sp) * sx(g) + real(mn2, sp) * sx(g + 1))
        end do
      end do
      y(j) = acc
    end do
  end subroutine mv8_qk45

  !> Q6_K x int8: 16-weight sub-blocks with int8 scales; four planes (k) per
  !> 32-weight step, each plane one 32-value activation block.
  pure subroutine mv8_q6_k(q, n_in, xq, dx, y)
    integer(i8), intent(in)  :: q(:,:), xq(:)
    integer,     intent(in)  :: n_in
    real(sp),    intent(in)  :: dx(:)
    real(sp),    intent(out) :: y(:)
    integer      :: j, b, n, l, o, xo, nb, hf, qlo, qho, sco, ll, k
    integer(i32) :: a, c, h, s(4)
    real(sp)     :: d, acc
    nb = n_in / 256
    do concurrent (j = 1:size(q, 2)) default(none) &
        local(b, n, l, o, xo, hf, qlo, qho, sco, ll, k, a, c, h, s, d, acc) shared(q, xq, dx, y, nb)
      acc = 0.0_sp
      do b = 0, nb - 1
        o = b * 210
        d = f16_bytes(q(o + 209, j), q(o + 210, j))
        do n = 0, 1
          qlo = o + n * 64; qho = o + 128 + n * 32; sco = o + 192 + n * 8
          xo  = b * 256 + n * 128
          do hf = 0, 1                                    ! weights 16 hf + 1 .. 16 hf + 16 of each plane
            s = 0
            do l = 1, 16
              ll = hf * 16 + l
              a = u8(q(qlo + ll, j)); c = u8(q(qlo + ll + 32, j)); h = u8(q(qho + ll, j))
              s(1) = s(1) + (ior(iand(a, 15_i32), ishft(iand(h, 3_i32), 4)) - 32) * int(xq(xo + ll), i32)
              s(2) = s(2) + (ior(iand(c, 15_i32), ishft(iand(ishft(h, -2), 3_i32), 4)) - 32) * int(xq(xo + ll + 32), i32)
              s(3) = s(3) + (ior(ishft(a, -4), ishft(iand(ishft(h, -4), 3_i32), 4)) - 32) * int(xq(xo + ll + 64), i32)
              s(4) = s(4) + (ior(ishft(c, -4), ishft(iand(ishft(h, -6), 3_i32), 4)) - 32) * int(xq(xo + ll + 96), i32)
            end do
            do k = 1, 4                                   ! plane k: x offset 32 (k-1), scale per 16
              acc = acc + d * real(q(sco + hf + 2 * k - 1, j), sp) * dx(xo / 32 + k) * real(s(k), sp)
            end do
          end do
        end do
      end do
      y(j) = acc
    end do
  end subroutine mv8_q6_k

  !> Q2_K x int8: w = d sc q - dmin m per 16-weight sub-block (q = 0..3); the
  !> min term uses per-16 activation sums.
  pure subroutine mv8_q2_k(q, n_in, xq, dx, y)
    integer(i8), intent(in)  :: q(:,:), xq(:)
    integer,     intent(in)  :: n_in
    real(sp),    intent(in)  :: dx(:)
    real(sp),    intent(out) :: y(:)
    integer      :: j, b, n, jj, pp, l, o, xo, nb, sc, qo, k, sh, is
    real(sp)     :: d, dmin, acc, s16(n_in / 16)
    nb = n_in / 256
    do k = 1, n_in / 16
      s16(k) = dx((k - 1) / 2 + 1) * real(sum(int(xq((k - 1) * 16 + 1:k * 16), i32)), sp)
    end do
    do concurrent (j = 1:size(q, 2)) default(none) &
        local(b, n, jj, pp, l, o, xo, sc, qo, sh, is, d, dmin, acc) shared(q, xq, dx, s16, y, nb)
      acc = 0.0_sp
      do b = 0, nb - 1
        o = b * 84
        d    = f16_bytes(q(o + 81, j), q(o + 82, j))
        dmin = f16_bytes(q(o + 83, j), q(o + 84, j))
        do n = 0, 1
          do jj = 0, 3
            sh = -2 * jj
            do pp = 0, 1
              sc = u8(q(o + 1 + 8 * n + 2 * jj + pp, j))
              xo = b * 256 + n * 128 + 32 * jj + 16 * pp
              qo = o + 16 + 32 * n + 16 * pp
              is = 0
              do l = 1, 16
                is = is + iand(ishft(u8(q(qo + l, j)), sh), 3_i32) * int(xq(xo + l), i32)
              end do
              acc = acc + d * real(iand(sc, 15_i32), sp) * dx(xo / 32 + 1) * real(is, sp) &
                        - dmin * real(ishft(sc, -4), sp) * s16(xo / 16 + 1)
            end do
          end do
        end do
      end do
      y(j) = acc
    end do
  end subroutine mv8_q2_k

  !> Q3_K x int8: w = d (sc - 32) (q + 4 hbit - 4) per 16-weight sub-block;
  !> four planes (jj) per 16-weight step.
  pure subroutine mv8_q3_k(q, n_in, xq, dx, y)
    integer(i8), intent(in)  :: q(:,:), xq(:)
    integer,     intent(in)  :: n_in
    real(sp),    intent(in)  :: dx(:)
    real(sp),    intent(out) :: y(:)
    integer      :: j, b, n, jj, pp, l, o, xo, nb, is, lo4, hi2, qo, ho
    integer(i32) :: q1, h1, s(0:3)
    real(sp)     :: d, acc
    nb = n_in / 256
    do concurrent (j = 1:size(q, 2)) default(none) &
        local(b, n, jj, pp, l, o, xo, is, lo4, hi2, qo, ho, q1, h1, s, d, acc) shared(q, xq, dx, y, nb)
      acc = 0.0_sp
      do b = 0, nb - 1
        o = b * 110
        d = f16_bytes(q(o + 109, j), q(o + 110, j))
        do n = 0, 1
          do pp = 0, 1
            xo = b * 256 + n * 128 + 16 * pp
            qo = o + 32 + 32 * n + 16 * pp
            ho = o + 16 * pp
            s = 0
            do l = 1, 16
              q1 = u8(q(qo + l, j)); h1 = ishft(u8(q(ho + l, j)), -4 * n)
              s(0) = s(0) + (iand(q1, 3_i32) + 4 * iand(h1, 1_i32) - 4) * int(xq(xo + l), i32)
              s(1) = s(1) + (iand(ishft(q1, -2), 3_i32) + 4 * iand(ishft(h1, -1), 1_i32) - 4) * int(xq(xo + 32 + l), i32)
              s(2) = s(2) + (iand(ishft(q1, -4), 3_i32) + 4 * iand(ishft(h1, -2), 1_i32) - 4) * int(xq(xo + 64 + l), i32)
              s(3) = s(3) + (iand(ishft(q1, -6), 3_i32) + 4 * iand(ishft(h1, -3), 1_i32) - 4) * int(xq(xo + 96 + l), i32)
            end do
            do jj = 0, 3
              is = 8 * n + 2 * jj + pp
              if (is < 8) then
                lo4 = iand(u8(q(o + 97 + is, j)), 15_i32)
              else
                lo4 = ishft(u8(q(o + 89 + is, j)), -4)
              end if
              hi2 = iand(ishft(u8(q(o + 105 + iand(is, 3), j)), -2 * (is / 4)), 3_i32)
              acc = acc + d * real(ior(lo4, ishft(hi2, 4)) - 32, sp) * dx((xo + 32 * jj) / 32 + 1) * real(s(jj), sp)
            end do
          end do
        end do
      end do
      y(j) = acc
    end do
  end subroutine mv8_q3_k

  ! --------------------------------------------------- batched mat-mul -----

  !> Y(:, t) = W X(:, t) for t = 1..T (prompt prefill).  Each weight row is
  !> dequantized once per 32-token tile instead of once per token, so the
  !> memory traffic for W is divided by up to 32.  Rows are split across
  !> OpenMP threads exactly like `matvec`.
  subroutine matmul_w(w, x, y, row0)
    type(qmatrix_t), intent(in)    :: w
    real(sp),        intent(in)    :: x(:,:)      !< (n_in, T)
    real(sp),        intent(inout) :: y(:,:)      !< (n_out, T), or (rows, T) with row0
    integer, intent(in), optional  :: row0        !< use W rows row0+1 .. row0+size(y,1) (MoE expert slice)
    integer :: tid, nt, chunk, j0, j1, r0, nr

    r0 = 0; nr = w%n_out
    if (present(row0)) then
      r0 = row0; nr = size(y, 1)
    end if
    if (size(x, 2) == 1 .and. r0 == 0 .and. nr == w%n_out) then
      call matvec(w, x(:, 1), y(:, 1))
      return
    end if
    !$omp parallel default(none) shared(w, x, y, r0, nr) private(tid, nt, chunk, j0, j1)
    tid = 0; nt = 1
    !$ tid = omp_get_thread_num(); nt = omp_get_num_threads()
    chunk = (nr + nt - 1) / nt
    j0 = tid * chunk + 1
    j1 = min(nr, j0 + chunk - 1)
    if (j0 <= j1) then
      if (size(x, 2) == 1) then
        call matvec_range(w, x(:, 1), r0 + j0, r0 + j1, y(j0:j1, 1))
      else if (w%gtype == ggml_f32) then
        call matmul_f32_rows(w%f(:, r0 + j0:r0 + j1), x, y(j0:j1, :))
      else
        call matmul_q_rows(w%q(:, r0 + j0:r0 + j1), w%gtype, w%n_in, x, y(j0:j1, :))
      end if
    end if
    !$omp end parallel
  end subroutine matmul_w

  pure subroutine matmul_f32_rows(w, x, y)
    real(sp), intent(in)    :: w(:,:), x(:,:)
    real(sp), intent(inout) :: y(:,:)
    integer  :: j, t, i, n_in, n_tok
    real(sp) :: acc

    n_in = size(w, 1); n_tok = size(x, 2)
    do concurrent (j = 1:size(w, 2)) default(none) local(t, i, acc) shared(w, x, y, n_in, n_tok)
      do t = 1, n_tok
        acc = 0.0_sp
        do i = 1, n_in
          acc = acc + w(i, j) * x(i, t)
        end do
        y(j, t) = acc
      end do
    end do
  end subroutine matmul_f32_rows

  !> Quantized rows (GGML blocks) times a token tile, GEMM-style: 4 rows at a
  !> time are dequantized block by block (256 weights each) into a stack buffer,
  !> and a 4-row x 4-token micro-kernel applies them to the tile, so each x value
  !> loaded feeds 4 rows and each weight 4 tokens (16 FMAs per 8 loads; the old
  !> row-at-a-time loop re-read the whole x tile from L2 for every row).
  pure subroutine matmul_q_rows(q, gtype, n_in, x, y)
    integer(i8), intent(in)    :: q(:,:)
    integer,     intent(in)    :: gtype, n_in
    real(sp),    intent(in)    :: x(:,:)
    real(sp),    intent(inout) :: y(:,:)
    integer, parameter :: tile = 32, nr = 4
    real(sp) :: tmp(qk_max, nr), acc(nr, tile)
    real(sp) :: a11, a12, a13, a14, a21, a22, a23, a24, a31, a32, a33, a34, a41, a42, a43, a44
    real(sp) :: w1, w2, w3, w4, x1, x2, x3, x4
    integer  :: jg, j0, mr, r, t0, nt, t, b, i, bs, bb, nb, xo, n_tok, n_row, c1

    n_tok = size(x, 2); n_row = size(q, 2)
    bs = ggml_block_elems(gtype); bb = ggml_block_bytes(gtype)
    ! Small blocks (F16/BF16 elements, 32-weight blocks): dequantize 256 weights
    ! per call so the per-call overhead is amortised like the K-quants.
    if (bs < 256 .and. mod(n_in, 256) == 0) then
      bb = bb * (256 / bs); bs = 256
    else if (bs == 1) then
      bs = 32; bb = 64
    end if
    nb = n_in / bs
    do concurrent (jg = 0:(n_row - 1) / nr) default(none) &
        local(j0, mr, r, tmp, acc, t0, nt, t, b, i, xo, c1, w1, w2, w3, w4, x1, x2, x3, x4, &
              a11, a12, a13, a14, a21, a22, a23, a24, a31, a32, a33, a34, a41, a42, a43, a44) &
        shared(q, x, y, gtype, n_tok, n_row, bs, bb, nb)
      j0 = jg * nr + 1
      mr = min(nr, n_row - j0 + 1)
      do t0 = 1, n_tok, tile
        nt = min(tile, n_tok - t0 + 1)
        acc(:, 1:nt) = 0.0_sp
        do b = 0, nb - 1
          do r = 1, nr
            if (r <= mr) then
              call dequant_row(q(b * bb + 1:(b + 1) * bb, j0 + r - 1), gtype, bs, tmp(1:bs, r))
            else
              tmp(1:bs, r) = 0.0_sp
            end if
          end do
          xo = b * bs
          do t = 1, nt - 3, 4
            c1 = t0 + t - 1
            a11 = 0; a12 = 0; a13 = 0; a14 = 0; a21 = 0; a22 = 0; a23 = 0; a24 = 0
            a31 = 0; a32 = 0; a33 = 0; a34 = 0; a41 = 0; a42 = 0; a43 = 0; a44 = 0
            do i = 1, bs
              w1 = tmp(i, 1); w2 = tmp(i, 2); w3 = tmp(i, 3); w4 = tmp(i, 4)
              x1 = x(xo + i, c1); x2 = x(xo + i, c1 + 1); x3 = x(xo + i, c1 + 2); x4 = x(xo + i, c1 + 3)
              a11 = a11 + w1 * x1; a12 = a12 + w1 * x2; a13 = a13 + w1 * x3; a14 = a14 + w1 * x4
              a21 = a21 + w2 * x1; a22 = a22 + w2 * x2; a23 = a23 + w2 * x3; a24 = a24 + w2 * x4
              a31 = a31 + w3 * x1; a32 = a32 + w3 * x2; a33 = a33 + w3 * x3; a34 = a34 + w3 * x4
              a41 = a41 + w4 * x1; a42 = a42 + w4 * x2; a43 = a43 + w4 * x3; a44 = a44 + w4 * x4
            end do
            acc(1, t) = acc(1, t) + a11; acc(1, t + 1) = acc(1, t + 1) + a12
            acc(1, t + 2) = acc(1, t + 2) + a13; acc(1, t + 3) = acc(1, t + 3) + a14
            acc(2, t) = acc(2, t) + a21; acc(2, t + 1) = acc(2, t + 1) + a22
            acc(2, t + 2) = acc(2, t + 2) + a23; acc(2, t + 3) = acc(2, t + 3) + a24
            acc(3, t) = acc(3, t) + a31; acc(3, t + 1) = acc(3, t + 1) + a32
            acc(3, t + 2) = acc(3, t + 2) + a33; acc(3, t + 3) = acc(3, t + 3) + a34
            acc(4, t) = acc(4, t) + a41; acc(4, t + 1) = acc(4, t + 1) + a42
            acc(4, t + 2) = acc(4, t + 2) + a43; acc(4, t + 3) = acc(4, t + 3) + a44
          end do
          do t = nt - mod(nt, 4) + 1, nt                ! leftover tokens
            c1 = t0 + t - 1
            a11 = 0; a21 = 0; a31 = 0; a41 = 0
            do i = 1, bs
              x1 = x(xo + i, c1)
              a11 = a11 + tmp(i, 1) * x1; a21 = a21 + tmp(i, 2) * x1
              a31 = a31 + tmp(i, 3) * x1; a41 = a41 + tmp(i, 4) * x1
            end do
            acc(1, t) = acc(1, t) + a11; acc(2, t) = acc(2, t) + a21
            acc(3, t) = acc(3, t) + a31; acc(4, t) = acc(4, t) + a41
          end do
        end do
        y(j0:j0 + mr - 1, t0:t0 + nt - 1) = acc(1:mr, 1:nt)
      end do
    end do
  end subroutine matmul_q_rows

  ! ------------------------------------------------------ normalization -----

  !> o = w * x / sqrt(mean(x^2) + eps)
  pure subroutine rmsnorm(o, x, w, eps)
    real(sp), intent(out) :: o(:)
    real(sp), intent(in)  :: x(:), w(:), eps
    real(sp) :: ss
    ss = sum(x * x) / real(size(x), sp)
    o  = w * (x * (1.0_sp / sqrt(ss + eps)))
  end subroutine rmsnorm

  !> In-place RMSNorm of every head vector v(:,h) with shared weight w(head_dim).
  pure subroutine rmsnorm_heads(v, w, head_dim, n_heads, eps)
    integer,  intent(in)    :: head_dim, n_heads
    real(sp), intent(inout) :: v(head_dim, n_heads)
    real(sp), intent(in)    :: w(head_dim), eps
    integer  :: h
    real(sp) :: ss
    do concurrent (h = 1:n_heads) default(none) local(ss) shared(v, w, eps, head_dim)
      ss = sum(v(:, h) * v(:, h)) / real(head_dim, sp)
      v(:, h) = w * (v(:, h) * (1.0_sp / sqrt(ss + eps)))
    end do
  end subroutine rmsnorm_heads

  !> Numerically stable in-place softmax.
  pure subroutine softmax(x)
    real(sp), intent(inout) :: x(:)
    real(sp) :: mx
    if (size(x) == 0) return
    mx = maxval(x)
    x  = exp(x - mx)
    x  = x / sum(x)
  end subroutine softmax

  !> idx(1:k) = indices of the k largest x, largest first; ties go to the
  !> lower index (as a stable descending sort).  k <= size(x).
  pure subroutine topk_desc(x, k, idx)
    real(sp), intent(in)  :: x(:)
    integer,  intent(in)  :: k
    integer,  intent(out) :: idx(:)
    integer :: i, n, p
    n = 0                             ! idx(1:n) holds the best so far, sorted
    do i = 1, size(x)
      if (n < k) then
        n = n + 1
        p = n
      else if (x(i) > x(idx(k))) then
        p = k
      else
        cycle
      end if
      do while (p > 1)
        if (.not. (x(i) > x(idx(p - 1)))) exit
        idx(p) = idx(p - 1)
        p = p - 1
      end do
      idx(p) = i
    end do
  end subroutine topk_desc

  !> MoE router (llama.cpp build_moe_ffn, softmax gating): probabilities =
  !> softmax(logits) over all experts, the k most probable are selected
  !> (sel, 1-based), and their weights are the probabilities, divided by their
  !> sum when norm_w (Qwen3-MoE, Mixtral; equal to a softmax over the top-k
  !> logits).  logits is overwritten with the probabilities.
  pure subroutine moe_route(logits, k, norm_w, sel, wts)
    real(sp), intent(inout) :: logits(:)
    integer,  intent(in)    :: k
    logical,  intent(in)    :: norm_w
    integer,  intent(out)   :: sel(:)
    real(sp), intent(out)   :: wts(:)
    real(sp) :: s
    call softmax(logits)
    call topk_desc(logits, k, sel)
    wts(1:k) = logits(sel(1:k))
    if (norm_w) then
      s = max(sum(wts(1:k)), 6.103515625e-5_sp)   ! llama.cpp clamps to the smallest F16 normal
      wts(1:k) = wts(1:k) / s
    end if
  end subroutine moe_route

  elemental real(sp) function silu(x)
    real(sp), intent(in) :: x
    silu = x / (1.0_sp + exp(-x))
  end function silu

  !> SwiGLU gate: g <- silu(g) * u
  elemental subroutine swiglu(g, u)
    real(sp), intent(inout) :: g
    real(sp), intent(in)    :: u
    g = silu(g) * u
  end subroutine swiglu

  !> GEGLU gate (Gemma): g <- gelu(g) * u, tanh approximation as ggml_gelu
  elemental subroutine geglu(g, u)
    real(sp), intent(inout) :: g
    real(sp), intent(in)    :: u
    g = 0.5_sp * g * (1.0_sp + tanh(0.7978845608028654_sp * g * (1.0_sp + 0.044715_sp * g * g))) * u
  end subroutine geglu

  ! ------------------------------------------------------------- RoPE -------

  !> Rotate the first n_rot dims of every head of v(head_dim, n_heads) for
  !> absolute position `pos` (0-based).  `rope_type` selects the pairing:
  !> rope_norm (2i, 2i+1) or rope_neox (i, i + n_rot/2).
  !> freq_factors (n_rot/2, optional, Llama-3.1 `rope_freqs.weight`) divide
  !> each rotation frequency, as in llama.cpp.
  pure subroutine rope_apply(v, head_dim, n_heads, n_rot, pos, theta, rope_type, freq_factors)
    integer,  intent(in)    :: head_dim, n_heads, n_rot, pos, rope_type
    real(sp), intent(inout) :: v(head_dim, n_heads)
    real(sp), intent(in)    :: theta
    real(sp), intent(in), optional :: freq_factors(:)
    integer  :: i, h, i0, i1, half
    real(dp) :: ang
    real(sp) :: c, s, a, b

    half = n_rot / 2
    do i = 0, half - 1
      ang = real(pos, dp) * real(theta, dp)**(-2.0_dp * real(i, dp) / real(n_rot, dp))
      if (present(freq_factors)) ang = ang / real(freq_factors(i + 1), dp)
      c = real(cos(ang), sp); s = real(sin(ang), sp)
      if (rope_type == rope_neox) then
        i0 = i + 1; i1 = i + 1 + half
      else
        i0 = 2 * i + 1; i1 = 2 * i + 2
      end if
      do h = 1, n_heads
        a = v(i0, h); b = v(i1, h)
        v(i0, h) = a * c - b * s
        v(i1, h) = a * s + b * c
      end do
    end do
  end subroutine rope_apply

  ! -------------------------------------------------------- attention -------

  !> Causal grouped-query attention for one query position.
  !>   q(head_dim, n_heads), kc/vc(head_dim, n_kv_heads, max_seq) for one layer,
  !>   n_pos = number of cached positions (including the current one).
  !>   win > 0: sliding window, only the last win positions are visible;
  !>   cap > 0: scores -> cap * tanh(scores / cap) (Gemma 2).
  !> Query head h reads KV head (h-1)/(n_heads/n_kv_heads)+1.  Heads run in
  !> parallel; each owns column h of `att` and `o`, so there is no sharing.
  pure subroutine attention_gqa(q, kc, vc, head_dim, n_heads, n_kv_heads, max_seq, n_pos, att, o, win, cap)
    integer,  intent(in)    :: head_dim, n_heads, n_kv_heads, max_seq, n_pos
    integer,  intent(in), optional :: win
    real(sp), intent(in), optional :: cap
    real(sp), intent(in)    :: q(head_dim, n_heads)
    real(sp), intent(in)    :: kc(head_dim, n_kv_heads, max_seq), vc(head_dim, n_kv_heads, max_seq)
    real(sp), intent(inout) :: att(max_seq, n_heads)
    real(sp), intent(out)   :: o(head_dim, n_heads)
    call attention_gqa_heads(q, kc, vc, head_dim, n_heads, n_kv_heads, max_seq, n_pos, 1, n_heads, att, o, win, cap)
  end subroutine attention_gqa

  !> attention_gqa for query heads h0..h1 only (one thread's share).
  pure subroutine attention_gqa_heads(q, kc, vc, head_dim, n_heads, n_kv_heads, max_seq, n_pos, h0, h1, att, o, &
                                     win, cap)
    integer,  intent(in)    :: head_dim, n_heads, n_kv_heads, max_seq, n_pos, h0, h1
    integer,  intent(in), optional :: win
    real(sp), intent(in), optional :: cap
    real(sp), intent(in)    :: q(head_dim, n_heads)
    real(sp), intent(in)    :: kc(head_dim, n_kv_heads, max_seq), vc(head_dim, n_kv_heads, max_seq)
    real(sp), intent(inout) :: att(max_seq, n_heads)
    real(sp), intent(inout) :: o(head_dim, n_heads)
    integer  :: h, g, t, kv_mul, t0
    real(sp) :: scale, mx, ssum, c

    kv_mul = n_heads / n_kv_heads
    scale  = 1.0_sp / sqrt(real(head_dim, sp))
    t0 = 1
    if (present(win)) then
      if (win > 0) t0 = max(1, n_pos - win + 1)
    end if
    c = 0.0_sp
    if (present(cap)) c = cap
    do concurrent (h = h0:h1) default(none) local(g, t, mx, ssum) &
        shared(q, kc, vc, att, o, kv_mul, scale, n_pos, t0, c)
      g = (h - 1) / kv_mul + 1
      do t = t0, n_pos
        att(t, h) = sum(q(:, h) * kc(:, g, t)) * scale
      end do
      if (c > 0.0_sp) att(t0:n_pos, h) = c * tanh(att(t0:n_pos, h) / c)
      mx = maxval(att(t0:n_pos, h))
      att(t0:n_pos, h) = exp(att(t0:n_pos, h) - mx)
      ssum = sum(att(t0:n_pos, h))
      att(t0:n_pos, h) = att(t0:n_pos, h) / ssum
      o(:, h) = 0.0_sp
      do t = t0, n_pos
        o(:, h) = o(:, h) + att(t, h) * vc(:, g, t)
      end do
    end do
  end subroutine attention_gqa_heads

  !> 1-based index of the largest element.
  pure integer function argmax(x)
    real(sp), intent(in) :: x(:)
    argmax = maxloc(x, dim=1)
  end function argmax

end module fortinfer_math
