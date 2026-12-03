!> Unit tests for the numerical kernels in fortinfer_math.
program test_math
  use fortinfer_types
  use fortinfer_math
  use fortinfer_sampler, only: sort_desc
  use fortinfer_cuda, only: gpu_init, gpu_matmul_host, gpu_set_mmq, gpu_set_tc, gpu_has_tc, &
                            gpu_model_t, gpu_alloc, gpu_upload_vec, gpu_download_vec, gpu_kv_shift, &
                            gpu_attention_host, gpu_offload, gpu_free, gpu_set_kv_f16
  use fortinfer_transformer, only: kv_shift, moe_ffn_team, moe_ffn_batch, forward, forward_batch
  implicit none

  integer :: failures = 0

  ! the exact-equality tests check the FP32 kernels; test_fused_kernels checks
  ! the int8-activation decode kernels against them separately
  call set_cpu_int8(.false.)
  call test_half()
  call test_matvec()
  call test_quant_q8_0()
  call test_quant_q4_0()
  call test_quant_q2_q3_k()
  call test_fused_kernels()
  call test_matmul()
  call test_rmsnorm()
  call test_softmax()
  call test_silu()
  call test_rope()
  call test_attention()
  call test_sort()
  call test_topk_route()
  call test_moe_ffn()
  call test_moe_gpu()
  call test_gpu_kernels()
  call test_kv_shift()
  call test_gpu_attention()

  if (failures > 0) then
    print '(i0,a)', failures, ' test(s) FAILED'
    error stop 1
  end if
  print '(a)', 'all math tests passed'

contains

  subroutine check(name, cond)
    character(len=*), intent(in) :: name
    logical, intent(in) :: cond
    if (cond) then
      print '(a)', '  PASS  ' // name
    else
      print '(a)', '  FAIL  ' // name
      failures = failures + 1
    end if
  end subroutine check

  logical function close_to(a, b, tol)
    real(sp), intent(in) :: a, b, tol
    close_to = abs(a - b) <= tol * max(1.0_sp, abs(b))
  end function close_to

  subroutine test_half()
    call check('fp16 1.0',       half_to_single(15360) == 1.0_sp)          ! 0x3C00
    call check('fp16 -2.0',      half_to_single(49152) == -2.0_sp)         ! 0xC000
    call check('fp16 65504',     half_to_single(31743) == 65504.0_sp)      ! 0x7BFF
    call check('fp16 0.5',       half_to_single(14336) == 0.5_sp)          ! 0x3800
    call check('fp16 subnormal', close_to(half_to_single(1), 5.9604645e-8_sp, 1e-6_sp))
    call check('fp16 zero',      half_to_single(0) == 0.0_sp)
    call check('bf16 1.0',       bf16_to_single(16256) == 1.0_sp)          ! 0x3F80
    call check('bf16 -3.0',      bf16_to_single(49216) == -3.0_sp)         ! 0xC040
  end subroutine test_half

  subroutine test_matvec()
    real(sp) :: w(37, 11), x(37), y(11), ref(11)
    type(qmatrix_t) :: m
    call random_number(w); call random_number(x)
    w = w - 0.5_sp
    ref = matmul(transpose(w), x)
    call matvec_f32(w, x, y)
    call check('matvec_f32 vs matmul', maxval(abs(y - ref)) < 1e-4_sp)
    m%gtype = ggml_f32; m%n_in = 37; m%n_out = 11; m%f = w
    y = 0
    call matvec(m, x, y)
    call check('matvec(qmatrix f32)', maxval(abs(y - ref)) < 1e-4_sp)
  end subroutine test_matvec

  !> Build a Q8_0 block by hand and check dequant + quantized dot.
  subroutine test_quant_q8_0()
    integer(i8) :: blk(34)
    real(sp) :: y(32), x(32), ref
    integer :: j
    blk(1) = int(0, i8); blk(2) = int(56, i8)       ! fp16 0x3800 = 0.5
    do j = 1, 32
      blk(2 + j) = int(j - 16, i8)
    end do
    call dequant_block(blk, ggml_q8_0, y)
    call check('q8_0 dequant', all([(y(j) == 0.5_sp * real(j - 16, sp), j = 1, 32)]))
    x = 1.0_sp
    ref = sum(y)
    call check('q8_0 row dot', close_to(qrow_dot(blk, ggml_q8_0, 32, x), ref, 1e-6_sp))
  end subroutine test_quant_q8_0

  subroutine test_quant_q4_0()
    integer(i8) :: blk(18)
    real(sp) :: y(32)
    integer :: j
    blk(1) = int(0, i8); blk(2) = int(60, i8)       ! fp16 0x3C00 = 1.0
    do j = 1, 16
      blk(2 + j) = int(ior(mod(j - 1, 16), ishft(15 - mod(j - 1, 16), 4)), i8)
    end do
    call dequant_block(blk, ggml_q4_0, y)
    call check('q4_0 low nibbles',  all([(y(j) == real(j - 1 - 8, sp), j = 1, 16)]))
    call check('q4_0 high nibbles', all([(y(16 + j) == real(15 - (j - 1) - 8, sp), j = 1, 16)]))
  end subroutine test_quant_q4_0

  !> Hand-built Q2_K / Q3_K blocks: one 2-bit plane per 32 outputs.
  subroutine test_quant_q2_q3_k()
    integer(i8) :: b2(84), b3(110)
    real(sp) :: y(256)
    b2 = 0_i8
    b2(1:16) = int(33, i8)                        ! 0x21: scale 1, min 2
    b2(17) = int(-28, i8)                         ! 0xE4: planes 0,1,2,3 = 0,1,2,3
    b2(81) = 0_i8; b2(82) = int(60, i8)           ! d = 1.0
    b2(83) = 0_i8; b2(84) = int(56, i8)           ! dmin = 0.5
    call dequant_block(b2, ggml_q2_k, y)
    call check('q2_k planes', all(y([1, 33, 65, 97]) == [-1.0_sp, 0.0_sp, 1.0_sp, 2.0_sp]) .and. y(2) == -1.0_sp)

    b3 = 0_i8
    b3(1:32) = -1_i8                              ! hmask: high bit set -> no -4
    b3(1) = int(-2, i8)                           ! ... except plane 0 of byte 0
    b3(33) = int(-28, i8)                         ! 0xE4
    b3(97:104) = int(17, i8)                      ! low nibbles 1
    b3(105:108) = int(-86, i8)                    ! 0xAA: high bits 2 -> scale 33 - 32 = 1
    b3(109) = 0_i8; b3(110) = int(60, i8)         ! d = 1.0
    call dequant_block(b3, ggml_q3_k, y)
    call check('q3_k planes + hmask', all(y([1, 33, 65, 97]) == [-4.0_sp, 1.0_sp, 2.0_sp, 3.0_sp]) .and. y(2) == 0.0_sp)
  end subroutine test_quant_q2_q3_k

  !> GPU kernels (mat-vec, dp4a and FP32 mat-mul) against the CPU path for
  !> every weight type.  Skipped when no CUDA driver / device is present.
  subroutine test_gpu_kernels()
    integer, parameter :: n_out = 45, n_tok = 37
    integer, parameter :: types(13) = [ggml_f32, ggml_f16, ggml_bf16, ggml_q4_0, ggml_q4_1, ggml_q5_0, &
                                       ggml_q5_1, ggml_q8_0, ggml_q2_k, ggml_q3_k, ggml_q4_k, ggml_q5_k, ggml_q6_k]
    integer, parameter :: sizes(3) = [512, 2304, 640]   ! 640: partial last 256-step (Gemma 3)
    type(qmatrix_t) :: m
    real(sp), allocatable :: x(:,:), y(:,:), ref(:,:), r(:)
    logical :: ok
    character(len=:), allocatable :: msg
    integer :: k, t, gt, n_in, si, mode
    real(sp) :: err, tol
    character(len=8) :: tag
    character(len=12), parameter :: modes(5) = ['mat-vec     ', 'mat-mul dp4a', 'mat-mul fp32', 'mat-mul tc  ', 'mat-vec int8']

    call gpu_init(ok, msg)
    if (.not. ok) then
      print '(a)', '  SKIP  GPU kernels (' // msg // ')'
      return
    end if
    do si = 1, size(sizes)
      n_in = sizes(si)
      allocate(x(n_in, n_tok), ref(n_out, n_tok), y(n_out, n_tok), r(4 * n_in * n_out))
      call random_number(x); x = x - 0.5_sp
      do k = 1, size(types)
        gt = types(k)
        if (mod(n_in, 256) /= 0 .and. any(gt == [ggml_q2_k, ggml_q3_k, ggml_q4_k, ggml_q5_k, ggml_q6_k])) cycle
        call random_matrix(gt, n_in, n_out, r, m)
        do t = 1, n_tok
          call matvec(m, x(:, t), ref(:, t))
        end do
        do mode = 1, 5   ! mat-vec, dp4a, FP32, tensor cores, int8 mat-vec (Q4_K / Q5_K / Q6_K dp4a)
          if (mode == 4 .and. .not. gpu_has_tc()) cycle
          call gpu_set_mmq(mode == 2 .or. mode >= 4)
          call gpu_set_tc(mode == 4)
          y = 0
          if (mode == 1 .or. mode == 5) then
            call gpu_matmul_host(m, x(:, 1:1), y(:, 1:1))
            err = maxval(abs(y(:, 1) - ref(:, 1)))
          else
            call gpu_matmul_host(m, x, y)
            err = maxval(abs(y - ref))
          end if
          tol = merge(2e-2_sp, 1e-3_sp, mode == 2 .or. mode >= 4) * max(1.0_sp, maxval(abs(ref)))
          write (tag, '(i0)') n_in
          call check('gpu ' // ggml_type_name(gt) // ' n_in=' // trim(tag) // ' ' // &
                     trim(modes(mode)), err <= tol)
        end do
      end do
      deallocate(x, ref, y, r)
    end do
    call gpu_set_mmq(.true.); call gpu_set_tc(.true.)
  end subroutine test_gpu_kernels

  !> Context shift: cache filled with keys rotated to positions 0..5; dropping
  !> positions 1..2 (n_keep 1, d 2) must leave slot p+1 = key p+2 rotated to p.
  !> CPU (kv_shift) and GPU (gpu_kv_shift: DtoD moves + fi_rope with pos -d).
  subroutine test_kv_shift()
    integer, parameter :: hd = 8, nkv = 2, ns = 6, n_keep = 1, d = 2
    type(model_config_t)  :: cfg
    type(model_weights_t) :: w
    type(run_state_t)     :: s
    type(gpu_model_t)     :: g, none
    real(sp) :: kr(hd, nkv, ns), vr(hd, nkv, ns), kexp(hd, nkv, ns), kg(hd * nkv * ns), vg(hd * nkv * ns)
    integer  :: p
    logical  :: ok
    character(len=:), allocatable :: msg

    cfg%dim = hd * nkv; cfg%hidden_dim = 8; cfg%vocab_size = 4; cfg%n_layers = 1
    cfg%n_heads = nkv; cfg%n_kv_heads = nkv; cfg%head_dim = hd; cfg%n_rot = hd
    cfg%max_seq = ns; cfg%rope_type = rope_neox; cfg%rope_theta = 10000.0_sp
    call alloc_run_state(cfg, s)
    call random_number(kr); call random_number(vr)
    do p = 0, ns - 1
      s%key_cache(:, :, p + 1, 1) = kr(:, :, p + 1)
      call rope_apply(s%key_cache(:, :, p + 1, 1), hd, nkv, hd, p, cfg%rope_theta, rope_neox)
      s%value_cache(:, :, p + 1, 1) = vr(:, :, p + 1)
    end do
    kexp = s%key_cache(:, :, :, 1)
    do p = n_keep, ns - d - 1                      ! expected: key p+d rotated to position p
      kexp(:, :, p + 1) = kr(:, :, p + d + 1)
      call rope_apply(kexp(:, :, p + 1), hd, nkv, hd, p, cfg%rope_theta, rope_neox)
    end do
    kg = reshape(s%key_cache(:, :, :, 1), [hd * nkv * ns])
    vg = reshape(s%value_cache(:, :, :, 1), [hd * nkv * ns])

    call kv_shift(cfg, w, s, none, n_keep, d, ns)
    call check('kv_shift CPU keys', maxval(abs(s%key_cache(:, :, 1:ns - d, 1) - kexp(:, :, 1:ns - d))) < 1e-5_sp)
    call check('kv_shift CPU values', maxval(abs(s%value_cache(:, :, n_keep + 1:ns - d, 1) - &
                                                 vr(:, :, n_keep + d + 1:ns))) == 0.0_sp)

    call gpu_init(ok, msg)
    if (.not. ok) return
    g%active = .true.; g%first_layer = 1
    allocate(g%layers(1))
    g%layers(1)%kcache = gpu_alloc(g, size(kg))
    g%layers(1)%vcache = gpu_alloc(g, size(vg))
    call gpu_upload_vec(g%layers(1)%kcache, kg)
    call gpu_upload_vec(g%layers(1)%vcache, vg)
    call gpu_kv_shift(cfg, g, n_keep, d, ns)
    call gpu_download_vec(kg, g%layers(1)%kcache)
    call gpu_download_vec(vg, g%layers(1)%vcache)
    call check('kv_shift GPU keys', maxval(abs(reshape(kg, [hd, nkv, ns]) - kexp)) < 1e-5_sp)
    call check('kv_shift GPU values', maxval(abs(reshape(vg(hd * nkv * n_keep + 1:hd * nkv * (ns - d)), &
               [hd, nkv, ns - d - n_keep]) - vr(:, :, n_keep + d + 1:ns))) == 0.0_sp)
  end subroutine test_kv_shift

  !> GPU attention kernels against CPU attention_gqa: decode (1 token) and
  !> prefill chunks crossing the 256-position chunk boundary, fp32 and fp16
  !> cache, tiled FP32 and tensor-core (mma f16) prefill, head_dim 64 and 128,
  !> GQA ratio 4; head_dim 256 (Gemma 2/3, 32-position tiles); with and
  !> without a sliding window of 100 positions plus a soft-cap (Gemma 2/3).
  subroutine test_gpu_attention()
    integer, parameter :: nh = 8, nkv = 2, pos0 = 300
    integer, parameter :: hds(3) = [64, 128, 256], ntoks(3) = [1, 37, 64]
    real(sp), allocatable :: q(:,:,:), k(:,:,:), v(:,:,:), o(:,:,:), ref(:,:,:), att(:,:)
    integer :: ih, it, t, hd, ntok, npos, mode, iv, win
    real(sp) :: cap
    logical :: ok
    character(len=:), allocatable :: msg
    character(len=64) :: name
    real(sp) :: err, tol

    call gpu_init(ok, msg)
    if (.not. ok) return
    do iv = 1, 2
    win = merge(0, 100, iv == 1); cap = merge(0.0_sp, 20.0_sp, iv == 1)
    do ih = 1, 3
      hd = hds(ih)
      do it = 1, 3
        ntok = ntoks(it); npos = pos0 + ntok
        allocate(q(hd, nh, ntok), k(hd, nkv, npos), v(hd, nkv, npos), o(hd, nh, ntok), &
                 ref(hd, nh, ntok), att(npos, nh))
        call random_number(q); call random_number(k); call random_number(v)
        q = 4 * q - 2; k = 2 * k - 1; v = 2 * v - 1       ! peaked enough softmax
        do t = 1, ntok
          call attention_gqa(q(:, :, t), k, v, hd, nh, nkv, npos, pos0 + t, att, ref(:, :, t), win, cap)
        end do
        do mode = 1, 3                       ! 1 fp32, 2 fp16 FP32-cores, 3 fp16 tensor cores
          if (mode == 3 .and. (.not. gpu_has_tc() .or. ntok == 1)) cycle
          call gpu_set_tc(mode == 3)
          call gpu_attention_host(q, k, v, pos0, mode >= 2, o, win, cap)
          err = maxval(abs(o - ref))
          tol = merge(1e-4_sp, 4e-3_sp, mode == 1)
          write (name, '(a,i0,a,i0,a,a)') 'attention hd ', hd, ' ntok ', ntok, ' ', &
            trim(merge('fp32 kv    ', 'fp16 kv    ', mode == 1)) // merge(' mma', '    ', mode == 3) // &
            merge('            ', ' window+cap ', iv == 1)
          call check(trim(name), err < tol)
          if (err >= tol) print '(a,es10.3)', '        max err ', err
        end do
        deallocate(q, k, v, o, ref, att)
      end do
    end do
    end do
    call gpu_set_tc(.true.)
  end subroutine test_gpu_attention

  !> Random weight matrix of type gt with sane fp16 scales (|d| ~ 1e-3).
  subroutine random_matrix(gt, n_in, n_out, r, m)
    integer, intent(in) :: gt, n_in, n_out
    real(sp), intent(inout) :: r(:)
    type(qmatrix_t), intent(out) :: m
    integer :: j, b, bb, nb, i
    integer :: hi(2), nh
    m%gtype = gt; m%n_in = n_in; m%n_out = n_out
    if (gt == ggml_f32) then
      allocate(m%f(n_in, n_out))
      call random_number(m%f)
      m%f = m%f - 0.5_sp
      return
    end if
    bb = ggml_block_bytes(gt); nb = n_in / ggml_block_elems(gt)
    m%row_bytes = int(nb, i64) * bb
    allocate(m%q(m%row_bytes, n_out))
    select case (gt)              ! 1-based offsets of the high bytes of fp16 scale fields
    case (ggml_q4_1, ggml_q5_1, ggml_q4_k, ggml_q5_k); hi = [2, 4];   nh = 2
    case (ggml_q2_k);                                  hi = [82, 84]; nh = 2
    case (ggml_q3_k);                                  hi = [110, 0]; nh = 1
    case (ggml_q6_k);                                  hi = [210, 0]; nh = 1
    case default;                                      hi = [2, 0];   nh = 1
    end select
    do j = 1, n_out
      call random_number(r(1:m%row_bytes))
      m%q(:, j) = int(int(r(1:m%row_bytes) * 256.0_sp) - 128, i8)
      if (gt == ggml_f16 .or. gt == ggml_bf16) then
        do i = 2, int(m%row_bytes), 2             ! small |w|: high byte 0x00..0x3A, random sign
          m%q(i, j) = int(mod(int(r(i) * 1000.0), 59) + merge(128, 0, r(i - 1) < 0.5) - &
                          merge(256, 0, r(i - 1) < 0.5), i8)
        end do
      else
        do b = 0, nb - 1
          m%q(b * bb + hi(1), j) = int(20, i8)
          if (nh == 2) m%q(b * bb + hi(2), j) = int(20, i8)
        end do
      end if
    end do
  end subroutine random_matrix

  !> Random K-quant / Q8_0 rows: fused kernels must equal dequant+dot.
  subroutine test_fused_kernels()
    integer, parameter :: n_in = 512, n_out = 7
    real(sp) :: x(n_in), y(n_out), ref(n_out), r(1024), y8(n_out)
    type(qmatrix_t) :: w
    integer :: t, gt, bb, nb, j, b
    integer, parameter :: types(10) = [ggml_q8_0, ggml_q4_0, ggml_q4_1, ggml_q5_0, ggml_q5_1, &
                                       ggml_q2_k, ggml_q3_k, ggml_q4_k, ggml_q5_k, ggml_q6_k]
    call random_number(x); x = x - 0.5_sp
    do t = 1, size(types)
      gt = types(t); bb = ggml_block_bytes(gt); nb = n_in / ggml_block_elems(gt)
      w%gtype = gt; w%n_in = n_in; w%n_out = n_out; w%row_bytes = int(bb * nb, i64)
      allocate(w%q(bb * nb, n_out))
      do j = 1, n_out
        call random_number(r)
        w%q(:, j) = int(int(r(1:bb * nb) * 256.0_sp) - 128, i8)
        do b = 0, nb - 1          ! sane fp16 scales (|d| ~ 1e-3): high byte of each scale field
          select case (gt)
          case (ggml_q8_0, ggml_q4_0, ggml_q5_0); w%q(b * bb + 2, j) = int(20, i8)
          case (ggml_q4_1, ggml_q5_1, ggml_q4_k, ggml_q5_k)
            w%q(b * bb + 2, j) = int(20, i8); w%q(b * bb + 4, j) = int(20, i8)
          case (ggml_q2_k); w%q(b * bb + 82, j) = int(20, i8); w%q(b * bb + 84, j) = int(20, i8)
          case (ggml_q3_k); w%q(b * bb + 110, j) = int(20, i8)
          case (ggml_q6_k); w%q(b * bb + 210, j) = int(20, i8)
          end select
        end do
        ref(j) = qrow_dot(w%q(:, j), gt, n_in, x)
      end do
      call matvec(w, x, y)
      call check('fused ' // trim(ggml_type_name(gt)) // ' == dequant+dot', &
                 maxval(abs(y - ref)) <= 1e-4_sp * max(1.0_sp, maxval(abs(ref))))
      ! int8 activations (per-32 scale): error ~ 1/254 of each |x| term
      call set_cpu_int8(.true., all=.true.)
      call matvec(w, x, y8)
      call set_cpu_int8(.false.)
      call check('int8 ' // trim(ggml_type_name(gt)) // ' ~ dequant+dot', &
                 maxval(abs(y8 - ref)) <= 2e-2_sp * maxval(abs(ref)) + 1e-3_sp)
      deallocate(w%q)
    end do
  end subroutine test_fused_kernels

  !> Batched matmul must reproduce per-token matvec for f32 and quantized W.
  subroutine test_matmul()
    integer, parameter :: n_in = 512, n_out = 9, n_tok = 37
    type(qmatrix_t) :: m
    real(sp), allocatable :: x(:,:), y(:,:), ref(:,:), r(:)
    integer :: t, k, gt, j, b
    integer, parameter :: types(4) = [ggml_f32, ggml_q8_0, ggml_q4_k, ggml_q6_k]
    character(len=4), parameter :: names(4) = ['f32 ', 'q8_0', 'q4_k', 'q6_k']
    allocate(x(n_in, n_tok), y(n_out, n_tok), ref(n_out, n_tok), r(n_in * n_out))
    call random_number(x); x = x - 0.5_sp
    do k = 1, 4
      gt = types(k)
      m = qmatrix_t()
      m%gtype = gt; m%n_in = n_in; m%n_out = n_out
      if (gt == ggml_f32) then
        call random_number(r)
        m%f = reshape(r - 0.5_sp, [n_in, n_out])
      else
        m%row_bytes = int(n_in / ggml_block_elems(gt), i64) * ggml_block_bytes(gt)
        allocate(m%q(m%row_bytes, n_out))
        do j = 1, n_out
          call random_number(r(1:m%row_bytes))
          m%q(:, j) = int(int(r(1:m%row_bytes) * 256.0_sp) - 128, i8)
          do b = 0, n_in / ggml_block_elems(gt) - 1
            select case (gt)
            case (ggml_q8_0); m%q(b * 34 + 2, j) = int(20, i8)
            case (ggml_q4_k); m%q(b * 144 + 2, j) = int(20, i8); m%q(b * 144 + 4, j) = int(20, i8)
            case (ggml_q6_k); m%q(b * 210 + 210, j) = int(20, i8)
            end select
          end do
        end do
      end if
      do t = 1, n_tok
        call matvec(m, x(:, t), ref(:, t))
      end do
      y = 0
      call matmul_w(m, x, y)
      call check('matmul ' // trim(names(k)) // ' == matvec per token', &
                 maxval(abs(y - ref)) <= 1e-4_sp * max(1.0_sp, maxval(abs(ref))))
    end do
  end subroutine test_matmul

  subroutine test_rmsnorm()
    real(sp) :: x(4), w(4), o(4), v(4, 2)
    x = [1.0_sp, 2.0_sp, 3.0_sp, 4.0_sp]
    w = 1.0_sp
    call rmsnorm(o, x, w, 0.0_sp)
    call check('rmsnorm unit rms', close_to(sqrt(sum(o * o) / 4.0_sp), 1.0_sp, 1e-5_sp))
    call check('rmsnorm value', close_to(o(1), 1.0_sp / sqrt(7.5_sp), 1e-5_sp))
    v(:, 1) = x; v(:, 2) = 2 * x
    call rmsnorm_heads(v, w, 4, 2, 0.0_sp)
    call check('rmsnorm_heads scale-invariant', maxval(abs(v(:, 1) - v(:, 2))) < 1e-5_sp)
  end subroutine test_rmsnorm

  subroutine test_softmax()
    real(sp) :: x(5)
    x = [1.0_sp, 2.0_sp, 3.0_sp, 1000.0_sp, -5.0_sp]
    call softmax(x)
    call check('softmax sums to 1', close_to(sum(x), 1.0_sp, 1e-5_sp))
    call check('softmax stable', close_to(x(4), 1.0_sp, 1e-5_sp))
    x = 0
    call softmax(x)
    call check('softmax uniform', all(abs(x - 0.2_sp) < 1e-6_sp))
  end subroutine test_softmax

  subroutine test_silu()
    real(sp) :: g(2), u(2)
    call check('silu(0)', silu(0.0_sp) == 0.0_sp)
    call check('silu(1)', close_to(silu(1.0_sp), 0.7310586_sp, 1e-5_sp))
    g = [1.0_sp, -1.0_sp]; u = [2.0_sp, 3.0_sp]
    call swiglu(g, u)
    call check('swiglu', close_to(g(1), 2 * 0.7310586_sp, 1e-5_sp) .and. &
                         close_to(g(2), 3 * (-0.2689414_sp), 1e-5_sp))
    ! gelu (tanh form): gelu(1) = 0.8411920, gelu(-1) = -0.1588080
    g = [1.0_sp, -1.0_sp]; u = [2.0_sp, 3.0_sp]
    call geglu(g, u)
    call check('geglu', close_to(g(1), 2 * 0.8411920_sp, 1e-5_sp) .and. &
                        close_to(g(2), 3 * (-0.1588080_sp), 1e-5_sp))
  end subroutine test_silu

  subroutine test_rope()
    real(sp) :: v(8, 2), v0(8, 2), a(8, 1), b(8, 1)
    real(sp) :: dot_ab
    call random_number(v); v0 = v
    call rope_apply(v, 8, 2, 8, 0, 10000.0_sp, rope_norm)
    call check('rope pos 0 identity', maxval(abs(v - v0)) < 1e-6_sp)
    call rope_apply(v, 8, 2, 8, 17, 10000.0_sp, rope_norm)
    call check('rope norm preserves length', close_to(norm2(v(:, 1)), norm2(v0(:, 1)), 1e-5_sp))
    v = v0
    call rope_apply(v, 8, 2, 8, 17, 10000.0_sp, rope_neox)
    call check('rope neox preserves length', close_to(norm2(v(:, 2)), norm2(v0(:, 2)), 1e-5_sp))
    ! first pair: theta^0 = 1 -> plain rotation by `pos` radians
    v = 0; v(1, 1) = 1
    call rope_apply(v, 8, 1, 8, 1, 10000.0_sp, rope_norm)
    call check('rope norm pair (1,2)', close_to(v(1, 1), cos(1.0_sp), 1e-6_sp) .and. &
                                       close_to(v(2, 1), sin(1.0_sp), 1e-6_sp))
    ! rope_freqs divisors: frequency / 2 at position 34 == position 17
    a = v0(:, 1:1); b = v0(:, 1:1)
    call rope_apply(a, 8, 1, 8, 34, 10000.0_sp, rope_norm, [2.0_sp, 2.0_sp, 2.0_sp, 2.0_sp])
    call rope_apply(b, 8, 1, 8, 17, 10000.0_sp, rope_norm)
    call check('rope freq_factors', maxval(abs(a - b)) < 1e-5_sp)
    ! linear scaling (factor 4) is folded into the divisors at load: pos 40 -> 10
    a = v0(:, 1:1); b = v0(:, 1:1)
    call rope_apply(a, 8, 1, 8, 40, 10000.0_sp, rope_neox, [1.0_sp, 1.0_sp, 1.0_sp, 1.0_sp] * 4.0_sp)
    call rope_apply(b, 8, 1, 8, 10, 10000.0_sp, rope_neox)
    call check('rope linear scaling', maxval(abs(a - b)) < 1e-5_sp)
    v = 0; v(1, 1) = 1
    call rope_apply(v, 8, 1, 8, 1, 10000.0_sp, rope_neox)
    call check('rope neox pair (1,5)', close_to(v(5, 1), sin(1.0_sp), 1e-6_sp))
    ! relative-position property: <R(p)a, R(p+d)b> depends only on d
    call random_number(a); call random_number(b)
    v(:, 1:1) = a; v0(:, 1:1) = b
    call rope_apply(v(:, 1:1), 8, 1, 8, 3, 10000.0_sp, rope_neox)
    call rope_apply(v0(:, 1:1), 8, 1, 8, 8, 10000.0_sp, rope_neox)
    dot_ab = sum(v(:, 1) * v0(:, 1))
    v(:, 1:1) = a; v0(:, 1:1) = b
    call rope_apply(v(:, 1:1), 8, 1, 8, 40, 10000.0_sp, rope_neox)
    call rope_apply(v0(:, 1:1), 8, 1, 8, 45, 10000.0_sp, rope_neox)
    call check('rope relative position', close_to(sum(v(:, 1) * v0(:, 1)), dot_ab, 1e-4_sp))
  end subroutine test_rope

  subroutine test_attention()
    integer, parameter :: hd = 4, nh = 4, nkv = 2, ms = 3
    real(sp) :: q(hd, nh), kc(hd, nkv, ms), vc(hd, nkv, ms), att(ms, nh), o(hd, nh)
    integer :: h, g
    call random_number(q); call random_number(kc); call random_number(vc)
    call attention_gqa(q, kc, vc, hd, nh, nkv, ms, 1, att, o)
    ok1: block
      logical :: good
      good = .true.
      do h = 1, nh
        g = (h - 1) / (nh / nkv) + 1
        good = good .and. maxval(abs(o(:, h) - vc(:, g, 1))) < 1e-6_sp
      end do
      call check('attention single position returns V (GQA mapping)', good)
    end block ok1
    call attention_gqa(q, kc, vc, hd, nh, nkv, ms, 3, att, o)
    call check('attention weights sum to 1', all(abs(sum(att(1:3, :), dim=1) - 1.0_sp) < 1e-5_sp))
    ! with identical keys the weights are uniform -> output = mean(V)
    kc(:, :, 2) = kc(:, :, 1); kc(:, :, 3) = kc(:, :, 1)
    call attention_gqa(q, kc, vc, hd, nh, nkv, ms, 3, att, o)
    call check('attention uniform -> mean(V)', &
      maxval(abs(o(:, 1) - sum(vc(:, 1, :), dim=2) / 3.0_sp)) < 1e-5_sp)
    ! sliding window of 2 at 3 positions == plain attention over positions 2..3
    window: block
      real(sp) :: o2(hd, nh), att2(ms, nh)
      call random_number(kc)
      call attention_gqa(q, kc, vc, hd, nh, nkv, ms, 3, att, o, win=2)
      call attention_gqa(q, kc(:, :, 2:3), vc(:, :, 2:3), hd, nh, nkv, 2, 2, att2, o2)
      call check('attention sliding window', maxval(abs(o - o2)) < 1e-6_sp)
      ! a soft-cap far above the scores changes (almost) nothing
      call attention_gqa(q, kc, vc, hd, nh, nkv, ms, 3, att, o2, cap=1.0e4_sp)
      call attention_gqa(q, kc, vc, hd, nh, nkv, ms, 3, att, o)
      call check('attention soft-cap', maxval(abs(o - o2)) < 1e-5_sp)
    end block window
  end subroutine test_attention

  subroutine test_sort()
    real(sp) :: p(6)
    integer  :: idx(6), j
    p = [0.1_sp, 0.5_sp, 0.05_sp, 0.2_sp, 0.15_sp, 0.0_sp]
    idx = [(j, j = 1, 6)]
    call sort_desc(p, idx)
    call check('sort_desc order', all(idx == [2, 4, 5, 1, 3, 6]))
  end subroutine test_sort

  !> Top-k selection and the MoE router weights (llama.cpp build_moe_ffn).
  subroutine test_topk_route()
    real(sp) :: x(6), lg(6), p(6), w(3), ref(3)
    integer  :: idx(6), sel(3)
    x = [0.1_sp, 0.5_sp, 0.3_sp, 0.5_sp, -1.0_sp, 0.9_sp]
    call topk_desc(x, 3, idx)
    call check('topk k=3, ties to lower index', all(idx(1:3) == [6, 2, 4]))
    call topk_desc(x, 6, idx)
    call check('topk k=n is a stable descending sort', all(idx == [6, 2, 4, 3, 1, 5]))
    call topk_desc(x, 1, idx)
    call check('topk k=1 is argmax', idx(1) == 6)

    lg = x
    p = exp(x - maxval(x)); p = p / sum(p)
    call moe_route(lg, 3, .false., sel, w)
    call check('route: probabilities over all experts', maxval(abs(lg - p)) < 1e-6_sp)
    call check('route: selected experts', all(sel == [6, 2, 4]))
    call check('route: unnormalised weights = probs (qwen2moe/olmoe)', maxval(abs(w - p([6, 2, 4]))) < 1e-6_sp)
    lg = x
    call moe_route(lg, 3, .true., sel, w)
    ref = exp(x([6, 2, 4]) - x(6)); ref = ref / sum(ref)
    call check('route: norm_w = softmax over the top-k (qwen3moe/mixtral)', &
               maxval(abs(w - ref)) < 1e-6_sp .and. abs(sum(w) - 1.0_sp) < 1e-6_sp)
  end subroutine test_topk_route

  !> MoE FFN on random stacked experts (Q4_K, with a qwen2moe shared expert):
  !> the decode path (moe_ffn_team) and the expert-grouped prefill path
  !> (moe_ffn_batch) must match a naive per-expert reference built from
  !> separate slices of the 3-D tensors.
  subroutine test_moe_ffn()
    integer, parameter :: d = 256, ff = 512, fs = 256, ne = 6, k = 2, n = 9
    type(model_config_t)  :: cfg
    type(layer_weights_t) :: lw
    type(run_state_t)     :: s
    type(batch_state_t)   :: b
    type(qmatrix_t)       :: sl
    real(sp), allocatable :: r(:), x(:,:), ref(:,:), h(:), h2(:), y(:), lg(:), yd(:,:)
    integer  :: t, i, e, sel(k)
    real(sp) :: w(k), g, tol
    logical  :: shared

    allocate(r(1048576), x(d, n), ref(d, n), h(max(ff, fs)), h2(max(ff, fs)), y(d), lg(ne), yd(d, n))
    do i = 1, 2
      shared = i == 2
      cfg = model_config_t()
      cfg%dim = d; cfg%hidden_dim = ff; cfg%n_heads = 1; cfg%head_dim = d; cfg%n_kv_heads = 1
      cfg%max_seq = 4; cfg%vocab_size = 4; cfg%n_layers = 1
      cfg%n_expert = ne; cfg%n_expert_used = k; cfg%ff_exp = ff
      cfg%moe_norm_w = .not. shared
      cfg%ff_shexp = merge(fs, 0, shared)
      lw = layer_weights_t()
      call random_matrix(ggml_f32,  d,  ne,      r, lw%w_gate_inp)
      call random_matrix(ggml_q4_k, d,  ff * ne, r, lw%w_gate_exps)
      call random_matrix(ggml_q4_k, d,  ff * ne, r, lw%w_up_exps)
      call random_matrix(ggml_q6_k, ff, d * ne,  r, lw%w_down_exps)
      if (shared) then
        call random_matrix(ggml_q8_0, d,  fs, r, lw%w_gate_sh)
        call random_matrix(ggml_q8_0, d,  fs, r, lw%w_up_sh)
        call random_matrix(ggml_q8_0, fs, d,  r, lw%w_down_sh)
        allocate(lw%gate_inp_sh(d))
        call random_number(lw%gate_inp_sh); lw%gate_inp_sh = lw%gate_inp_sh - 0.5_sp
      end if
      call random_number(x); x = x - 0.5_sp

      ! naive reference: expert e = its own (ff, d) qmatrix sliced from the stack
      do t = 1, n
        call matvec(lw%w_gate_inp, x(:, t), lg)
        call moe_route(lg, k, cfg%moe_norm_w, sel, w)
        ref(:, t) = 0
        do e = 1, k
          call slice(lw%w_gate_exps, sel(e), ff, sl); call matvec(sl, x(:, t), h(1:ff))
          call slice(lw%w_up_exps,   sel(e), ff, sl); call matvec(sl, x(:, t), h2(1:ff))
          call swiglu(h(1:ff), h2(1:ff))
          call slice(lw%w_down_exps, sel(e), d, sl);  call matvec(sl, h(1:ff), y)
          ref(:, t) = ref(:, t) + w(e) * y
        end do
        if (shared) then
          call matvec(lw%w_gate_sh, x(:, t), h(1:fs)); call matvec(lw%w_up_sh, x(:, t), h2(1:fs))
          call swiglu(h(1:fs), h2(1:fs))
          call matvec(lw%w_down_sh, h(1:fs), y)
          g = 1.0_sp / (1.0_sp + exp(-dot_product(lw%gate_inp_sh, x(:, t))))
          ref(:, t) = ref(:, t) + g * y
        end if
      end do
      tol = 1e-4_sp * max(1.0_sp, maxval(abs(ref)))

      call alloc_run_state(cfg, s)
      do t = 1, n
        s%xb = x(:, t)
        call moe_ffn_team(cfg, lw, s, 0, 1)
        yd(:, t) = s%xb2
      end do
      call check(merge('moe decode (shared expert)  ', 'moe decode                  ', shared), &
                 maxval(abs(yd - ref)) <= tol)
      call alloc_batch_state(cfg, b, n)
      b%xb(:, 1:n) = x
      call moe_ffn_batch(cfg, lw, b, n)
      call check(merge('moe prefill (shared expert)', 'moe prefill grouped/expert ', shared), &
                 maxval(abs(b%xb2(:, 1:n) - ref)) <= tol)
    end do
  end subroutine test_moe_ffn

  !> A 2-layer synthetic MoE model (OLMoE-style full q/k norm, qwen2moe shared
  !> expert, Q4_K / Q6_K / Q8_0 experts): prefill 7 tokens + decode 1 on the
  !> GPU must match the CPU logits, fully offloaded (FP32 and int8 kernels on
  !> the expert slices) and with one layer on each side.
  subroutine test_moe_gpu()
    integer, parameter :: d = 256, ff = 512, fs = 256, ne = 6, voc = 64
    type(model_config_t)  :: cfg
    type(model_weights_t) :: w, wg
    type(run_state_t)     :: s
    type(batch_state_t)   :: b
    type(gpu_model_t)     :: g
    real(sp), allocatable :: r(:), ref(:), got(:)
    integer  :: l, c, n_done, ngl
    logical  :: ok, mmq
    character(len=:), allocatable :: msg
    character(len=40) :: tag
    integer, parameter :: toks(7) = [3, 17, 5, 60, 22, 9, 41]

    call gpu_init(ok, msg)
    if (.not. ok) then
      print '(a)', '  SKIP  GPU MoE (' // msg // ')'
      return
    end if
    allocate(r(1048576), ref(voc), got(voc))
    cfg%arch = 'olmoe'; cfg%name = 'synthetic'
    cfg%dim = d; cfg%hidden_dim = ff; cfg%n_layers = 2; cfg%n_heads = 2; cfg%n_kv_heads = 2
    cfg%head_dim = 128; cfg%n_rot = 128; cfg%vocab_size = voc; cfg%ctx_train = 32; cfg%max_seq = 32
    cfg%rope_type = rope_neox; cfg%rope_theta = 10000.0_sp; cfg%norm_eps = 1e-5_sp
    cfg%has_qk_norm = .true.; cfg%qk_norm_full = .true.; cfg%tied_embeddings = .true.
    cfg%n_expert = ne; cfg%n_expert_used = 2; cfg%ff_exp = ff; cfg%ff_shexp = fs; cfg%moe_norm_w = .true.

    call random_matrix(ggml_f32, d, voc, r, w%token_embd)
    allocate(w%output_norm(d)); w%output_norm = 1
    allocate(w%layers(2))
    do l = 1, 2
      associate (lw => w%layers(l))
        allocate(lw%attn_norm(d), lw%ffn_norm(d), lw%q_norm(d), lw%k_norm(d), lw%gate_inp_sh(d))
        lw%attn_norm = 1; lw%ffn_norm = 1; lw%q_norm = 1; lw%k_norm = 1
        call random_number(lw%gate_inp_sh); lw%gate_inp_sh = lw%gate_inp_sh - 0.5_sp
        call random_matrix(ggml_q8_0, d, d, r, lw%wq)
        call random_matrix(ggml_q8_0, d, d, r, lw%wk)
        call random_matrix(ggml_q8_0, d, d, r, lw%wv)
        call random_matrix(ggml_q8_0, d, d, r, lw%wo)
        call random_matrix(ggml_f32,  d, ne, r, lw%w_gate_inp)
        call random_matrix(ggml_q4_k, d, ff * ne, r, lw%w_gate_exps)
        call random_matrix(ggml_q4_k, d, ff * ne, r, lw%w_up_exps)
        call random_matrix(ggml_q6_k, ff, d * ne, r, lw%w_down_exps)
        call random_matrix(ggml_q8_0, d, fs, r, lw%w_gate_sh)
        call random_matrix(ggml_q8_0, d, fs, r, lw%w_up_sh)
        call random_matrix(ggml_q8_0, fs, d, r, lw%w_down_sh)
      end associate
    end do

    call alloc_run_state(cfg, s)
    call alloc_batch_state(cfg, b, 8)
    call forward_batch(cfg, w, s, b, toks, 0, .false.)
    call forward(cfg, w, s, 11, size(toks), .true.)
    ref = s%logits

    call gpu_set_kv_f16(.false.)
    do c = 1, 3
      ngl = merge(1, -1, c == 3)
      mmq = c == 2
      call gpu_set_mmq(mmq)
      wg = w                                   ! gpu_offload releases the host copies
      call gpu_offload(cfg, wg, g, ngl, n_done, 8)
      call alloc_run_state(cfg, s, cfg%n_layers - n_done)
      call alloc_batch_state(cfg, b, 8)
      call forward_batch(cfg, wg, s, b, toks, 0, .false., g)
      call forward(cfg, wg, s, 11, size(toks), .true., g)
      got = s%logits
      call gpu_free(g)
      write (tag, '(a,i0,a,l1)') 'gpu MoE model ngl=', ngl, ' int8=', mmq
      ! int8 activations through 2 random layers: ~2-3 % of max |logit| measured
      ok = n_done == merge(1, 2, c == 3) .and. &
           maxval(abs(got - ref)) <= merge(6e-2_sp, 2e-3_sp, mmq) * max(1.0_sp, maxval(abs(ref)))
      call check(trim(tag) // ' == cpu', ok)
      if (.not. ok) print '(a,i0,a,es10.3,a,es10.3)', '        layers on gpu ', n_done, &
        ', max |gpu - cpu| ', maxval(abs(got - ref)), ' of ', maxval(abs(ref))
    end do
    call gpu_set_mmq(.true.)
    call gpu_set_kv_f16(.true.)
  end subroutine test_moe_gpu

  !> expert e (1-based) of a stacked qmatrix with rows_per rows per expert
  subroutine slice(m, e, rows_per, o)
    type(qmatrix_t), intent(in)  :: m
    integer,         intent(in)  :: e, rows_per
    type(qmatrix_t), intent(out) :: o
    o%gtype = m%gtype; o%n_in = m%n_in; o%n_out = rows_per; o%row_bytes = m%row_bytes
    o%q = m%q(:, (e - 1) * rows_per + 1:e * rows_per)
  end subroutine slice

end program test_math
