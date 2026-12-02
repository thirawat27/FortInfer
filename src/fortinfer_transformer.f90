!> Llama / Qwen2 / Qwen3 decoder forward pass: `forward` for one token
!> (generation) and `forward_batch` for a chunk of prompt tokens (prefill).
!>   x = embed(token)
!>   per layer:  x += Wo * GQA(RoPE(norm_qk(Wq h + bq)), RoPE(norm_qk(Wk h + bk)), Wv h + bv),
!>               h = RMSNorm(x)
!>               x += Wdown * (silu(Wgate h') * (Wup h')),  h' = RMSNorm(x)
!>   logits = Wout * RMSNorm(x)
module fortinfer_transformer
  use fortinfer_types
  use fortinfer_math
  use omp_lib, only: omp_get_wtime   ! PROFTMP
  use fortinfer_cuda, only: gpu_model_t, gpu_layer_forward, gpu_output, gpu_upload_vec, gpu_download_vec, &
                            gpu_upload_mat, gpu_column, gpu_kv_shift
  implicit none
  private

  public :: forward, forward_batch, embed_token, kv_shift

contains

  !> Context shift (like llama.cpp): forget cache positions n_keep .. n_keep+d-1
  !> (0-based) of a cache holding n_past positions.  Later entries move down by d
  !> and their keys are re-rotated by -d positions, which is exact because RoPE
  !> is a rotation linear in the position: R(p - d) = R(-d) R(p).  The caller
  !> continues at position n_past - d.  CPU layers here, GPU layers on the device.
  subroutine kv_shift(cfg, w, s, gpu, n_keep, d, n_past)
    type(model_config_t),  intent(in)    :: cfg
    type(model_weights_t), intent(in)    :: w
    type(run_state_t),     intent(inout) :: s
    type(gpu_model_t),     intent(in)    :: gpu
    integer,               intent(in)    :: n_keep, d, n_past
    integer :: l, p, a, b

    if (d <= 0 .or. n_keep + d > n_past) return
    a = n_keep + 1                       ! first destination slot (1-based)
    b = n_past - d                       ! last destination slot
    if (allocated(s%key_cache)) then
      do l = 1, size(s%key_cache, 4)
        if (b >= a) then
          ! Fortran array assignment handles the overlapping move
          s%key_cache  (:, :, a:b, l) = s%key_cache  (:, :, a + d:b + d, l)
          s%value_cache(:, :, a:b, l) = s%value_cache(:, :, a + d:b + d, l)
          do p = a, b
            call rope_apply(s%key_cache(:, :, p, l), cfg%head_dim, cfg%n_kv_heads, cfg%n_rot, -d, &
                            cfg%rope_theta, cfg%rope_type, w%rope_freqs)
          end do
        end if
      end do
    end if
    call gpu_kv_shift(cfg, gpu, n_keep, d, n_past)
  end subroutine kv_shift

  !> x <- column `token` (0-based) of the embedding matrix.
  pure subroutine embed_token(emb, token, x)
    type(qmatrix_t), intent(in)  :: emb
    integer,         intent(in)  :: token
    real(sp),        intent(out) :: x(:)
    if (emb%gtype == ggml_f32) then
      x = emb%f(:, token + 1)
    else
      call dequant_row(emb%q(:, token + 1), emb%gtype, emb%n_in, x)
    end if
  end subroutine embed_token

  !> Run one decoder step for `token` at absolute position `pos` (both 0-based),
  !> appending K/V to the cache.  Logits are produced only when want_logits.
  !> With an active `gpu`, layers >= gpu%first_layer (and the output head when
  !> offloaded) run on the GPU; the residual stream crosses PCIe once.
  subroutine forward(cfg, w, s, token, pos, want_logits, gpu)
    type(model_config_t),  intent(in)    :: cfg
    type(model_weights_t), intent(in)    :: w
    type(run_state_t),     intent(inout) :: s
    integer,               intent(in)    :: token, pos
    logical,               intent(in)    :: want_logits
    type(gpu_model_t), intent(in), optional :: gpu
    integer :: l, hd, nh, nkv, n_cpu
    logical :: use_gpu
    real(8), save :: tp(5) = 0; integer, save :: ncall = 0; real(8) :: t0, t1   ! PROFTMP

    hd = cfg%head_dim; nh = cfg%n_heads; nkv = cfg%n_kv_heads
    use_gpu = .false.
    if (present(gpu)) use_gpu = gpu%active
    n_cpu = cfg%n_layers
    if (use_gpu) n_cpu = gpu%first_layer - 1
    t0 = omp_get_wtime()   ! PROFTMP
    call embed_token(w%token_embd, token, s%x)
    t1 = omp_get_wtime(); tp(1) = tp(1) + t1 - t0; t0 = t1   ! PROFTMP

    do l = 1, n_cpu
      associate (lw => w%layers(l))
        ! ---- attention block
        call rmsnorm(s%xb, s%x, lw%attn_norm, cfg%norm_eps)
        call matvec(lw%wq, s%xb, s%q)
        call matvec(lw%wk, s%xb, s%k)
        call matvec(lw%wv, s%xb, s%v)
        if (cfg%has_qkv_bias) then
          s%q = s%q + lw%bq
          s%k = s%k + lw%bk
          s%v = s%v + lw%bv
        end if
        if (cfg%has_qk_norm) then
          call rmsnorm_heads(s%q, lw%q_norm, hd, nh,  cfg%norm_eps)
          call rmsnorm_heads(s%k, lw%k_norm, hd, nkv, cfg%norm_eps)
        end if
        call rope_apply(s%q, hd, nh,  cfg%n_rot, pos, cfg%rope_theta, cfg%rope_type, w%rope_freqs)
        call rope_apply(s%k, hd, nkv, cfg%n_rot, pos, cfg%rope_theta, cfg%rope_type, w%rope_freqs)

        s%key_cache  (:, :, pos + 1, l) = reshape(s%k, [hd, nkv])
        s%value_cache(:, :, pos + 1, l) = reshape(s%v, [hd, nkv])

        t1 = omp_get_wtime(); tp(2) = tp(2) + t1 - t0; t0 = t1   ! PROFTMP
        call attention_gqa(s%q, s%key_cache(:, :, :, l), s%value_cache(:, :, :, l), &
                           hd, nh, nkv, cfg%max_seq, pos + 1, s%att, s%att_out)
        t1 = omp_get_wtime(); tp(3) = tp(3) + t1 - t0; t0 = t1   ! PROFTMP
        call matvec(lw%wo, s%att_out, s%xb2)
        s%x = s%x + s%xb2

        ! ---- SwiGLU feed-forward block
        call rmsnorm(s%xb, s%x, lw%ffn_norm, cfg%norm_eps)
        call matvec(lw%w_gate, s%xb, s%hb)
        call matvec(lw%w_up,   s%xb, s%hb2)
        call swiglu(s%hb, s%hb2)
        call matvec(lw%w_down, s%hb, s%xb2)
        s%x = s%x + s%xb2
      end associate
      t1 = omp_get_wtime(); tp(2) = tp(2) + t1 - t0; t0 = t1   ! PROFTMP
    end do

    if (use_gpu) then
      call gpu_upload_vec(gpu%x, s%x)
      do l = gpu%first_layer, cfg%n_layers
        call gpu_layer_forward(cfg, gpu, l, pos, 1)
      end do
      if (gpu%output_on_gpu) then
        if (want_logits) call gpu_output(cfg, gpu, s%logits, 1)
        return
      end if
      call gpu_download_vec(s%x, gpu%x)
    end if

    if (want_logits) then
      call rmsnorm(s%xb, s%x, w%output_norm, cfg%norm_eps)
      if (cfg%tied_embeddings) then
        call matvec(w%token_embd, s%xb, s%logits)
      else
        call matvec(w%output, s%xb, s%logits)
      end if
    end if
    t1 = omp_get_wtime(); tp(4) = tp(4) + t1 - t0; ncall = ncall + 1   ! PROFTMP
    if (mod(ncall, 64) == 0) write(0, '(a,4f9.2)') 'PROF ms/tok embd layers attn head:', tp(1:4) / 64 * 1d3   ! PROFTMP
    if (mod(ncall, 64) == 0) tp = 0   ! PROFTMP
  end subroutine forward

  !> Prefill: run tokens(1:n) at positions pos0 .. pos0+n-1 (0-based) through
  !> the model in one pass.  Weight matrices are streamed once per chunk
  !> (mat-mul instead of n mat-vecs); attention stays causal because query k
  !> only sees cache positions <= pos0+k-1.  Logits (if wanted) are for the
  !> last token.  n must not exceed b%n_max (and gpu%n_batch on the GPU).
  subroutine forward_batch(cfg, w, s, b, tokens, pos0, want_logits, gpu)
    type(model_config_t),  intent(in)    :: cfg
    type(model_weights_t), intent(in)    :: w
    type(run_state_t),     intent(inout) :: s
    type(batch_state_t),   intent(inout) :: b
    integer,               intent(in)    :: tokens(:), pos0
    logical,               intent(in)    :: want_logits
    type(gpu_model_t), intent(in), optional :: gpu
    real(sp), allocatable :: att(:,:)
    integer :: l, t, n, hd, nh, nkv, n_cpu, pos
    logical :: use_gpu

    n = size(tokens)
    hd = cfg%head_dim; nh = cfg%n_heads; nkv = cfg%n_kv_heads
    use_gpu = .false.
    if (present(gpu)) use_gpu = gpu%active
    n_cpu = cfg%n_layers
    if (use_gpu) n_cpu = gpu%first_layer - 1

    do t = 1, n
      call embed_token(w%token_embd, tokens(t), b%x(:, t))
    end do

    do l = 1, n_cpu
      associate (lw => w%layers(l), x => b%x(:, 1:n), xb => b%xb(:, 1:n), xb2 => b%xb2(:, 1:n))
        ! ---- attention block
        do t = 1, n
          call rmsnorm(b%xb(:, t), b%x(:, t), lw%attn_norm, cfg%norm_eps)
        end do
        call matmul_w(lw%wq, xb, b%q(:, 1:n))
        call matmul_w(lw%wk, xb, b%k(:, 1:n))
        call matmul_w(lw%wv, xb, b%v(:, 1:n))
        do t = 1, n
          pos = pos0 + t - 1
          if (cfg%has_qkv_bias) then
            b%q(:, t) = b%q(:, t) + lw%bq
            b%k(:, t) = b%k(:, t) + lw%bk
            b%v(:, t) = b%v(:, t) + lw%bv
          end if
          if (cfg%has_qk_norm) then
            call rmsnorm_heads(b%q(:, t), lw%q_norm, hd, nh,  cfg%norm_eps)
            call rmsnorm_heads(b%k(:, t), lw%k_norm, hd, nkv, cfg%norm_eps)
          end if
          call rope_apply(b%q(:, t), hd, nh,  cfg%n_rot, pos, cfg%rope_theta, cfg%rope_type, w%rope_freqs)
          call rope_apply(b%k(:, t), hd, nkv, cfg%n_rot, pos, cfg%rope_theta, cfg%rope_type, w%rope_freqs)
          s%key_cache  (:, :, pos + 1, l) = reshape(b%k(:, t), [hd, nkv])
          s%value_cache(:, :, pos + 1, l) = reshape(b%v(:, t), [hd, nkv])
        end do

        ! queries are independent once every K/V of the chunk is cached
        !$omp parallel default(none) shared(b, s, n, pos0, hd, nh, nkv, l, cfg) private(t, att)
        allocate(att(cfg%max_seq, nh))
        !$omp do schedule(dynamic)
        do t = 1, n
          call attention_gqa(b%q(:, t), s%key_cache(:, :, :, l), s%value_cache(:, :, :, l), &
                             hd, nh, nkv, cfg%max_seq, pos0 + t, att, b%att_out(:, t))
        end do
        !$omp end do
        deallocate(att)
        !$omp end parallel

        call matmul_w(lw%wo, b%att_out(:, 1:n), xb2)
        x = x + xb2

        ! ---- SwiGLU feed-forward block
        do t = 1, n
          call rmsnorm(b%xb(:, t), b%x(:, t), lw%ffn_norm, cfg%norm_eps)
        end do
        call matmul_w(lw%w_gate, xb, b%hb(:, 1:n))
        call matmul_w(lw%w_up,   xb, b%hb2(:, 1:n))
        call swiglu(b%hb(:, 1:n), b%hb2(:, 1:n))
        call matmul_w(lw%w_down, b%hb(:, 1:n), xb2)
        x = x + xb2
      end associate
    end do

    if (use_gpu) then
      call gpu_upload_mat(gpu%x, b%x(:, 1:n))
      do l = gpu%first_layer, cfg%n_layers
        call gpu_layer_forward(cfg, gpu, l, pos0, n)
      end do
      if (gpu%output_on_gpu) then
        if (want_logits) call gpu_output(cfg, gpu, s%logits, n)
        return
      end if
      call gpu_download_vec(b%x(:, n), gpu_column(gpu%x, cfg%dim, n))
    end if

    if (want_logits) then
      call rmsnorm(s%xb, b%x(:, n), w%output_norm, cfg%norm_eps)
      if (cfg%tied_embeddings) then
        call matvec(w%token_embd, s%xb, s%logits)
      else
        call matvec(w%output, s%xb, s%logits)
      end if
    end if
  end subroutine forward_batch

end module fortinfer_transformer
