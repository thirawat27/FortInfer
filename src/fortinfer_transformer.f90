!> Llama / Qwen2 / Qwen3 / Gemma decoder forward pass: `forward` for one token
!> (generation) and `forward_batch` for a chunk of prompt tokens (prefill).
!>   x = embed(token)
!>   per layer:  x += Wo * GQA(RoPE(norm_qk(Wq h + bq)), RoPE(norm_qk(Wk h + bk)), Wv h + bv),
!>               h = RMSNorm(x)
!>               x += Wdown * (silu(Wgate h') * (Wup h')),  h' = RMSNorm(x)
!>   logits = Wout * RMSNorm(x)
!> Gemma: x = embed * sqrt(dim), GEGLU instead of SwiGLU; Gemma 2/3 also
!> RMSNorm each block output before the residual add (post norms), use
!> sliding-window attention on most layers (Gemma 3: with their own RoPE base)
!> and Gemma 2 soft-caps attention scores and logits.
module fortinfer_transformer
  use fortinfer_types
  use fortinfer_math
  use fortinfer_lora, only: lora_add, lora_add_vec
  use fortinfer_cuda, only: gpu_model_t, gpu_layer_forward, gpu_output, gpu_upload_vec, gpu_download_vec, &
                            gpu_upload_mat, gpu_column, gpu_kv_shift, gpu_decode
  !$ use omp_lib, only: omp_get_thread_num, omp_get_num_threads, omp_get_max_threads
  implicit none
  private

  public :: forward, forward_batch, embed_token, kv_shift
  public :: moe_ffn_team, moe_ffn_batch   ! for the unit tests

contains

  !> RoPE of nheads head vectors v for layer l at position pos: local
  !> (sliding-window) layers of Gemma 3 use their own base and no rope_freqs.
  subroutine rope_layer(cfg, w, l, v, nheads, pos)
    type(model_config_t),  intent(in)    :: cfg
    type(model_weights_t), intent(in)    :: w
    integer,  intent(in)    :: l, nheads, pos
    real(sp), intent(inout) :: v(cfg%head_dim * nheads)
    if (layer_local_rope(cfg, l)) then
      call rope_apply(v, cfg%head_dim, nheads, cfg%n_rot, pos, cfg%rope_theta_swa, cfg%rope_type)
    else
      call rope_apply(v, cfg%head_dim, nheads, cfg%n_rot, pos, cfg%rope_theta, cfg%rope_type, w%rope_freqs)
    end if
  end subroutine rope_layer

  !> Gemma 2 final logit soft-capping (no-op otherwise).
  subroutine softcap_logits(cfg, logits)
    type(model_config_t), intent(in)    :: cfg
    real(sp),             intent(inout) :: logits(:)
    if (cfg%final_softcap > 0.0_sp) logits = cfg%final_softcap * tanh(logits / cfg%final_softcap)
  end subroutine softcap_logits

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
            call rope_layer(cfg, w, l, s%key_cache(:, :, p, l), cfg%n_kv_heads, -d)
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
    integer :: l, hd, nh, nkv, n_cpu, tid, nt, j0, j1, n_team
    logical :: use_gpu

    hd = cfg%head_dim; nh = cfg%n_heads; nkv = cfg%n_kv_heads
    use_gpu = .false.
    if (present(gpu)) use_gpu = gpu%active
    n_cpu = cfg%n_layers
    if (use_gpu) n_cpu = gpu%first_layer - 1
    call embed_token(w%token_embd, token, s%x)
    if (cfg%embd_scale /= 1.0_sp) s%x = s%x * cfg%embd_scale

    ! One parallel region for all CPU layers: each thread computes its share of
    ! every mat-vec and of the attention heads, and the threads meet at
    ! team_barrier (a spin barrier) instead of forking a region per mat-vec.
    ! Small serial steps (norms, RoPE, residuals) run on thread 0.  The team uses
    ! 3/4 of the OpenMP threads: with every SMT sibling busy-waiting in the
    ! barrier, decode was ~30 % slower (Ryzen 8845HS: 16 threads 44, 12 threads
    ! 62 tok/s on Qwen3-0.6B Q8_0).
    tid = 0; nt = 1; n_team = 1
    !$ n_team = max(1, (3 * omp_get_max_threads()) / 4)
    !$omp parallel default(shared) private(l, tid, nt, j0, j1) num_threads(n_team)
    !$ tid = omp_get_thread_num(); nt = omp_get_num_threads()
    do l = 1, n_cpu
      associate (lw => w%layers(l))
        ! ---- attention block
        if (tid == 0) call rmsnorm(s%xb, s%x, lw%attn_norm, cfg%norm_eps)
        call team_barrier(nt)
        call matvec_part(lw%wq, s%xb, s%q, tid, nt)
        call matvec_part(lw%wk, s%xb, s%k, tid, nt)
        call matvec_part(lw%wv, s%xb, s%v, tid, nt)
        call team_barrier(nt)
        if (tid == 0) then
          call lora_add_vec(l, 1, s%xb, s%q)       ! no-op without an adapter
          call lora_add_vec(l, 2, s%xb, s%v)
          if (cfg%has_qkv_bias) then
            s%q = s%q + lw%bq
            s%k = s%k + lw%bk
            s%v = s%v + lw%bv
          end if
          if (cfg%qk_norm_full) then
            call rmsnorm_heads(s%q, lw%q_norm, hd * nh,  1, cfg%norm_eps)
            call rmsnorm_heads(s%k, lw%k_norm, hd * nkv, 1, cfg%norm_eps)
          else if (cfg%has_qk_norm) then
            call rmsnorm_heads(s%q, lw%q_norm, hd, nh,  cfg%norm_eps)
            call rmsnorm_heads(s%k, lw%k_norm, hd, nkv, cfg%norm_eps)
          end if
          call rope_layer(cfg, w, l, s%q, nh,  pos)
          call rope_layer(cfg, w, l, s%k, nkv, pos)
          s%key_cache  (:, :, pos + 1, l) = reshape(s%k, [hd, nkv])
          s%value_cache(:, :, pos + 1, l) = reshape(s%v, [hd, nkv])
        end if
        call team_barrier(nt)
        call team_range(nh, tid, nt, j0, j1)
        if (j0 <= j1) call attention_gqa_heads(s%q, s%key_cache(:, :, :, l), s%value_cache(:, :, :, l), &
                                               hd, nh, nkv, cfg%max_seq, pos + 1, j0, j1, s%att, s%att_out, &
                                               layer_window(cfg, l), cfg%attn_softcap)
        call team_barrier(nt)
        call matvec_part(lw%wo, s%att_out, s%xb2, tid, nt)
        call team_barrier(nt)

        ! ---- SwiGLU / GEGLU feed-forward block
        if (tid == 0) then
          if (cfg%has_post_norm) then
            call rmsnorm(s%xb, s%xb2, lw%post_attn_norm, cfg%norm_eps)
            s%x = s%x + s%xb
          else
            s%x = s%x + s%xb2
          end if
          call rmsnorm(s%xb, s%x, lw%ffn_norm, cfg%norm_eps)
        end if
        call team_barrier(nt)
        if (cfg%n_expert > 0) then
          call moe_ffn_team(cfg, lw, s, tid, nt)
        else
          call matvec_part(lw%w_gate, s%xb, s%hb, tid, nt)
          call matvec_part(lw%w_up,   s%xb, s%hb2, tid, nt)
          ! gate and up have the same rows per thread, so SwiGLU needs no barrier
          call team_range(size(s%hb), tid, nt, j0, j1)
          if (j0 <= j1) then
            if (cfg%ffn_gelu) then
              call geglu(s%hb(j0:j1), s%hb2(j0:j1))
            else
              call swiglu(s%hb(j0:j1), s%hb2(j0:j1))
            end if
          end if
          call team_barrier(nt)
          call matvec_part(lw%w_down, s%hb, s%xb2, tid, nt)
          call team_barrier(nt)
        end if
        if (tid == 0) then
          if (cfg%has_post_norm) then
            call rmsnorm(s%xb, s%xb2, lw%post_ffn_norm, cfg%norm_eps)
            s%x = s%x + s%xb
          else
            s%x = s%x + s%xb2
          end if
        end if
      end associate
    end do
    !$omp end parallel

    if (use_gpu) then
      call gpu_upload_vec(gpu%x, s%x)
      if (gpu%output_on_gpu .and. want_logits) then
        call gpu_decode(cfg, gpu, pos, s%logits)    ! CUDA graph when available
        call softcap_logits(cfg, s%logits)
        return
      end if
      do l = gpu%first_layer, cfg%n_layers
        call gpu_layer_forward(cfg, gpu, l, pos, 1)
      end do
      if (gpu%output_on_gpu) then
        if (want_logits) then
          call gpu_output(cfg, gpu, s%logits, 1)
          call softcap_logits(cfg, s%logits)
        end if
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
      call softcap_logits(cfg, s%logits)
    end if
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
    if (cfg%embd_scale /= 1.0_sp) b%x(:, 1:n) = b%x(:, 1:n) * cfg%embd_scale

    do l = 1, n_cpu
      associate (lw => w%layers(l), x => b%x(:, 1:n), xb => b%xb(:, 1:n), xb2 => b%xb2(:, 1:n))
        ! ---- attention block
        !$omp parallel do default(shared) private(t)
        do t = 1, n
          call rmsnorm(b%xb(:, t), b%x(:, t), lw%attn_norm, cfg%norm_eps)
        end do
        !$omp end parallel do
        call matmul_w(lw%wq, xb, b%q(:, 1:n))
        call matmul_w(lw%wk, xb, b%k(:, 1:n))
        call matmul_w(lw%wv, xb, b%v(:, 1:n))
        call lora_add(l, 1, xb, b%q(:, 1:n))         ! no-op without an adapter
        call lora_add(l, 2, xb, b%v(:, 1:n))
        ! per token: bias, QK-norm, RoPE, cache store (independent cache slots)
        !$omp parallel do default(shared) private(t, pos)
        do t = 1, n
          pos = pos0 + t - 1
          if (cfg%has_qkv_bias) then
            b%q(:, t) = b%q(:, t) + lw%bq
            b%k(:, t) = b%k(:, t) + lw%bk
            b%v(:, t) = b%v(:, t) + lw%bv
          end if
          if (cfg%qk_norm_full) then
            call rmsnorm_heads(b%q(:, t), lw%q_norm, hd * nh,  1, cfg%norm_eps)
            call rmsnorm_heads(b%k(:, t), lw%k_norm, hd * nkv, 1, cfg%norm_eps)
          else if (cfg%has_qk_norm) then
            call rmsnorm_heads(b%q(:, t), lw%q_norm, hd, nh,  cfg%norm_eps)
            call rmsnorm_heads(b%k(:, t), lw%k_norm, hd, nkv, cfg%norm_eps)
          end if
          call rope_layer(cfg, w, l, b%q(:, t), nh,  pos)
          call rope_layer(cfg, w, l, b%k(:, t), nkv, pos)
          s%key_cache  (:, :, pos + 1, l) = reshape(b%k(:, t), [hd, nkv])
          s%value_cache(:, :, pos + 1, l) = reshape(b%v(:, t), [hd, nkv])
        end do
        !$omp end parallel do

        ! queries are independent once every K/V of the chunk is cached
        !$omp parallel default(none) shared(b, s, n, pos0, hd, nh, nkv, l, cfg) private(t, att)
        allocate(att(cfg%max_seq, nh))
        !$omp do schedule(dynamic)
        do t = 1, n
          call attention_gqa(b%q(:, t), s%key_cache(:, :, :, l), s%value_cache(:, :, :, l), &
                             hd, nh, nkv, cfg%max_seq, pos0 + t, att, b%att_out(:, t), &
                             layer_window(cfg, l), cfg%attn_softcap)
        end do
        !$omp end do
        deallocate(att)
        !$omp end parallel

        call matmul_w(lw%wo, b%att_out(:, 1:n), xb2)
        call add_residual(lw%post_attn_norm)

        ! ---- SwiGLU / GEGLU feed-forward block
        !$omp parallel do default(shared) private(t)
        do t = 1, n
          call rmsnorm(b%xb(:, t), b%x(:, t), lw%ffn_norm, cfg%norm_eps)
        end do
        !$omp end parallel do
        if (cfg%n_expert > 0) then
          call moe_ffn_batch(cfg, lw, b, n)
        else
          call matmul_w(lw%w_gate, xb, b%hb(:, 1:n))
          call matmul_w(lw%w_up,   xb, b%hb2(:, 1:n))
          !$omp parallel do default(shared) private(t)
          do t = 1, n
            if (cfg%ffn_gelu) then
              call geglu(b%hb(:, t), b%hb2(:, t))
            else
              call swiglu(b%hb(:, t), b%hb2(:, t))
            end if
          end do
          !$omp end parallel do
          call matmul_w(lw%w_down, b%hb(:, 1:n), xb2)
        end if
        call add_residual(lw%post_ffn_norm)
      end associate
    end do

    if (use_gpu) then
      call gpu_upload_mat(gpu%x, b%x(:, 1:n))
      do l = gpu%first_layer, cfg%n_layers
        call gpu_layer_forward(cfg, gpu, l, pos0, n)
      end do
      if (gpu%output_on_gpu) then
        if (want_logits) then
          call gpu_output(cfg, gpu, s%logits, n)
          call softcap_logits(cfg, s%logits)
        end if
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
      call softcap_logits(cfg, s%logits)
    end if

  contains

    !> x += block output b%xb2, RMSNorm-ed with pw first when the model has
    !> post norms (pw is not referenced otherwise, so it may be unallocated)
    subroutine add_residual(pw)
      real(sp), allocatable, intent(in) :: pw(:)
      integer :: k
      !$omp parallel do default(shared) private(k)
      do k = 1, n
        if (cfg%has_post_norm) then
          call rmsnorm(b%xb(:, k), b%xb2(:, k), pw, cfg%norm_eps)
          b%x(:, k) = b%x(:, k) + b%xb(:, k)
        else
          b%x(:, k) = b%x(:, k) + b%xb2(:, k)
        end if
      end do
      !$omp end parallel do
    end subroutine add_residual
  end subroutine forward_batch

  ! ------------------------------------------------------ mixture of experts --

  !> MoE feed-forward of one token, run by every thread of the decode team.
  !> In: s%xb (normed residual).  Out: s%xb2 = sum_i wts(i) * expert_sel(i)(xb)
  !> (+ sigmoid-gated shared expert).  The gate/up rows of the k selected
  !> experts (and the shared one) are one list split across the team, then each
  !> thread owns a slice of the output rows for every expert's down projection,
  !> so the whole block costs three barriers.
  subroutine moe_ffn_team(cfg, lw, s, tid, nt)
    type(model_config_t),  intent(in)    :: cfg
    type(layer_weights_t), intent(in)    :: lw
    type(run_state_t),     intent(inout) :: s
    integer,               intent(in)    :: tid, nt
    integer :: k, ff, fs, d, nrow, j0, j1, r, i, r0, r1, e, o

    k = cfg%n_expert_used; ff = cfg%ff_exp; fs = cfg%ff_shexp; d = cfg%dim
    call matvec_part(lw%w_gate_inp, s%xb, s%router, tid, nt)
    call team_barrier(nt)
    if (tid == 0) then
      call moe_route(s%router, k, cfg%moe_norm_w, s%sel, s%wts)
      if (fs > 0) s%sh_gate = 1.0_sp / (1.0_sp + exp(-dot_product(lw%gate_inp_sh, s%xb)))
    end if
    call team_barrier(nt)

    nrow = k * ff + fs
    call team_range(nrow, tid, nt, j0, j1)
    r = j0
    do while (r <= j1)
      if (r <= k * ff) then
        i = (r - 1) / ff + 1                 ! slot, rows r0..r1 of its expert
        r0 = r - (i - 1) * ff
        r1 = min(ff, j1 - (i - 1) * ff)
        o = (s%sel(i) - 1) * ff
        call matvec_range(lw%w_gate_exps, s%xb, o + r0, o + r1, s%he(r0:r1, i))
        call matvec_range(lw%w_up_exps,   s%xb, o + r0, o + r1, s%he2(r0:r1, i))
      else
        i = k + 1                            ! shared expert
        r0 = r - k * ff
        r1 = j1 - k * ff
        call matvec_range(lw%w_gate_sh, s%xb, r0, r1, s%he(r0:r1, i))
        call matvec_range(lw%w_up_sh,   s%xb, r0, r1, s%he2(r0:r1, i))
      end if
      call swiglu(s%he(r0:r1, i), s%he2(r0:r1, i))
      r = r + (r1 - r0 + 1)
    end do
    call team_barrier(nt)

    call team_range(d, tid, nt, j0, j1)
    if (j0 <= j1) then
      s%xb2(j0:j1) = 0.0_sp
      do i = 1, k
        e = s%sel(i)
        call matvec_range(lw%w_down_exps, s%he(1:ff, i), (e - 1) * d + j0, (e - 1) * d + j1, s%ye(j0:j1, i))
        s%xb2(j0:j1) = s%xb2(j0:j1) + s%wts(i) * s%ye(j0:j1, i)
      end do
      if (fs > 0) then
        call matvec_range(lw%w_down_sh, s%he(1:fs, k + 1), j0, j1, s%ye(j0:j1, k + 1))
        s%xb2(j0:j1) = s%xb2(j0:j1) + s%sh_gate * s%ye(j0:j1, k + 1)
      end if
    end if
    call team_barrier(nt)
  end subroutine moe_ffn_team

  !> Rows j0..j1 of W times a token tile, on the calling thread.
  subroutine rows_mm(w, j0, j1, x, y)
    type(qmatrix_t), intent(in)    :: w
    integer,         intent(in)    :: j0, j1
    real(sp),        intent(in)    :: x(:,:)
    real(sp),        intent(inout) :: y(:,:)
    if (w%gtype == ggml_f32) then
      call matmul_f32_rows(w%f(:, j0:j1), x, y)
    else
      call matmul_q_rows(w%q(:, j0:j1), w%gtype, w%n_in, x, y)
    end if
  end subroutine rows_mm

  !> MoE feed-forward of a prompt chunk: b%xb(:, 1:n) -> b%xb2(:, 1:n).
  !> Tokens are grouped by expert (counting sort of the n*k (token, slot)
  !> pairs), so each expert's weights are read once per chunk and multiplied by
  !> the tile of tokens routed to it.  The work items are (expert, 64-row tile)
  !> pairs in one dynamically scheduled loop, so a layer opens a handful of
  !> parallel regions however many experts are active.
  subroutine moe_ffn_batch(cfg, lw, b, n)
    type(model_config_t),  intent(in)    :: cfg
    type(layer_weights_t), intent(in)    :: lw
    type(batch_state_t),   intent(inout) :: b
    integer,               intent(in)    :: n
    integer, parameter :: rt = 64
    real(sp), allocatable :: xg(:,:), hg(:,:), hg2(:,:), yg(:,:), hs(:,:), hs2(:,:), ys(:,:)
    integer,  allocatable :: cnt(:), start(:), slot_of(:,:), item_e(:), item_r(:)
    integer  :: k, ff, fs, d, ne, t, i, e, p, it, n_items, r0, r1, s0, s1
    real(sp) :: gsh

    k = cfg%n_expert_used; ff = cfg%ff_exp; fs = cfg%ff_shexp; d = cfg%dim; ne = cfg%n_expert
    call matmul_w(lw%w_gate_inp, b%xb(:, 1:n), b%router(:, 1:n))
    !$omp parallel do default(shared) private(t)
    do t = 1, n
      call moe_route(b%router(:, t), k, cfg%moe_norm_w, b%sel(:, t), b%wts(:, t))
    end do
    !$omp end parallel do

    allocate(cnt(ne), start(ne + 1), slot_of(k, n))
    cnt = 0
    do t = 1, n
      do i = 1, k
        cnt(b%sel(i, t)) = cnt(b%sel(i, t)) + 1
      end do
    end do
    start(1) = 1
    do e = 1, ne
      start(e + 1) = start(e) + cnt(e)
    end do
    cnt = 0
    do t = 1, n
      do i = 1, k
        e = b%sel(i, t)
        slot_of(i, t) = start(e) + cnt(e)
        cnt(e) = cnt(e) + 1
      end do
    end do

    allocate(xg(d, n * k), hg(ff, n * k), hg2(ff, n * k), yg(d, n * k))
    !$omp parallel do default(shared) private(t, i)
    do t = 1, n
      do i = 1, k
        xg(:, slot_of(i, t)) = b%xb(:, t)
      end do
    end do
    !$omp end parallel do

    ! gate/up + SwiGLU: items (expert, tile of rt rows of ff)
    allocate(item_e(ne * ((max(ff, d) + rt - 1) / rt)))
    allocate(item_r(size(item_e)))
    n_items = 0
    do e = 1, ne
      if (cnt(e) == 0) cycle
      do r0 = 1, ff, rt
        n_items = n_items + 1
        item_e(n_items) = e; item_r(n_items) = r0
      end do
    end do
    !$omp parallel do default(shared) private(it, e, r0, r1, s0, s1) schedule(dynamic)
    do it = 1, n_items
      e = item_e(it); r0 = item_r(it); r1 = min(ff, r0 + rt - 1)
      s0 = start(e); s1 = start(e + 1) - 1
      call rows_mm(lw%w_gate_exps, (e - 1) * ff + r0, (e - 1) * ff + r1, xg(:, s0:s1), hg(r0:r1, s0:s1))
      call rows_mm(lw%w_up_exps,   (e - 1) * ff + r0, (e - 1) * ff + r1, xg(:, s0:s1), hg2(r0:r1, s0:s1))
      call swiglu(hg(r0:r1, s0:s1), hg2(r0:r1, s0:s1))
    end do
    !$omp end parallel do

    ! down: items (expert, tile of rt rows of dim)
    n_items = 0
    do e = 1, ne
      if (cnt(e) == 0) cycle
      do r0 = 1, d, rt
        n_items = n_items + 1
        item_e(n_items) = e; item_r(n_items) = r0
      end do
    end do
    !$omp parallel do default(shared) private(it, e, r0, r1, s0, s1) schedule(dynamic)
    do it = 1, n_items
      e = item_e(it); r0 = item_r(it); r1 = min(d, r0 + rt - 1)
      s0 = start(e); s1 = start(e + 1) - 1
      call rows_mm(lw%w_down_exps, (e - 1) * d + r0, (e - 1) * d + r1, hg(:, s0:s1), yg(r0:r1, s0:s1))
    end do
    !$omp end parallel do

    if (fs > 0) then
      allocate(hs(fs, n), hs2(fs, n), ys(d, n))
      call matmul_w(lw%w_gate_sh, b%xb(:, 1:n), hs)
      call matmul_w(lw%w_up_sh,   b%xb(:, 1:n), hs2)
      call swiglu(hs, hs2)
      call matmul_w(lw%w_down_sh, hs, ys)
    end if

    ! weighted sum per token, in slot order (as the decode path)
    !$omp parallel do default(shared) private(t, i, p, gsh)
    do t = 1, n
      b%xb2(:, t) = 0.0_sp
      do i = 1, k
        p = slot_of(i, t)
        b%xb2(:, t) = b%xb2(:, t) + b%wts(i, t) * yg(:, p)
      end do
      if (fs > 0) then
        gsh = 1.0_sp / (1.0_sp + exp(-dot_product(lw%gate_inp_sh, b%xb(:, t))))
        b%xb2(:, t) = b%xb2(:, t) + gsh * ys(:, t)
      end if
    end do
    !$omp end parallel do
  end subroutine moe_ffn_batch

end module fortinfer_transformer
