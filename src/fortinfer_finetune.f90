!> Forward-only fine-tuning (MeZO-style zeroth-order SPSA) of LoRA adapters on
!> a quantized GGUF model, on the CPU or the GPU.
!>
!> Back-propagation needs the activations of every layer, a transposed
!> (dequantized) copy of every weight matrix and optimizer state; none of that
!> exists in an inference engine.  SPSA estimates the gradient along one random
!> direction z from two forward passes:
!>
!>   g = (L(theta + eps z) - L(theta - eps z)) / (2 eps),   theta <- theta - lr g z
!>
!> so training needs exactly the memory of inference plus the adapter, and runs
!> on the same int8 / tensor-core kernels as generation.  z is regenerated from
!> a per-step seed (fortinfer_lora), never stored; the saved adapter is the
!> list of (seed, -lr g) pairs -- a few bytes per step -- that rebuilds theta.
!>
!> Training data: a UTF-8 text file, one example per line.  "prompt<TAB>answer"
!> scores only the answer tokens (the prompt is wrapped in the chat template
!> with --chat, and the answer is closed with the end-of-turn token); a line
!> without a TAB is scored as a whole.  "\n" in a line is a newline, "\t" a
!> tab, "#" starts a comment line.
module fortinfer_finetune
  use, intrinsic :: iso_fortran_env, only: error_unit
  use fortinfer_types
  use fortinfer_math, only: rmsnorm, matmul_w
  use fortinfer_lora
  use fortinfer_tokenizer, only: tokenizer_chat, chat_llama3, chat_llama2, chat_zephyr, chat_gemma
  use fortinfer_transformer, only: forward_batch
  use fortinfer_cuda, only: gpu_lora_set, gpu_lora_enable, gpu_seq_nll, gpu_download_vec, gpu_column
  use fortinfer_capi, only: engine_t, engine_tokenize
  implicit none
  private

  type, public :: finetune_opts_t
    integer  :: steps = 300
    real(dp) :: lr = 2.0e-4_dp       !< SPSA learning rate (Qwen3-0.6B: 1e-4 .. 2e-4)
    real(dp) :: eps = 1.0e-3_dp      !< perturbation size
    integer  :: rank = 8
    real(sp) :: alpha = 16.0_sp
    integer  :: batch = 4            !< examples per step (same batch for both evaluations)
    real(dp) :: momentum = 0.0_dp    !< heavy-ball momentum over the random directions
    logical  :: train_a = .false.    !< also train LoRA A (default: B only, LoRA-FA)
    integer  :: max_len = 256        !< tokens per example (longer ones are cut)
    integer  :: eval_every = 50      !< full-data loss every N steps (0 = only at the end)
    integer(i64) :: seed = 1
    logical  :: chat = .false.
  end type finetune_opts_t

  type :: example_t
    integer, allocatable :: ids(:)
    integer :: n_prompt = 0          !< tokens 1..n_prompt are context, not scored
  end type example_t

  public :: finetune_run, lora_activate

contains

  !> Make the adapter in fortinfer_lora%lora the active one (CPU and GPU layers).
  subroutine lora_activate(e)
    type(engine_t), intent(inout) :: e
    integer :: l
    real(sp), pointer :: aq(:,:), bq(:,:), av(:,:), bv(:,:)
    lora_on = .true.
    if (.not. e%gpu%active) return
    do l = e%gpu%first_layer, e%cfg%n_layers
      call lora_view(lora, l, 1, aq, bq)
      call lora_view(lora, l, 2, av, bv)
      call gpu_lora_set(e%cfg, e%gpu, l, aq, bq * lora%scale, av, bv * lora%scale)
    end do
    call gpu_lora_enable(.true.)
  end subroutine lora_activate

  !> Train a fresh adapter on `data_path`; on success it is active in `e` and,
  !> if out_path is not empty, saved there.
  subroutine finetune_run(e, data_path, o, out_path, ok, msg)
    type(engine_t),        intent(inout) :: e
    character(len=*),      intent(in)    :: data_path, out_path
    type(finetune_opts_t), intent(in)    :: o
    logical,               intent(out)   :: ok
    character(len=:), allocatable, intent(out) :: msg
    type(example_t), allocatable :: ex(:)
    integer, allocatable :: order(:), pick(:), evset(:)
    integer :: step, j, nex, ntgt, n_scored, nlog, best_n, nb
    integer(i64) :: sd, s0, t0, t1, rate
    real(dp) :: lp, lm, g, l0, lavg, secs, ema, lr, v2, best
    real(sp), allocatable :: mom(:)
    integer(i64), allocatable :: seeds(:)
    real(dp), allocatable :: gs(:), lrs(:), cf(:)
    logical, allocatable :: seg(:)
    logical :: new_seg
    character(len=32) :: buf

    ok = .false.
    call load_examples(e, data_path, o, ex, msg)
    if (len(msg) > 0) return
    nex = size(ex)
    if (nex == 0) then
      msg = 'no training examples in ' // data_path
      return
    end if
    n_scored = 0
    do j = 1, nex
      n_scored = n_scored + count_targets(ex(j))
    end do
    if (n_scored == 0) then
      msg = 'the training examples have no tokens to learn (answers empty?)'
      return
    end if

    s0 = mix(o%seed, 0_i64)
    call lora_init(lora, e%cfg, o%rank, o%alpha, s0, train_a=o%train_a)
    call lora_activate(e)
    nb = min(o%batch, nex)
    write (error_unit, '(a,i0,a,i0,a,i0,a,i0,a)') '[train] ', nex, ' examples, ', n_scored, &
      ' scored tokens; LoRA rank ', o%rank, ' on q,v of ', e%cfg%n_layers, ' layers'
    write (buf, '(i0)') count_trained()
    write (error_unit, '(a,es9.2,a,es9.2,a,i0,a)') '[train] ' // trim(buf) // ' parameters, forward-only SPSA (lr ', &
      o%lr, ', eps ', o%eps, ', batch ', nb, ')'

    order = shuffled(nex, o%seed)
    evset = order(1:min(nex, 64))              ! loss used for checkpoints / rollback
    l0 = data_loss(e, ex, evset, ntgt)
    write (error_unit, '(a,f8.4,a,f9.2)') '[train] step 0      loss ', l0, '   ppl ', exp(l0)
    ema = l0; best = l0; best_n = 0
    allocate(seeds(o%steps), gs(o%steps), lrs(o%steps), seg(o%steps))
    if (o%momentum > 0) then
      allocate(mom(size(lora%theta)))
      mom = 0
    end if
    lr = o%lr; v2 = 0; nlog = 0; new_seg = .true.
    call system_clock(t0, rate)
    do step = 1, o%steps
      pick = [(order(mod((step - 1) * nb + j - 1, nex) + 1), j = 1, nb)]
      sd = mix(o%seed, int(step, i64))
      call perturb(e, +o%eps, sd)
      lp = data_loss(e, ex, pick, ntgt)
      call perturb(e, -2 * o%eps, sd)
      lm = data_loss(e, ex, pick, ntgt)
      call lora_axpy_noise(lora, o%eps, sd)              ! back to theta
      g = (lp - lm) / (2 * o%eps)
      ! clip rare spikes of the estimate to 4x its running RMS
      if (step > 10) g = sign(min(abs(g), 4 * sqrt(v2)), g)
      v2 = merge(g * g, 0.95_dp * v2 + 0.05_dp * g * g, step == 1)
      nlog = nlog + 1
      seeds(nlog) = sd; gs(nlog) = g; lrs(nlog) = lr; seg(nlog) = new_seg
      new_seg = .false.
      if (o%momentum > 0) then                          ! m <- beta m + g z;  theta <- theta - lr m
        mom = real(o%momentum, sp) * mom
        call lora_axpy_noise_v(lora, mom, g, sd)
        lora%theta = lora%theta - real(lr, sp) * mom
      else
        call lora_axpy_noise(lora, -lr * g, sd)         ! theta <- theta - lr g z
      end if
      call lora_activate(e)
      ema = 0.9_dp * ema + 0.1_dp * 0.5_dp * (lp + lm)
      if (mod(step, 10) == 0 .or. step == 1) &
        write (error_unit, '(a,i6,a,f8.4,a,f8.4,a,es10.2)') '[train] step', step, '  batch loss ', &
          0.5_dp * (lp + lm), '  (avg ', ema, ')  g ', g
      if ((o%eval_every > 0 .and. mod(step, max(o%eval_every, 1)) == 0) .or. step == o%steps) then
        lavg = data_loss(e, ex, evset, ntgt)
        write (error_unit, '(a,i6,a,f8.4,a,f9.2)') '[train] step', step, '  data loss  ', lavg, '   ppl ', exp(lavg)
        if (lavg < best) then
          best = lavg; best_n = nlog
        else if (lavg > best + max(0.2_dp, 0.1_dp * best)) then
          ! diverging: the adapter at the best step is a prefix of the log --
          ! rebuild it by replay, halve the step size and carry on from there
          call rollback(best_n)
          lr = 0.5_dp * lr
          write (error_unit, '(a,i0,a,es9.2)') '[train] loss went up: rolled back to log entry ', best_n, &
            ', lr -> ', lr
        end if
      end if
    end do
    call system_clock(t1)
    secs = real(t1 - t0, dp) / real(rate, dp)
    if (best_n < nlog) then                    ! keep the best checkpoint, not the last
      call rollback(best_n)
      lavg = data_loss(e, ex, evset, ntgt)
    end if
    call coefs(nlog, cf)
    if (allocated(lora%log_seed)) deallocate(lora%log_seed, lora%log_coef)
    lora%log_seed = seeds(1:nlog); lora%log_coef = cf; lora%n_log = nlog
    write (error_unit, '(a,f8.4,a,f8.4,a,f9.2,a)') '[train] done: loss ', l0, ' -> ', lavg, &
      '   ppl ' // trim(fmt_real(exp(l0))) // ' -> ', exp(lavg), ''
    write (error_unit, '(a,f0.1,a,f0.2,a)') '[train] ', secs, ' s, ', &
      real(o%steps, dp) / max(secs, 1.0e-9_dp), ' steps/s (2 forward passes per example per step)'
    if (len(out_path) > 0) then
      call lora_save(lora, out_path, e%cfg%name, ok)
      if (.not. ok) then
        msg = 'cannot write adapter ' // out_path
        return
      end if
      write (error_unit, '(a,i0,a)') '[train] adapter saved to ' // out_path // ' (replay log, ', lora%n_log, ' steps)'
    end if
    ok = .true.
    msg = ''

  contains

    !> Replay coefficients of the first n log entries:  theta_n = theta_0 +
    !> sum_k c_k z_k with c_k = -g_k (lr_k + beta lr_{k+1} + beta^2 lr_{k+2} + ...),
    !> the sum running to n or to the end of k's momentum segment.
    subroutine coefs(n, c)
      integer, intent(in) :: n
      real(dp), allocatable, intent(out) :: c(:)
      real(dp) :: s
      integer :: k
      allocate(c(n))
      s = 0
      do k = n, 1, -1
        if (k == n) then
          s = lrs(k)
        else if (seg(k + 1)) then
          s = lrs(k)
        else
          s = lrs(k) + max(o%momentum, 0.0_dp) * s
        end if
        c(k) = -gs(k) * s
      end do
    end subroutine coefs

    !> theta <- adapter after log entry n (replay from the init seed).
    subroutine rollback(n)
      integer, intent(in) :: n
      call coefs(n, cf)
      call lora_init(lora, e%cfg, o%rank, o%alpha, s0, train_a=o%train_a)
      if (n > 0) call lora_replay(lora, seeds(1:n), cf)
      nlog = n
      new_seg = .true.
      if (allocated(mom)) mom = 0
      call lora_activate(e)
    end subroutine rollback
  end subroutine finetune_run

  integer function count_trained() result(n)
    n = lora%n_layers * lora%r * (lora%q_dim + lora%kv_dim)
    if (lora%train_a) n = size(lora%theta)
  end function count_trained

  !> theta += c z(seed) and push the change to the GPU layers.
  subroutine perturb(e, c, sd)
    type(engine_t), intent(inout) :: e
    real(dp),       intent(in)    :: c
    integer(i64),   intent(in)    :: sd
    call lora_axpy_noise(lora, c, sd)
    call lora_activate(e)
  end subroutine perturb

  !> Mean negative log-likelihood per scored token over examples idx.
  real(dp) function data_loss(e, ex, idx, ntgt) result(loss)
    type(engine_t),  intent(inout) :: e
    type(example_t), intent(in)    :: ex(:)
    integer,         intent(in)    :: idx(:)
    integer,         intent(out)   :: ntgt
    integer :: k, nt
    real(dp) :: s, sk
    s = 0; ntgt = 0
    do k = 1, size(idx)
      call example_nll(e, ex(idx(k)), sk, nt)
      s = s + sk; ntgt = ntgt + nt
    end do
    loss = s / max(ntgt, 1)
  end function data_loss

  !> Summed NLL of the scored tokens of one example (fresh KV cache from 0).
  subroutine example_nll(e, x, total, ntgt)
    type(engine_t),  intent(inout) :: e
    type(example_t), intent(in)    :: x
    real(dp),        intent(out)   :: total
    integer,         intent(out)   :: ntgt
    integer :: n, c0, c1, nb, p, k, kk, nc, j
    real(sp), allocatable :: tgt(:), nll(:), xs(:,:), lg(:,:)
    real(dp) :: m, z

    total = 0; ntgt = 0
    n = size(x%ids)
    nb = max(1, min(e%n_batch, e%batch%n_max))
    if (e%gpu%active) nb = min(nb, e%gpu%n_batch)
    allocate(tgt(nb), nll(nb))
    do c0 = 1, n - 1, nb
      c1 = min(n - 1, c0 + nb - 1)          ! the last token predicts nothing
      call forward_batch(e%cfg, e%w, e%s, e%batch, x%ids(c0:c1), c0 - 1, .false., e%gpu)
      nc = c1 - c0 + 1
      do k = 1, nc
        p = c0 + k - 1                      ! position p predicts token p+1
        tgt(k) = -1
        if (p >= x%n_prompt) tgt(k) = real(x%ids(p + 1), sp)
      end do
      if (all(tgt(1:nc) < 0)) cycle
      if (e%gpu%active .and. e%gpu%output_on_gpu) then
        call gpu_seq_nll(e%cfg, e%gpu, nc, tgt(1:nc), nll(1:nc))
        do k = 1, nc
          if (tgt(k) >= 0) then
            total = total + nll(k); ntgt = ntgt + 1
          end if
        end do
      else
        if (e%gpu%active) then              ! partial offload: residual stream back to the host
          do k = 1, nc
            call gpu_download_vec(e%batch%x(:, k), gpu_column(e%gpu%x, e%cfg%dim, k))
          end do
        end if
        do kk = 1, nc, 16
          j = min(nc, kk + 15)
          allocate(xs(e%cfg%dim, j - kk + 1), lg(e%cfg%vocab_size, j - kk + 1))
          do k = kk, j
            call rmsnorm(xs(:, k - kk + 1), e%batch%x(:, k), e%w%output_norm, e%cfg%norm_eps)
          end do
          if (e%cfg%tied_embeddings) then
            call matmul_w(e%w%token_embd, xs, lg)
          else
            call matmul_w(e%w%output, xs, lg)
          end if
          if (e%cfg%final_softcap > 0) lg = e%cfg%final_softcap * tanh(lg / e%cfg%final_softcap)
          do k = kk, j
            if (tgt(k) < 0) cycle
            m = maxval(lg(:, k - kk + 1))
            z = sum(exp(real(lg(:, k - kk + 1), dp) - m))
            total = total + (m + log(z) - lg(int(tgt(k)) + 1, k - kk + 1))
            ntgt = ntgt + 1
          end do
          deallocate(xs, lg)
        end do
      end if
    end do
  end subroutine example_nll

  pure integer function count_targets(x)
    type(example_t), intent(in) :: x
    count_targets = max(0, size(x%ids) - max(x%n_prompt, 1))
  end function count_targets

  ! ------------------------------------------------------------- data -----

  subroutine load_examples(e, path, o, ex, msg)
    type(engine_t),        intent(inout) :: e
    character(len=*),      intent(in)    :: path
    type(finetune_opts_t), intent(in)    :: o
    type(example_t), allocatable, intent(out) :: ex(:)
    character(len=:), allocatable, intent(out) :: msg
    character(len=:), allocatable :: text, line, prompt, answer
    type(example_t), allocatable :: tmp(:)
    integer, allocatable :: ip(:), ia(:)
    integer :: u, ios, sz, a, b, tabp, n

    msg = ''
    allocate(ex(0))
    open (newunit=u, file=path, access='stream', form='unformatted', action='read', status='old', iostat=ios)
    if (ios /= 0) then
      msg = 'cannot open training data ' // path
      return
    end if
    inquire (unit=u, size=sz)
    allocate(character(len=sz) :: text)
    if (sz > 0) read (u, iostat=ios) text
    close (u)
    a = 1
    do while (a <= len(text))
      b = index(text(a:), achar(10))
      if (b == 0) then
        b = len(text) + 1
      else
        b = a + b - 1
      end if
      line = text(a:b - 1)
      a = b + 1
      if (len(line) > 0) then
        if (line(len(line):) == achar(13)) line = line(:len(line) - 1)
      end if
      if (len_trim(line) == 0) cycle
      if (line(1:1) == '#') cycle
      tabp = index(line, achar(9))
      if (tabp > 0) then
        prompt = unescape(line(:tabp - 1)); answer = unescape(line(tabp + 1:))
        if (o%chat) then
          prompt = tokenizer_chat(e%tok, '', prompt)
          answer = answer // chat_end(e)
        end if
        ip = engine_tokenize(e, prompt, e%tok%add_bos, .true.)
        ia = engine_tokenize(e, answer, .false., .true.)
      else
        ip = engine_tokenize(e, unescape(line), e%tok%add_bos, .true.)
        if (size(ip) == 0) cycle
        ia = ip(2:); ip = ip(1:1)            ! everything after the first token is scored
      end if
      allocate(tmp(size(ex) + 1))
      tmp(1:size(ex)) = ex
      n = min(size(ip) + size(ia), o%max_len, e%cfg%max_seq)
      tmp(size(tmp))%ids = [ip, ia]
      tmp(size(tmp))%ids = tmp(size(tmp))%ids(1:n)
      tmp(size(tmp))%n_prompt = min(size(ip), n)
      call move_alloc(tmp, ex)
    end do
  end subroutine load_examples

  !> Text that closes an assistant turn in the model's chat template.
  function chat_end(e) result(s)
    type(engine_t), intent(in) :: e
    character(len=:), allocatable :: s
    select case (e%tok%chat)
    case (chat_llama3); s = '<|eot_id|>'
    case (chat_llama2); s = '</s>'
    case (chat_zephyr); s = '</s>'
    case (chat_gemma);  s = '<end_of_turn>'
    case default;       s = '<|im_end|>'
    end select
  end function chat_end

  pure function unescape(s) result(r)
    character(len=*), intent(in) :: s
    character(len=:), allocatable :: r
    integer :: i
    r = ''
    i = 1
    do while (i <= len(s))
      if (s(i:i) == '\' .and. i < len(s)) then
        select case (s(i + 1:i + 1))
        case ('n'); r = r // achar(10); i = i + 2; cycle
        case ('t'); r = r // achar(9);  i = i + 2; cycle
        case ('\'); r = r // '\';       i = i + 2; cycle
        end select
      end if
      r = r // s(i:i)
      i = i + 1
    end do
  end function unescape

  ! ------------------------------------------------------------ helpers ---

  !> A well-mixed 31-bit stream id from (seed, step).
  pure integer(i64) function mix(seed, k)
    integer(i64), intent(in) :: seed, k
    mix = iand(seed * 1000003_i64 + k * 7919_i64 + 12345_i64, 2147483647_i64)
  end function mix

  !> Permutation of 1..n (Fisher-Yates driven by the lora noise hash).
  function shuffled(n, seed) result(p)
    integer, intent(in) :: n
    integer(i64), intent(in) :: seed
    integer :: p(n), i, j, t
    p = [(i, i = 1, n)]
    do i = n, 2, -1
      j = 1 + int(real(i, dp) * (0.5_dp + 0.5_dp * erf(real(lora_noise(seed + 77_i64, int(i, i64)), dp) / sqrt(2.0_dp))))
      j = max(1, min(i, j))
      t = p(i); p(i) = p(j); p(j) = t
    end do
  end function shuffled

  function fmt_real(x) result(s)
    real(dp), intent(in) :: x
    character(len=:), allocatable :: s
    character(len=32) :: b
    write (b, '(f0.2)') x
    s = trim(b)
  end function fmt_real

end module fortinfer_finetune
