!> Public API surface.
!>
!> Fortran:  engine_t + engine_load / engine_generate / engine_free
!>           (used by the CLI in app/main.f90).
!>
!> C ABI (bind(C), no wrapper library needed):
!>   void *fortinfer_create  (const char *gguf_path, int max_seq, int n_gpu_layers);
!>   int   fortinfer_generate(void *h, const char *prompt, int max_new_tokens,
!>                            float temperature, float top_p, int top_k,
!>                            long long seed, char *out, int out_cap);
!>   void  fortinfer_destroy (void *h);
!> fortinfer_generate writes a NUL-terminated UTF-8 string (truncated to
!> out_cap-1 bytes) and returns the full byte length, or -1 on error.
!> n_gpu_layers: 0 = CPU only, -1 = all layers + output head, N = last N layers.
!> A handle must not be used from two threads at once.
module fortinfer_capi
  use, intrinsic :: iso_c_binding, only: c_ptr, c_null_ptr, c_loc, c_f_pointer, c_associated, &
                                         c_char, c_int, c_float, c_long_long, c_null_char
  use fortinfer_types
  use fortinfer_loader
  use fortinfer_tokenizer
  use fortinfer_transformer
  use fortinfer_sampler
  use fortinfer_cuda, only: gpu_model_t, gpu_init, gpu_offload, gpu_device_name, gpu_free, gpu_has_tc, gpu_profile_report
  implicit none
  private

  type, public :: engine_t
    type(model_config_t)  :: cfg
    type(model_weights_t) :: w
    type(run_state_t)     :: s
    type(tokenizer_t)     :: tok
    type(sampler_t)       :: smp
    type(gpu_model_t)     :: gpu
    type(batch_state_t)   :: batch
    integer :: n_batch = 512                    !< prompt tokens per prefill pass (1 = token by token)
    integer :: n_gpu_layers = 0                 !< layers actually offloaded
    integer :: n_past = 0                       !< KV-cache positions filled by the last generate
    !> context shift: when the cache is full, keep the first n_keep positions and
    !> drop half of the rest (llama.cpp style); < 0 = off (stop at the context end)
    integer :: n_keep = -1
    character(len=:), allocatable :: gpu_status !< human-readable backend summary
    logical :: loaded = .false.
  end type engine_t

  !> Statistics of one generate call.
  type, public :: gen_stats_t
    integer  :: n_prompt = 0
    integer  :: n_generated = 0
    real(dp) :: prefill_seconds = 0
    real(dp) :: decode_seconds = 0
    logical  :: ctx_full = .false.   !< keep_cache call refused: prompt does not fit after n_past
    integer  :: n_shifted = 0        !< cache positions dropped by context shifts in this call
  end type gen_stats_t

  abstract interface
    subroutine piece_callback(piece)
      character(len=*), intent(in) :: piece
    end subroutine piece_callback
  end interface
  public :: piece_callback

  public :: engine_load, engine_generate, engine_tokenize, engine_free
  public :: fortinfer_create, fortinfer_generate, fortinfer_destroy

contains

  ! ============================================================ Fortran API

  !> Load model + tokenizer.  vocab_only skips weights (tokenizer testing).
  !> n_gpu_layers: 0 = CPU, < 0 = everything on the GPU, N = last N layers.
  subroutine engine_load(e, path, max_seq, ok, errmsg, vocab_only, n_gpu_layers, n_batch)
    type(engine_t),   intent(inout) :: e
    character(len=*), intent(in)    :: path
    integer,          intent(in)    :: max_seq
    logical,          intent(out)   :: ok
    character(len=:), allocatable, intent(out) :: errmsg
    logical, intent(in), optional   :: vocab_only
    integer, intent(in), optional   :: n_gpu_layers
    integer, intent(in), optional   :: n_batch
    type(gguf_file_t) :: g
    logical :: only_vocab, gpu_ok
    integer :: ngl
    character(len=:), allocatable :: gmsg
    character(len=64) :: buf
    character(len=16) :: num
    real(dp) :: gib

    only_vocab = .false.
    if (present(vocab_only)) only_vocab = vocab_only
    ok = .false.
    call gguf_open(g, path)
    if (.not. gguf_ok(g)) then
      errmsg = g%errmsg
      call gguf_close(g)
      return
    end if
    call tokenizer_load(e%tok, g, ok, errmsg)
    if (.not. ok) then
      call gguf_close(g)
      return
    end if
    if (.not. only_vocab) then
      call load_model(g, e%cfg, e%w, max_seq)
      if (.not. gguf_ok(g)) then
        errmsg = g%errmsg
        ok = .false.
        call gguf_close(g)
        return
      end if
      ngl = 0
      if (present(n_gpu_layers)) ngl = n_gpu_layers
      if (present(n_batch)) e%n_batch = max(1, n_batch)
      e%gpu_status = 'CPU'
      e%n_gpu_layers = 0
      if (ngl /= 0) then
        call gpu_init(gpu_ok, gmsg)
        if (gpu_ok) then
          call gpu_offload(e%cfg, e%w, e%gpu, ngl, e%n_gpu_layers, e%n_batch)
          gib = real(e%gpu%bytes, dp) / 1073741824.0_dp
          write (buf, '(i0,a,i0,a)') e%n_gpu_layers, '/', e%cfg%n_layers, ' layers on GPU, '
          write (num, '(f0.2)') gib
          if (num(1:1) == '.') num = '0' // trim(num)   ! f0.d omits the leading zero
          buf = trim(buf) // ' ' // trim(num) // ' GiB VRAM'
          e%gpu_status = 'CUDA ' // gpu_device_name() // ': ' // trim(buf)
          if (e%gpu%output_on_gpu) e%gpu_status = e%gpu_status // ', output head on GPU'
          if (gpu_has_tc()) e%gpu_status = e%gpu_status // ', int8 tensor cores'
          e%gpu_status = e%gpu_status // merge(', KV fp16', ', KV fp32', e%gpu%kv_es == 2)
        else
          e%gpu_status = 'CPU (GPU unavailable: ' // gmsg // ')'
        end if
      end if
      if (e%gpu%active) e%n_batch = min(e%n_batch, e%gpu%n_batch)
      e%n_batch = min(e%n_batch, e%cfg%max_seq)
      call alloc_batch_state(e%cfg, e%batch, e%n_batch)
      if (e%gpu%active) then
        call alloc_run_state(e%cfg, e%s, e%gpu%first_layer - 1)
      else
        call alloc_run_state(e%cfg, e%s)
      end if
    end if
    call gguf_close(g)
    e%loaded = .true.
    ok = .true.
  end subroutine engine_load

  subroutine engine_free(e)
    type(engine_t), intent(inout) :: e
    type(engine_t) :: empty
    call gpu_free(e%gpu)
    e = empty
  end subroutine engine_free

  !> Token ids (0-based) for `text`.
  function engine_tokenize(e, text, add_bos, parse_special) result(ids)
    type(engine_t),   intent(in) :: e
    character(len=*), intent(in) :: text
    logical,          intent(in) :: add_bos, parse_special
    integer, allocatable :: ids(:)
    ids = tokenizer_encode(e%tok, text, add_bos, parse_special)
  end function engine_tokenize

  !> Generate up to max_new tokens continuing `prompt`.  Each decoded piece is
  !> passed to on_piece (if given) and appended to `text`.
  !> By default the KV cache starts empty.  With keep_cache, `prompt` is appended
  !> after the e%n_past positions of the previous call (no BOS), which is how
  !> multi-turn chat reuses earlier turns; if it does not fit, nothing is run
  !> and stats%ctx_full is set (call again without keep_cache to start over).
  subroutine engine_generate(e, prompt, max_new, text, stats, on_piece, keep_cache)
    type(engine_t),    intent(inout) :: e
    character(len=*),  intent(in)    :: prompt
    integer,           intent(in)    :: max_new
    character(len=:), allocatable, intent(out) :: text
    type(gen_stats_t), intent(out)   :: stats
    procedure(piece_callback), optional :: on_piece
    logical, intent(in), optional    :: keep_cache
    integer, allocatable :: ids(:)
    character(len=:), allocatable :: piece
    integer :: i, np, pos, prev, next, start, c0, c1, p0, d
    integer(i64) :: t0, t1, t2, rate
    logical :: cont

    text = ''
    if (.not. e%loaded) return
    cont = .false.
    if (present(keep_cache)) cont = keep_cache .and. e%n_past > 0
    ids = tokenizer_encode(e%tok, prompt, e%tok%add_bos .and. .not. cont, .true.)
    if (size(ids) == 0) then
      if (cont .or. e%tok%bos_id < 0) return
      ids = [e%tok%bos_id]
    end if
    p0 = 0
    if (cont) then
      p0 = e%n_past
      if (p0 + size(ids) >= e%cfg%max_seq .and. e%n_keep >= 0) then
        ! free at least what the new turn needs, normally half of the history
        d = max(p0 + size(ids) - e%cfg%max_seq + 1, (p0 - e%n_keep) / 2)
        if (d <= p0 - e%n_keep) call shift(d, p0)
      end if
      if (p0 + size(ids) >= e%cfg%max_seq) then
        stats%ctx_full = .true.
        return
      end if
    else
      ! keep the most recent tokens if the prompt does not fit
      start = max(1, size(ids) - (e%cfg%max_seq - 1) + 1)
      ids = ids(start:)
    end if
    np = size(ids)
    stats%n_prompt = np

    call system_clock(t0, rate)
    if (e%n_batch <= 1) then
      do i = 1, np
        call forward(e%cfg, e%w, e%s, ids(i), p0 + i - 1, i == np, e%gpu)
      end do
    else
      do c0 = 1, np, e%n_batch                 ! prefill in chunks of n_batch tokens
        c1 = min(np, c0 + e%n_batch - 1)
        call forward_batch(e%cfg, e%w, e%s, e%batch, ids(c0:c1), p0 + c0 - 1, c1 == np, e%gpu)
      end do
    end if
    call system_clock(t1)
    call gpu_profile_report('prompt')

    pos = p0 + np
    prev = ids(np)
    do while (stats%n_generated < max_new)
      if (pos >= e%cfg%max_seq) then          ! context full: shift or stop
        if (e%n_keep < 0 .or. (pos - e%n_keep) / 2 <= 0) exit
        call shift((pos - e%n_keep) / 2, pos)
      end if
      next = sample(e%smp, e%s%logits)
      if (tokenizer_is_stop(e%tok, next)) exit
      piece = tokenizer_decode(e%tok, prev, next)
      text = text // piece
      if (present(on_piece)) call on_piece(piece)
      stats%n_generated = stats%n_generated + 1
      call forward(e%cfg, e%w, e%s, next, pos, .true., e%gpu)
      pos = pos + 1
      prev = next
    end do
    call system_clock(t2)
    call gpu_profile_report('generation')
    e%n_past = pos                       ! positions 0..pos-1 are in the cache
    stats%prefill_seconds = real(t1 - t0, dp) / real(rate, dp)
    stats%decode_seconds  = real(t2 - t1, dp) / real(rate, dp)

  contains

    !> Drop d positions after n_keep from a cache filled up to n (0-based count).
    subroutine shift(d, n)
      integer, intent(in)    :: d
      integer, intent(inout) :: n
      call kv_shift(e%cfg, e%w, e%s, e%gpu, e%n_keep, d, n)
      n = n - d
      stats%n_shifted = stats%n_shifted + d
    end subroutine shift

  end subroutine engine_generate

  ! ================================================================== C API

  function c_to_f_string(cs) result(fs)
    character(kind=c_char), intent(in) :: cs(*)
    character(len=:), allocatable :: fs
    integer :: n, i
    n = 0
    do while (cs(n + 1) /= c_null_char)
      n = n + 1
    end do
    allocate(character(len=n) :: fs)
    do i = 1, n
      fs(i:i) = cs(i)
    end do
  end function c_to_f_string

  function fortinfer_create(gguf_path, max_seq, n_gpu_layers) result(h) bind(C, name='fortinfer_create')
    character(kind=c_char), intent(in) :: gguf_path(*)
    integer(c_int), value, intent(in)  :: max_seq, n_gpu_layers
    type(c_ptr) :: h
    type(engine_t), pointer :: e
    logical :: ok
    character(len=:), allocatable :: msg

    h = c_null_ptr
    allocate(e)
    call engine_load(e, c_to_f_string(gguf_path), int(max_seq), ok, msg, n_gpu_layers=int(n_gpu_layers))
    if (.not. ok) then
      deallocate(e)
      return
    end if
    h = c_loc(e)
  end function fortinfer_create

  function fortinfer_generate(h, prompt, max_new_tokens, temperature, top_p, top_k, seed, out, out_cap) &
      result(n) bind(C, name='fortinfer_generate')
    type(c_ptr),              value, intent(in) :: h
    character(kind=c_char),          intent(in) :: prompt(*)
    integer(c_int),           value, intent(in) :: max_new_tokens, top_k, out_cap
    real(c_float),            value, intent(in) :: temperature, top_p
    integer(c_long_long),     value, intent(in) :: seed
    character(kind=c_char),          intent(inout) :: out(*)
    integer(c_int) :: n
    type(engine_t), pointer :: e
    character(len=:), allocatable :: text
    type(gen_stats_t) :: stats
    integer :: i, m

    n = -1
    if (.not. c_associated(h)) return
    call c_f_pointer(h, e)
    e%smp%temperature = real(temperature, sp)
    e%smp%top_p = real(top_p, sp)
    e%smp%top_k = int(top_k)
    call sampler_seed(e%smp, int(seed, i64))
    call engine_generate(e, c_to_f_string(prompt), int(max_new_tokens), text, stats)
    if (out_cap > 0) then
      m = min(len(text), int(out_cap) - 1)
      do i = 1, m
        out(i) = text(i:i)
      end do
      out(m + 1) = c_null_char
    end if
    n = int(len(text), c_int)
  end function fortinfer_generate

  subroutine fortinfer_destroy(h) bind(C, name='fortinfer_destroy')
    type(c_ptr), value, intent(in) :: h
    type(engine_t), pointer :: e
    if (.not. c_associated(h)) return
    call c_f_pointer(h, e)
    deallocate(e)
  end subroutine fortinfer_destroy

end module fortinfer_capi
