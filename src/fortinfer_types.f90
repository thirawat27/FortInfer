!> Core kinds, GGML type identifiers and the data structures shared by every
!> FortInfer module.  All matrices follow Fortran column-major order:
!> a weight that PyTorch stores as W[out, in] lives here as W(in, out), so the
!> reduction axis of y = W x is the contiguous one.
module fortinfer_types
  use, intrinsic :: iso_fortran_env, only: int8, int16, int32, int64, real32, real64
  implicit none
  private

  integer, parameter, public :: sp  = real32
  integer, parameter, public :: dp  = real64
  integer, parameter, public :: i8  = int8
  integer, parameter, public :: i16 = int16
  integer, parameter, public :: i32 = int32
  integer, parameter, public :: i64 = int64

  ! GGML tensor element types (subset understood by FortInfer).
  integer, parameter, public :: ggml_f32  = 0
  integer, parameter, public :: ggml_f16  = 1
  integer, parameter, public :: ggml_q4_0 = 2
  integer, parameter, public :: ggml_q4_1 = 3
  integer, parameter, public :: ggml_q5_0 = 6
  integer, parameter, public :: ggml_q5_1 = 7
  integer, parameter, public :: ggml_q8_0 = 8
  integer, parameter, public :: ggml_q2_k = 10
  integer, parameter, public :: ggml_q3_k = 11
  integer, parameter, public :: ggml_q4_k = 12
  integer, parameter, public :: ggml_q5_k = 13
  integer, parameter, public :: ggml_q6_k = 14
  integer, parameter, public :: ggml_bf16 = 30

  ! Rotary embedding pairing conventions.
  integer, parameter, public :: rope_norm = 0   !< pairs (2i, 2i+1)   - llama
  integer, parameter, public :: rope_neox = 2   !< pairs (i, i + d/2) - qwen2/qwen3

  !> Hyper-parameters read from GGUF metadata.
  type, public :: model_config_t
    character(len=:), allocatable :: arch
    character(len=:), allocatable :: name
    integer  :: dim        = 0   !< residual stream width
    integer  :: hidden_dim = 0   !< FFN inner width
    integer  :: n_layers   = 0
    integer  :: n_heads    = 0
    integer  :: n_kv_heads = 0
    integer  :: head_dim   = 0   !< may differ from dim / n_heads (qwen3)
    integer  :: n_rot      = 0   !< rotary dimensions per head
    integer  :: vocab_size = 0
    integer  :: ctx_train  = 0   !< training context length
    integer  :: max_seq    = 0   !< allocated KV-cache length
    real(sp) :: norm_eps   = 1.0e-5_sp
    real(sp) :: rope_theta = 10000.0_sp
    real(sp) :: rope_scale = 1.0_sp   !< linear RoPE scaling factor (pos / factor), folded into rope_freqs
    integer  :: rope_type  = rope_norm
    logical  :: has_qkv_bias    = .false.
    logical  :: has_qk_norm     = .false.
    logical  :: tied_embeddings = .false.
    ! ---- Gemma family (gemma, gemma2, gemma3)
    logical  :: ffn_gelu      = .false.  !< GEGLU feed-forward (gelu(gate) * up) instead of SwiGLU
    logical  :: has_post_norm = .false.  !< RMSNorm on the attention and FFN outputs before the residual add
    real(sp) :: embd_scale    = 1.0_sp   !< token embeddings are multiplied by this (Gemma: sqrt(dim))
    integer  :: swa_window    = 0        !< sliding-window attention size in positions (0 = none)
    integer  :: swa_pattern   = 0        !< layer l (1-based) is sliding-window when mod(l-1, p) < p-1
    real(sp) :: rope_theta_swa = 0.0_sp  !< RoPE base of sliding-window layers, no rope_freqs (0 = rope_theta)
    real(sp) :: attn_softcap  = 0.0_sp   !< scores -> c tanh(scores / c) (Gemma 2; 0 = off)
    real(sp) :: final_softcap = 0.0_sp   !< same for the logits
    ! ---- OLMoE: RMSNorm over the whole q / k vector (not per head)
    logical  :: qk_norm_full  = .false.
    ! ---- Mixture of experts (qwen2moe, qwen3moe, mixtral, olmoe)
    integer  :: n_expert      = 0        !< experts per layer (0 = dense FFN)
    integer  :: n_expert_used = 0        !< experts selected per token (top-k)
    integer  :: ff_exp        = 0        !< hidden width of one expert
    integer  :: ff_shexp      = 0        !< hidden width of the shared expert (qwen2moe; 0 = none)
    logical  :: moe_norm_w    = .false.  !< renormalise the top-k weights to sum 1 (qwen3moe, mixtral)
  end type model_config_t

  !> A (possibly quantized) weight matrix of logical shape (n_in, n_out).
  !> Column j holds GGML row j: either as reals (F32) or as raw GGML blocks.
  type, public :: qmatrix_t
    integer      :: gtype     = ggml_f32
    integer      :: n_in      = 0
    integer      :: n_out     = 0
    integer(i64) :: row_bytes = 0
    real(sp),    allocatable :: f(:,:)   !< (n_in, n_out)      when gtype == ggml_f32
    integer(i8), allocatable :: q(:,:)   !< (row_bytes, n_out) otherwise
  end type qmatrix_t

  type, public :: layer_weights_t
    real(sp), allocatable :: attn_norm(:), ffn_norm(:)
    type(qmatrix_t) :: wq, wk, wv, wo
    real(sp), allocatable :: bq(:), bk(:), bv(:)          !< optional QKV bias (qwen2)
    real(sp), allocatable :: q_norm(:), k_norm(:)         !< optional per-head norm (qwen3)
    real(sp), allocatable :: post_attn_norm(:), post_ffn_norm(:)  !< optional (gemma2/3)
    type(qmatrix_t) :: w_gate, w_up, w_down
    ! ---- MoE: the experts' weights are stacked GGML tensors [n_in, n_out, n_expert],
    ! held as one qmatrix of n_out * n_expert rows; expert e (1-based) is rows
    ! (e-1)*n_out+1 .. e*n_out, i.e. byte offset (e-1)*n_out*row_bytes.
    type(qmatrix_t) :: w_gate_inp                      !< router (dim, n_expert)
    type(qmatrix_t) :: w_gate_exps, w_up_exps          !< (dim, ff_exp * n_expert)
    type(qmatrix_t) :: w_down_exps                     !< (ff_exp, dim * n_expert)
    type(qmatrix_t) :: w_gate_sh, w_up_sh, w_down_sh   !< shared expert (qwen2moe)
    real(sp), allocatable :: gate_inp_sh(:)            !< (dim) sigmoid gate of the shared expert
  end type layer_weights_t

  type, public :: model_weights_t
    type(qmatrix_t) :: token_embd                          !< (dim, vocab)
    real(sp), allocatable :: output_norm(:)
    type(qmatrix_t) :: output                              !< unused when tied
    real(sp), allocatable :: rope_freqs(:)                 !< (n_rot/2) Llama-3.1 RoPE divisors, if present
    type(layer_weights_t), allocatable :: layers(:)
  end type model_weights_t

  !> Activation buffers and KV cache for single-token decoding.
  type, public :: run_state_t
    real(sp), allocatable :: x(:), xb(:), xb2(:)           !< (dim)
    real(sp), allocatable :: hb(:), hb2(:)                 !< (hidden_dim)
    real(sp), allocatable :: q(:)                          !< (head_dim * n_heads)
    real(sp), allocatable :: k(:), v(:)                    !< (head_dim * n_kv_heads)
    real(sp), allocatable :: att_out(:)                    !< (head_dim * n_heads)
    real(sp), allocatable :: att(:,:)                      !< (max_seq, n_heads)
    real(sp), allocatable :: logits(:)                     !< (vocab)
    real(sp), allocatable :: key_cache(:,:,:,:)            !< (head_dim, n_kv, max_seq, n_layers)
    real(sp), allocatable :: value_cache(:,:,:,:)
    ! ---- MoE (allocated when cfg%n_expert > 0)
    real(sp), allocatable :: router(:)                     !< (n_expert) logits -> probabilities
    integer,  allocatable :: sel(:)                        !< (n_expert_used) selected experts, 1-based
    real(sp), allocatable :: wts(:)                        !< (n_expert_used) their weights
    real(sp), allocatable :: he(:,:), he2(:,:)             !< (max(ff_exp, ff_shexp), n_expert_used + 1)
    real(sp), allocatable :: ye(:,:)                       !< (dim, n_expert_used + 1) expert outputs
    real(sp) :: sh_gate = 0                                !< sigmoid gate of the shared expert
  end type run_state_t

  !> Activations for a batch of up to n_max prompt tokens (column t = token t).
  type, public :: batch_state_t
    integer :: n_max = 0
    real(sp), allocatable :: x(:,:), xb(:,:), xb2(:,:)     !< (dim, n_max)
    real(sp), allocatable :: hb(:,:), hb2(:,:)             !< (hidden_dim, n_max)
    real(sp), allocatable :: q(:,:), att_out(:,:)          !< (q_dim, n_max)
    real(sp), allocatable :: k(:,:), v(:,:)                !< (kv_dim, n_max)
    real(sp), allocatable :: router(:,:)                   !< (n_expert, n_max)  MoE only
    integer,  allocatable :: sel(:,:)                      !< (n_expert_used, n_max)
    real(sp), allocatable :: wts(:,:)                      !< (n_expert_used, n_max)
  end type batch_state_t

  public :: alloc_run_state, alloc_batch_state, layer_window, layer_local_rope

contains

  !> Sliding-window size of layer l (1-based), 0 for full attention.
  pure integer function layer_window(cfg, l)
    type(model_config_t), intent(in) :: cfg
    integer, intent(in) :: l
    layer_window = 0
    if (cfg%swa_window <= 0) return
    if (cfg%swa_pattern <= 1) then
      layer_window = cfg%swa_window
    else if (mod(l - 1, cfg%swa_pattern) < cfg%swa_pattern - 1) then
      layer_window = cfg%swa_window
    end if
  end function layer_window

  !> Layer l uses its own RoPE base (cfg%rope_theta_swa, without rope_freqs).
  pure logical function layer_local_rope(cfg, l)
    type(model_config_t), intent(in) :: cfg
    integer, intent(in) :: l
    layer_local_rope = cfg%rope_theta_swa > 0.0_sp .and. layer_window(cfg, l) > 0
  end function layer_local_rope

  !> Allocate activation buffers and a host KV cache for the first
  !> n_cache_layers layers (default: all; GPU-offloaded layers keep theirs in VRAM).
  subroutine alloc_run_state(cfg, s, n_cache_layers)
    type(model_config_t), intent(in)  :: cfg
    type(run_state_t),    intent(out) :: s
    integer, intent(in), optional     :: n_cache_layers
    integer :: q_dim, kv_dim, nl

    q_dim  = cfg%head_dim * cfg%n_heads
    kv_dim = cfg%head_dim * cfg%n_kv_heads
    allocate(s%x(cfg%dim), s%xb(cfg%dim), s%xb2(cfg%dim))
    allocate(s%hb(cfg%hidden_dim), s%hb2(cfg%hidden_dim))
    allocate(s%q(q_dim), s%att_out(q_dim), s%k(kv_dim), s%v(kv_dim))
    allocate(s%att(cfg%max_seq, cfg%n_heads))
    allocate(s%logits(cfg%vocab_size))
    if (cfg%n_expert > 0) then
      allocate(s%router(cfg%n_expert), s%sel(cfg%n_expert_used), s%wts(cfg%n_expert_used))
      allocate(s%he (max(cfg%ff_exp, cfg%ff_shexp), cfg%n_expert_used + 1))
      allocate(s%he2(max(cfg%ff_exp, cfg%ff_shexp), cfg%n_expert_used + 1))
      allocate(s%ye(cfg%dim, cfg%n_expert_used + 1))
      s%router = 0; s%sel = 1; s%wts = 0; s%he = 0; s%he2 = 0; s%ye = 0
    end if
    nl = cfg%n_layers
    if (present(n_cache_layers)) nl = max(0, min(n_cache_layers, cfg%n_layers))
    allocate(s%key_cache  (cfg%head_dim, cfg%n_kv_heads, cfg%max_seq, nl))
    allocate(s%value_cache(cfg%head_dim, cfg%n_kv_heads, cfg%max_seq, nl))
    s%x = 0; s%xb = 0; s%xb2 = 0; s%hb = 0; s%hb2 = 0
    s%q = 0; s%k = 0; s%v = 0; s%att_out = 0; s%att = 0; s%logits = 0
    s%key_cache = 0; s%value_cache = 0
  end subroutine alloc_run_state

  subroutine alloc_batch_state(cfg, b, n_max)
    type(model_config_t), intent(in)  :: cfg
    type(batch_state_t),  intent(out) :: b
    integer,              intent(in)  :: n_max
    integer :: q_dim, kv_dim
    q_dim  = cfg%head_dim * cfg%n_heads
    kv_dim = cfg%head_dim * cfg%n_kv_heads
    b%n_max = n_max
    allocate(b%x(cfg%dim, n_max), b%xb(cfg%dim, n_max), b%xb2(cfg%dim, n_max))
    allocate(b%hb(cfg%hidden_dim, n_max), b%hb2(cfg%hidden_dim, n_max))
    allocate(b%q(q_dim, n_max), b%att_out(q_dim, n_max), b%k(kv_dim, n_max), b%v(kv_dim, n_max))
    b%x = 0; b%xb = 0; b%xb2 = 0; b%hb = 0; b%hb2 = 0
    b%q = 0; b%att_out = 0; b%k = 0; b%v = 0
    if (cfg%n_expert > 0) then
      allocate(b%router(cfg%n_expert, n_max), b%sel(cfg%n_expert_used, n_max), b%wts(cfg%n_expert_used, n_max))
      b%router = 0; b%sel = 1; b%wts = 0
    end if
  end subroutine alloc_batch_state

end module fortinfer_types
