!> Optional NVIDIA GPU backend through the CUDA *driver* API.
!>
!> Nothing CUDA is linked: nvcuda.dll (Windows) / libcuda.so.1 (Linux) is
!> opened at run time with the OS loader, entry points are resolved into
!> Fortran procedure pointers (bind(C) abstract interfaces), and the kernels
!> come from PTX embedded in fortinfer_cuda_ptx.  Without an NVIDIA driver
!> gpu_init simply reports failure and FortInfer stays on the CPU path.
!>
!> Device data mirrors the CPU layouts exactly (GGML weight rows, KV cache
!> (head_dim, n_kv, max_seq) per layer), so offloaded layers are a drop-in
!> replacement for CPU layers inside `forward`.
!>
!> The module keeps a single process-wide CUDA context (one device).
module fortinfer_cuda
  use, intrinsic :: iso_c_binding
  use fortinfer_types
  use fortinfer_cuda_ptx, only: cuda_ptx_source, cuda_ptx_sm80
  use fortinfer_math, only: moe_route
  implicit none
  private

  integer(c_int), parameter :: cuda_success = 0

  ! ------------------------------------------------------------ OS loader --
  interface
#ifdef _WIN32
    function os_load(name) bind(C, name='LoadLibraryA') result(h)
      import :: c_ptr, c_char
      character(kind=c_char), intent(in) :: name(*)
      type(c_ptr) :: h
    end function os_load
    function os_sym(h, name) bind(C, name='GetProcAddress') result(f)
      import :: c_ptr, c_funptr, c_char
      type(c_ptr), value :: h
      character(kind=c_char), intent(in) :: name(*)
      type(c_funptr) :: f
    end function os_sym
#else
    function c_dlopen(name, flag) bind(C, name='dlopen') result(h)
      import :: c_ptr, c_char, c_int
      character(kind=c_char), intent(in) :: name(*)
      integer(c_int), value :: flag
      type(c_ptr) :: h
    end function c_dlopen
    function os_sym(h, name) bind(C, name='dlsym') result(f)
      import :: c_ptr, c_funptr, c_char
      type(c_ptr), value :: h
      character(kind=c_char), intent(in) :: name(*)
      type(c_funptr) :: f
    end function os_sym
#endif
  end interface

  ! ---------------------------------------------- CUDA driver signatures --
  abstract interface
    function i_cuInit(flags) bind(C) result(r)
      import :: c_int
      integer(c_int), value :: flags
      integer(c_int) :: r
    end function
    function i_cuDeviceGet(dev, ordinal) bind(C) result(r)
      import :: c_int
      integer(c_int), intent(out) :: dev
      integer(c_int), value :: ordinal
      integer(c_int) :: r
    end function
    function i_cuDeviceGetName(name, length, dev) bind(C) result(r)
      import :: c_int, c_char
      character(kind=c_char), intent(out) :: name(*)
      integer(c_int), value :: length, dev
      integer(c_int) :: r
    end function
    function i_cuDeviceGetAttribute(v, attrib, dev) bind(C) result(r)
      import :: c_int
      integer(c_int), intent(out) :: v
      integer(c_int), value :: attrib, dev
      integer(c_int) :: r
    end function
    function i_cuCtxCreate(ctx, flags, dev) bind(C) result(r)
      import :: c_int, c_ptr
      type(c_ptr), intent(out) :: ctx
      integer(c_int), value :: flags, dev
      integer(c_int) :: r
    end function
    function i_cuModuleLoadData(module, image) bind(C) result(r)
      import :: c_int, c_ptr
      type(c_ptr), intent(out) :: module
      type(c_ptr), value :: image
      integer(c_int) :: r
    end function
    function i_cuModuleGetFunction(fn, module, name) bind(C) result(r)
      import :: c_int, c_ptr, c_char
      type(c_ptr), intent(out) :: fn
      type(c_ptr), value :: module
      character(kind=c_char), intent(in) :: name(*)
      integer(c_int) :: r
    end function
    function i_cuMemAlloc(dptr, bytes) bind(C) result(r)
      import :: c_int, c_int64_t, c_size_t
      integer(c_int64_t), intent(out) :: dptr
      integer(c_size_t), value :: bytes
      integer(c_int) :: r
    end function
    function i_cuMemFree(dptr) bind(C) result(r)
      import :: c_int, c_int64_t
      integer(c_int64_t), value :: dptr
      integer(c_int) :: r
    end function
    function i_cuMemcpyHtoD(dst, src, bytes) bind(C) result(r)
      import :: c_int, c_int64_t, c_ptr, c_size_t
      integer(c_int64_t), value :: dst
      type(c_ptr), value :: src
      integer(c_size_t), value :: bytes
      integer(c_int) :: r
    end function
    function i_cuMemcpyDtoH(dst, src, bytes) bind(C) result(r)
      import :: c_int, c_int64_t, c_ptr, c_size_t
      type(c_ptr), value :: dst
      integer(c_int64_t), value :: src
      integer(c_size_t), value :: bytes
      integer(c_int) :: r
    end function
    function i_cuMemcpyDtoD(dst, src, bytes) bind(C) result(r)
      import :: c_int, c_int64_t, c_size_t
      integer(c_int64_t), value :: dst, src
      integer(c_size_t), value :: bytes
      integer(c_int) :: r
    end function
    function i_cuMemsetD8(dst, val, bytes) bind(C) result(r)
      import :: c_int, c_int64_t, c_size_t, c_signed_char
      integer(c_int64_t), value :: dst
      integer(c_signed_char), value :: val
      integer(c_size_t), value :: bytes
      integer(c_int) :: r
    end function
    function i_cuMemGetInfo(free, total) bind(C) result(r)
      import :: c_int, c_size_t
      integer(c_size_t), intent(out) :: free, total
      integer(c_int) :: r
    end function
    function i_cuLaunchKernel(f, gx, gy, gz, bx, by, bz, shmem, stream, params, extra) bind(C) result(r)
      import :: c_int, c_ptr
      type(c_ptr), value :: f
      integer(c_int), value :: gx, gy, gz, bx, by, bz, shmem
      type(c_ptr), value :: stream
      type(c_ptr), intent(in) :: params(*)
      type(c_ptr), value :: extra
      integer(c_int) :: r
    end function
    function i_cuCtxSynchronize() bind(C) result(r)
      import :: c_int
      integer(c_int) :: r
    end function
    ! ---- streams and graphs (optional: decode falls back to direct launches)
    function i_cuStreamCreate(stream, flags) bind(C) result(r)
      import :: c_int, c_ptr
      type(c_ptr), intent(out) :: stream
      integer(c_int), value :: flags
      integer(c_int) :: r
    end function
    function i_cuStreamBeginCapture(stream, mode) bind(C) result(r)
      import :: c_int, c_ptr
      type(c_ptr), value :: stream
      integer(c_int), value :: mode
      integer(c_int) :: r
    end function
    function i_cuStreamEndCapture(stream, graph) bind(C) result(r)
      import :: c_int, c_ptr
      type(c_ptr), value :: stream
      type(c_ptr), intent(out) :: graph
      integer(c_int) :: r
    end function
    function i_cuGraphInstantiateWithFlags(exec, graph, flags) bind(C) result(r)
      import :: c_int, c_ptr, c_long_long
      type(c_ptr), intent(out) :: exec
      type(c_ptr), value :: graph
      integer(c_long_long), value :: flags
      integer(c_int) :: r
    end function
    function i_cuGraphExecUpdate(exec, graph, info) bind(C) result(r)
      import :: c_int, c_ptr, c_int64_t
      type(c_ptr), value :: exec, graph
      integer(c_int64_t), intent(out) :: info(4)      !< CUgraphExecUpdateResultInfo (24 bytes)
      integer(c_int) :: r
    end function
    function i_cuGraphLaunch(exec, stream) bind(C) result(r)
      import :: c_int, c_ptr
      type(c_ptr), value :: exec, stream
      integer(c_int) :: r
    end function
    function i_cuGraphDestroy(graph) bind(C) result(r)
      import :: c_int, c_ptr
      type(c_ptr), value :: graph
      integer(c_int) :: r
    end function
    ! ---- events (FORTINFER_PROFILE=1 only)
    function i_cuEventCreate(ev, flags) bind(C) result(r)
      import :: c_int, c_ptr
      type(c_ptr), intent(out) :: ev
      integer(c_int), value :: flags
      integer(c_int) :: r
    end function
    function i_cuEventRecord(ev, stream) bind(C) result(r)
      import :: c_int, c_ptr
      type(c_ptr), value :: ev, stream
      integer(c_int) :: r
    end function
    function i_cuEventElapsedTime(ms, a, b) bind(C) result(r)
      import :: c_int, c_ptr, c_float
      real(c_float), intent(out) :: ms
      type(c_ptr), value :: a, b
      integer(c_int) :: r
    end function
  end interface

  procedure(i_cuInit),              pointer :: cuInit              => null()
  procedure(i_cuDeviceGet),         pointer :: cuDeviceGet         => null()
  procedure(i_cuDeviceGetName),     pointer :: cuDeviceGetName     => null()
  procedure(i_cuDeviceGetAttribute), pointer :: cuDeviceGetAttribute => null()
  procedure(i_cuCtxCreate),         pointer :: cuCtxCreate         => null()
  procedure(i_cuModuleLoadData),    pointer :: cuModuleLoadData    => null()
  procedure(i_cuModuleGetFunction), pointer :: cuModuleGetFunction => null()
  procedure(i_cuMemAlloc),          pointer :: cuMemAlloc          => null()
  procedure(i_cuMemFree),           pointer :: cuMemFree           => null()
  procedure(i_cuMemcpyHtoD),        pointer :: cuMemcpyHtoD        => null()
  procedure(i_cuMemcpyDtoH),        pointer :: cuMemcpyDtoH        => null()
  procedure(i_cuMemcpyDtoD),        pointer :: cuMemcpyDtoD        => null()
  procedure(i_cuMemsetD8),          pointer :: cuMemsetD8          => null()
  procedure(i_cuMemGetInfo),        pointer :: cuMemGetInfo        => null()
  procedure(i_cuLaunchKernel),      pointer :: cuLaunchKernel      => null()
  procedure(i_cuCtxSynchronize),    pointer :: cuCtxSynchronize    => null()
  procedure(i_cuStreamCreate),      pointer :: cuStreamCreate      => null()
  procedure(i_cuStreamBeginCapture), pointer :: cuStreamBeginCapture => null()
  procedure(i_cuStreamEndCapture),  pointer :: cuStreamEndCapture  => null()
  procedure(i_cuGraphInstantiateWithFlags), pointer :: cuGraphInstantiateWithFlags => null()
  procedure(i_cuGraphExecUpdate),   pointer :: cuGraphExecUpdate   => null()
  procedure(i_cuGraphLaunch),       pointer :: cuGraphLaunch       => null()
  procedure(i_cuGraphDestroy),      pointer :: cuGraphDestroy      => null()
  procedure(i_cuGraphDestroy),      pointer :: cuGraphExecDestroy  => null()
  procedure(i_cuEventCreate),       pointer :: cuEventCreate       => null()
  procedure(i_cuEventRecord),       pointer :: cuEventRecord       => null()
  procedure(i_cuEventElapsedTime),  pointer :: cuEventElapsedTime  => null()

  ! ---- kernel profiler (FORTINFER_PROFILE=1): an event before every launch,
  ! GPU time between consecutive events summed per kernel name
  !> g_matmul reuses the int8 X in mmq_xq while q_keep is set and X, n, n_in match
  logical :: q_keep = .false.
  integer(c_int64_t) :: q_src = 0
  integer :: q_n = 0, q_in = 0
  logical :: prof_on = .false.
  integer, parameter :: prof_cap = 2048, prof_nmax = 128
  type(c_ptr) :: prof_ev(0:prof_cap), prof_ev2(prof_cap)
  type(c_ptr) :: prof_fn(prof_cap) = c_null_ptr
  integer :: prof_n = 0, prof_nk = 0
  type(c_ptr) :: prof_kfn(prof_nmax) = c_null_ptr
  character(len=24) :: prof_kname(prof_nmax) = ''
  real(dp) :: prof_ms(prof_nmax) = 0
  integer :: prof_cnt(prof_nmax) = 0

  ! ------------------------------------------------------ process state ----
  logical     :: initialised = .false.
  type(c_ptr) :: ctx = c_null_ptr, cu_mod = c_null_ptr
  type(c_ptr) :: k_matvec, k_matvec_q4k, k_matvec_q6k, k_matmul, k_matmul_q4k, k_matmul_q6k, &
                 k_quantize_q8, k_mmq_q4k, k_mmq_q6k, k_mmq_q5k, k_mmq_q8_0, k_matvec_q8_0, k_matvec_q5k, &
                 k_tc_q4k, k_tc_q5k, k_tc_q6k, k_tc_q8_0, k_add_bias, k_rmsnorm, k_rmsnorm_heads, k_add, k_swiglu, k_geglu, k_rope, &
                 k_attn_part, k_attn_part_tile, k_attn_combine, &
                 k_attn_part_h, k_attn_part_tile_h, k_rope_h, k_store_h, k_fa_tc64, k_fa_tc128, k_fa_tc256, &
                 k_attn_dec, k_attn_dec_h, k_qkv_post, k_add_rmsnorm, k_nll, &
                 k_rope_table, k_rope_cs, k_tc_q4_0, k_tc_q4_1, k_tc_q5_0, k_tc_q5_1, k_tc_q2k, k_tc_q3k, k_tc_f16, k_tc_bf16
  !> Mat-vec kernels for the 32-weight block types, indexed by GGML type id (2, 3, 6, 7).
  type(c_ptr) :: k_mv32(ggml_q4_0:ggml_q5_1) = c_null_ptr
  type(c_ptr) :: k_matvec_f16 = c_null_ptr, k_matvec_q2k = c_null_ptr, k_matvec_q3k = c_null_ptr
  !> Decode mat-vec on int8 activations (dp4a) for Q4_K / Q5_K / Q6_K; mvq_rows = MVQ_R in gpu/kernels.cu.
  type(c_ptr) :: k_mvq_q4k = c_null_ptr, k_mvq_q5k = c_null_ptr, k_mvq_q6k = c_null_ptr
  !> Mixture of experts: gather routed token columns / scatter-add weighted expert outputs.
  !> Optional: without them (an older PTX image) MoE layers stay on the CPU.
  type(c_ptr) :: k_moe_gather = c_null_ptr, k_moe_scatter = c_null_ptr
  logical :: have_moe = .false.
  integer, parameter :: mvq_rows = 1
  !> GPU KV cache in fp16 (default, like llama.cpp: half the VRAM and half the
  !> bytes read per decoded token); fp32 keeps it bit-compatible with the CPU path.
  logical :: kv_f16 = .true.
  integer, parameter :: att_chunk = 256   !< = ATT_CHUNK in gpu/kernels.cu
  integer, parameter :: att_gmax  = 8     !< = ATT_GMAX: query heads per attention block
  !> int8 activation scratch for the dp4a (MMQ) prefill kernels: Xq (n_in, n_batch)
  !> int8 and Xd (n_in/32, n_batch) float2 (scale, sum); sized in gpu_offload.
  logical :: use_mmq = .true.
  !> int8 tensor-core (mma.sync) prefill kernels: available on compute capability
  !> >= 8.0 when the compute_80 PTX image loaded; use_tc can switch them off.
  logical :: have_tc = .false., use_tc = .true.
  integer :: cc_major = 0, cc_minor = 0
  integer(c_int64_t) :: mmq_xq = 0, mmq_xd = 0
  !> All kernels go to `stream` (a blocking stream, so the synchronous memcpys on
  !> the legacy stream still order with it).  Decode captures one token's
  !> kernels into a CUDA graph and updates the instantiated graph in place
  !> (cuGraphExecUpdate): one cuGraphLaunch instead of ~570 cuLaunchKernel.
  type(c_ptr) :: stream = c_null_ptr, graph_exec = c_null_ptr
  !> LoRA (fine-tuning / --lora): applied after the q and v mat-muls while
  !> lora_dev_on; lora_u (r, n_batch) and lora_t (max(q_dim, kv_dim), n_batch) scratch
  logical :: lora_dev_on = .false.
  integer(c_int64_t) :: lora_u = 0, lora_t = 0
  !> fine-tuning loss: logits of up to nll_cols columns, targets and per-column NLL
  integer, parameter :: nll_cols = 16
  integer(c_int64_t) :: nll_l = 0, nll_tg = 0, nll_o = 0
  logical :: have_graphs = .false., use_graphs = .true.
  character(len=:), allocatable, target :: ptx_image
  character(len=:), allocatable :: device_name

  ! ------------------------------------------------------- device model ----
  type, public :: gpu_mat_t
    integer(c_int64_t) :: ptr = 0
    integer      :: gtype = 0, n_in = 0, n_out = 0
    integer(i64) :: row_bytes = 0
  end type gpu_mat_t

  type, public :: gpu_layer_t
    type(gpu_mat_t) :: wq, wk, wv, wo, w_gate, w_up, w_down
    integer(c_int64_t) :: attn_norm = 0, ffn_norm = 0
    integer(c_int64_t) :: bq = 0, bk = 0, bv = 0, q_norm = 0, k_norm = 0
    integer(c_int64_t) :: post_attn_norm = 0, post_ffn_norm = 0   !< Gemma 2/3
    integer(c_int64_t) :: kcache = 0, vcache = 0
    type(gpu_mat_t) :: lqa, lqb, lva, lvb        !< LoRA A (dim, r) and scale*B (r, out) on q and v
    !> MoE: router, stacked experts (expert e = rows (e-1)*n_out/n_expert+1 ..), shared expert
    type(gpu_mat_t) :: w_gate_inp, w_gate_exps, w_up_exps, w_down_exps
    type(gpu_mat_t) :: w_gate_sh, w_up_sh, w_down_sh, gate_inp_sh
  end type gpu_layer_t

  type, public :: gpu_model_t
    logical :: active = .false.
    integer :: first_layer = huge(1)      !< layers >= first_layer run on the GPU
    logical :: output_on_gpu = .false.
    type(gpu_layer_t), allocatable :: layers(:)
    type(gpu_mat_t)    :: output
    integer(c_int64_t) :: output_norm = 0
    integer(c_int64_t) :: rope_ff = 0     !< rope_freqs divisors (0 = none)
    integer :: kv_es = 4                  !< bytes per KV-cache element (2 = fp16, 4 = fp32)
    integer(c_int64_t) :: kst = 0, vst = 0 !< fp32 staging of new K/V rows (fp16 cache only)
    integer(c_int64_t) :: rope_cs = 0     !< RoPE cos/sin table (2, n_rot/2, n_batch), per forward pass
    integer(c_int64_t) :: rope_cs_swa = 0 !< same for Gemma 3's local layers (own base, no rope_freqs)
    integer :: n_batch = 1                !< token columns in the activation buffers
    !> activations, column k = token k: x/xb/xb2 (dim, n_batch), hb/hb2 (hidden, n_batch),
    !> q/att_out (q_dim, n_batch), att = split-K attention partials
    !> (head_dim + 2, ceil(max_seq / att_chunk), n_heads, n_batch)
    integer(c_int64_t) :: x = 0, xb = 0, xb2 = 0, hb = 0, hb2 = 0, q = 0, att = 0, att_out = 0, logits = 0
    !> MoE scratch: gathered tokens moe_x / expert outputs moe_y (dim, n_batch), router
    !> logits moe_r (n_expert + 1, n_batch), per-pair token columns moe_idx and weights
    !> moe_w ((n_expert_used + 1) * n_batch)
    integer(c_int64_t) :: moe_x = 0, moe_y = 0, moe_r = 0, moe_idx = 0, moe_w = 0
    integer(i64)       :: bytes = 0       !< device memory in use
  end type gpu_model_t

  public :: gpu_init, gpu_device_name, gpu_offload, gpu_layer_forward, gpu_output, gpu_free, gpu_kv_shift, gpu_alloc
  public :: gpu_upload_vec, gpu_download_vec, gpu_upload_mat, gpu_column, gpu_set_mmq, gpu_set_tc, gpu_has_tc, gpu_matmul_host
  public :: gpu_set_kv_f16, gpu_attention_host, gpu_decode, gpu_set_graphs, gpu_profile_report
  public :: gpu_lora_set, gpu_lora_enable, gpu_seq_nll

contains

  ! ===================================================== initialisation ===

  !> Load the driver, create a context on device 0 and JIT the embedded PTX.
  subroutine gpu_init(ok, msg)
    logical, intent(out) :: ok
    character(len=:), allocatable, intent(out) :: msg
    type(c_ptr) :: lib
    integer(c_int) :: dev, r
    character(kind=c_char) :: name(256)
    integer :: i

    ok = initialised
    if (ok) return
#ifdef _WIN32
    lib = os_load('nvcuda.dll' // c_null_char)
#else
    lib = c_dlopen('libcuda.so.1' // c_null_char, 2_c_int)
#endif
    if (.not. c_associated(lib)) then
      msg = 'no NVIDIA driver found (nvcuda.dll / libcuda.so.1)'
      return
    end if
    if (.not. bind_all(lib)) then
      msg = 'NVIDIA driver is missing required CUDA entry points'
      return
    end if
    r = cuInit(0_c_int);                      if (fail(r, 'cuInit', msg)) return
    r = cuDeviceGet(dev, 0_c_int);            if (fail(r, 'cuDeviceGet', msg)) return
    r = cuDeviceGetName(name, 256_c_int, dev); if (fail(r, 'cuDeviceGetName', msg)) return
    device_name = ''
    do i = 1, 256
      if (name(i) == c_null_char) exit
      device_name = device_name // name(i)
    end do
    r = cuCtxCreate(ctx, 0_c_int, dev);       if (fail(r, 'cuCtxCreate', msg)) return
    ! blocking stream (flags 0): synchronous legacy-stream copies still wait for it
    if (have_graphs) then
      if (cuStreamCreate(stream, 0_c_int) /= cuda_success) then
        stream = c_null_ptr; have_graphs = .false.
      end if
    end if
    ! compute capability (attributes 75 / 76): sm_80+ gets the image with tensor-core kernels
    if (cuDeviceGetAttribute(cc_major, 75_c_int, dev) /= 0) cc_major = 0
    if (cuDeviceGetAttribute(cc_minor, 76_c_int, dev) /= 0) cc_minor = 0
    have_tc = .false.
    if (cc_major >= 8) then
      call cuda_ptx_sm80(ptx_image)              ! NUL-terminated, heap-allocated
      have_tc = cuModuleLoadData(cu_mod, c_loc(ptx_image)) == 0
    end if
    if (.not. have_tc) then
      call cuda_ptx_source(ptx_image)
      r = cuModuleLoadData(cu_mod, c_loc(ptx_image)); if (fail(r, 'cuModuleLoadData (PTX JIT)', msg)) return
    end if
    deallocate(ptx_image)
    if (.not. get_fn('fi_matvec', k_matvec, msg)) return
    if (.not. get_fn('fi_matvec_q4k', k_matvec_q4k, msg)) return
    if (.not. get_fn('fi_matvec_q6k', k_matvec_q6k, msg)) return
    if (.not. get_fn('fi_matmul', k_matmul, msg)) return
    if (.not. get_fn('fi_matmul_q4k', k_matmul_q4k, msg)) return
    if (.not. get_fn('fi_matmul_q6k', k_matmul_q6k, msg)) return
    if (.not. get_fn('fi_quantize_q8', k_quantize_q8, msg)) return
    if (.not. get_fn('fi_mmq_q4k', k_mmq_q4k, msg)) return
    if (.not. get_fn('fi_mmq_q6k', k_mmq_q6k, msg)) return
    if (.not. get_fn('fi_mmq_q5k', k_mmq_q5k, msg)) return
    if (.not. get_fn('fi_mmq_q8_0', k_mmq_q8_0, msg)) return
    if (.not. get_fn('fi_matvec_q8_0', k_matvec_q8_0, msg)) return
    if (.not. get_fn('fi_matvec_q5k', k_matvec_q5k, msg)) return
    if (.not. get_fn('fi_matvec_q4_0', k_mv32(ggml_q4_0), msg)) return
    if (.not. get_fn('fi_matvec_q4_1', k_mv32(ggml_q4_1), msg)) return
    if (.not. get_fn('fi_matvec_q5_0', k_mv32(ggml_q5_0), msg)) return
    if (.not. get_fn('fi_matvec_q5_1', k_mv32(ggml_q5_1), msg)) return
    if (.not. get_fn('fi_matvec_f16', k_matvec_f16, msg)) return
    if (.not. get_fn('fi_matvec_q2k', k_matvec_q2k, msg)) return
    if (.not. get_fn('fi_matvec_q3k', k_matvec_q3k, msg)) return
    if (.not. get_fn('fi_mvq_q4k', k_mvq_q4k, msg)) return
    if (.not. get_fn('fi_mvq_q5k', k_mvq_q5k, msg)) return
    if (.not. get_fn('fi_mvq_q6k', k_mvq_q6k, msg)) return
    if (.not. get_fn('fi_add_bias', k_add_bias, msg)) return
    if (.not. get_fn('fi_rmsnorm', k_rmsnorm, msg)) return
    if (.not. get_fn('fi_rmsnorm_heads', k_rmsnorm_heads, msg)) return
    if (.not. get_fn('fi_add', k_add, msg)) return
    if (.not. get_fn('fi_swiglu', k_swiglu, msg)) return
    if (.not. get_fn('fi_geglu', k_geglu, msg)) return
    if (.not. get_fn('fi_rope', k_rope, msg)) return
    if (.not. get_fn('fi_attn_part', k_attn_part, msg)) return
    if (.not. get_fn('fi_attn_part_tile', k_attn_part_tile, msg)) return
    if (.not. get_fn('fi_attn_part_h', k_attn_part_h, msg)) return
    if (.not. get_fn('fi_attn_part_tile_h', k_attn_part_tile_h, msg)) return
    if (.not. get_fn('fi_attn_dec', k_attn_dec, msg)) return
    if (.not. get_fn('fi_qkv_post', k_qkv_post, msg)) return
    if (.not. get_fn('fi_add_rmsnorm', k_add_rmsnorm, msg)) return
    if (.not. get_fn('fi_nll', k_nll, msg)) return
    if (.not. get_fn('fi_attn_dec_h', k_attn_dec_h, msg)) return
    if (.not. get_fn('fi_rope_h', k_rope_h, msg)) return
    if (.not. get_fn('fi_store_h', k_store_h, msg)) return
    if (.not. get_fn('fi_rope_table', k_rope_table, msg)) return
    if (.not. get_fn('fi_rope_cs', k_rope_cs, msg)) return
    if (.not. get_fn('fi_attn_combine', k_attn_combine, msg)) return
    block
      character(len=:), allocatable :: msg2
      have_moe = get_fn('fi_moe_gather', k_moe_gather, msg2)
      if (have_moe) have_moe = get_fn('fi_moe_scatter', k_moe_scatter, msg2)
    end block
    if (have_tc) then
      if (.not. get_fn('fi_tc_q4k', k_tc_q4k, msg)) return
      if (.not. get_fn('fi_tc_q5k', k_tc_q5k, msg)) return
      if (.not. get_fn('fi_tc_q6k', k_tc_q6k, msg)) return
      if (.not. get_fn('fi_tc_q8_0', k_tc_q8_0, msg)) return
      if (.not. get_fn('fi_tc_q4_0', k_tc_q4_0, msg)) return
      if (.not. get_fn('fi_tc_q4_1', k_tc_q4_1, msg)) return
      if (.not. get_fn('fi_tc_q5_0', k_tc_q5_0, msg)) return
      if (.not. get_fn('fi_tc_q5_1', k_tc_q5_1, msg)) return
      if (.not. get_fn('fi_tc_q2k', k_tc_q2k, msg)) return
      if (.not. get_fn('fi_tc_q3k', k_tc_q3k, msg)) return
      if (.not. get_fn('fi_tc_f16', k_tc_f16, msg)) return
      if (.not. get_fn('fi_tc_bf16', k_tc_bf16, msg)) return
      if (.not. get_fn('fi_fa_tc64', k_fa_tc64, msg)) return
      if (.not. get_fn('fi_fa_tc128', k_fa_tc128, msg)) return
      if (.not. get_fn('fi_fa_tc256', k_fa_tc256, msg)) return
    end if
    block
      character(len=8) :: env
      integer :: st, i
      call get_environment_variable('FORTINFER_PROFILE', env, status=st)
      if (st == 0 .and. env /= '0' .and. associated(cuEventElapsedTime)) then
        prof_on = .true.
        do i = 0, prof_cap
          call check(cuEventCreate(prof_ev(i), 0_c_int), 'cuEventCreate')
          if (i > 0) call check(cuEventCreate(prof_ev2(i), 0_c_int), 'cuEventCreate')
        end do
      end if
    end block
    initialised = .true.
    ok = .true.
    msg = ''
  end subroutine gpu_init

  function gpu_device_name() result(s)
    character(len=:), allocatable :: s
    s = 'none'
    if (allocated(device_name)) s = device_name
  end function gpu_device_name

  logical function bind_all(lib)
    type(c_ptr), intent(in) :: lib
    type(c_funptr) :: f
    bind_all = .false.
    f = sym('cuInit');                if (.not. c_associated(f)) return; call c_f_procpointer(f, cuInit)
    f = sym('cuDeviceGet');           if (.not. c_associated(f)) return; call c_f_procpointer(f, cuDeviceGet)
    f = sym('cuDeviceGetName');       if (.not. c_associated(f)) return; call c_f_procpointer(f, cuDeviceGetName)
    f = sym('cuDeviceGetAttribute');  if (.not. c_associated(f)) return; call c_f_procpointer(f, cuDeviceGetAttribute)
    f = sym('cuCtxCreate_v2');        if (.not. c_associated(f)) return; call c_f_procpointer(f, cuCtxCreate)
    f = sym('cuModuleLoadData');      if (.not. c_associated(f)) return; call c_f_procpointer(f, cuModuleLoadData)
    f = sym('cuModuleGetFunction');   if (.not. c_associated(f)) return; call c_f_procpointer(f, cuModuleGetFunction)
    f = sym('cuMemAlloc_v2');         if (.not. c_associated(f)) return; call c_f_procpointer(f, cuMemAlloc)
    f = sym('cuMemFree_v2');          if (.not. c_associated(f)) return; call c_f_procpointer(f, cuMemFree)
    f = sym('cuMemcpyHtoD_v2');       if (.not. c_associated(f)) return; call c_f_procpointer(f, cuMemcpyHtoD)
    f = sym('cuMemcpyDtoH_v2');       if (.not. c_associated(f)) return; call c_f_procpointer(f, cuMemcpyDtoH)
    f = sym('cuMemcpyDtoD_v2');       if (.not. c_associated(f)) return; call c_f_procpointer(f, cuMemcpyDtoD)
    f = sym('cuMemsetD8_v2');         if (.not. c_associated(f)) return; call c_f_procpointer(f, cuMemsetD8)
    f = sym('cuMemGetInfo_v2');       if (.not. c_associated(f)) return; call c_f_procpointer(f, cuMemGetInfo)
    f = sym('cuLaunchKernel');        if (.not. c_associated(f)) return; call c_f_procpointer(f, cuLaunchKernel)
    f = sym('cuCtxSynchronize');      if (.not. c_associated(f)) return; call c_f_procpointer(f, cuCtxSynchronize)
    bind_all = .true.
    ! optional (CUDA 12 driver): stream capture + graph update for decode
    have_graphs = .false.
    f = sym('cuStreamCreate');              if (.not. c_associated(f)) return; call c_f_procpointer(f, cuStreamCreate)
    f = sym('cuStreamBeginCapture_v2');     if (.not. c_associated(f)) return
    call c_f_procpointer(f, cuStreamBeginCapture)
    f = sym('cuStreamEndCapture');          if (.not. c_associated(f)) return; call c_f_procpointer(f, cuStreamEndCapture)
    f = sym('cuGraphInstantiateWithFlags'); if (.not. c_associated(f)) return
    call c_f_procpointer(f, cuGraphInstantiateWithFlags)
    f = sym('cuGraphExecUpdate_v2');        if (.not. c_associated(f)) return; call c_f_procpointer(f, cuGraphExecUpdate)
    f = sym('cuGraphLaunch');               if (.not. c_associated(f)) return; call c_f_procpointer(f, cuGraphLaunch)
    f = sym('cuGraphDestroy');              if (.not. c_associated(f)) return; call c_f_procpointer(f, cuGraphDestroy)
    f = sym('cuGraphExecDestroy');          if (.not. c_associated(f)) return; call c_f_procpointer(f, cuGraphExecDestroy)
    have_graphs = .true.
    f = sym('cuEventCreate');               if (.not. c_associated(f)) return; call c_f_procpointer(f, cuEventCreate)
    f = sym('cuEventRecord');               if (.not. c_associated(f)) return; call c_f_procpointer(f, cuEventRecord)
    f = sym('cuEventElapsedTime_v2');       if (.not. c_associated(f)) f = sym('cuEventElapsedTime')
    if (.not. c_associated(f)) return
    call c_f_procpointer(f, cuEventElapsedTime)
  contains
    type(c_funptr) function sym(name)
      character(len=*), intent(in) :: name
      sym = os_sym(lib, name // c_null_char)
    end function sym
  end function bind_all

  logical function get_fn(name, fn, msg)
    character(len=*), intent(in)  :: name
    type(c_ptr),      intent(out) :: fn
    character(len=:), allocatable, intent(inout) :: msg
    integer(c_int) :: r
    r = cuModuleGetFunction(fn, cu_mod, name // c_null_char)
    get_fn = .not. fail(r, 'cuModuleGetFunction ' // name, msg)
    if (get_fn .and. prof_nk < prof_nmax) then     ! names for the profiler
      prof_nk = prof_nk + 1
      prof_kfn(prof_nk) = fn; prof_kname(prof_nk) = name
    end if
  end function get_fn

  logical function fail(r, what, msg)
    integer(c_int),   intent(in) :: r
    character(len=*), intent(in) :: what
    character(len=:), allocatable, intent(inout) :: msg
    character(len=16) :: code
    fail = r /= cuda_success
    if (fail) then
      write (code, '(i0)') r
      msg = what // ' failed (CUresult ' // trim(code) // ')'
    end if
  end function fail

  !> Abort on an unexpected driver error after initialisation succeeded.
  subroutine check(r, what)
    integer(c_int),   intent(in) :: r
    character(len=*), intent(in) :: what
    character(len=:), allocatable :: msg
    if (fail(r, what, msg)) error stop 'FortInfer CUDA error: ' // msg
  end subroutine check

  ! ====================================================== memory helpers ===

  integer(c_int64_t) function dalloc(g, bytes) result(p)
    type(gpu_model_t), intent(inout) :: g
    integer(i64),      intent(in)    :: bytes
    call check(cuMemAlloc(p, int(max(bytes, 4_i64), c_size_t)), 'cuMemAlloc')
    g%bytes = g%bytes + bytes
  end function dalloc

  integer(c_int64_t) function upload_vec(g, v) result(p)
    type(gpu_model_t), intent(inout) :: g
    real(sp), intent(in), target :: v(:)
    p = dalloc(g, 4_i64 * size(v))
    call check(cuMemcpyHtoD(p, c_loc(v), int(4 * size(v), c_size_t)), 'cuMemcpyHtoD')
  end function upload_vec

  !> Device buffer of n floats counted in g%bytes (used by tests).
  integer(c_int64_t) function gpu_alloc(g, n) result(p)
    type(gpu_model_t), intent(inout) :: g
    integer,           intent(in)    :: n
    p = dalloc(g, 4_i64 * n)
  end function gpu_alloc

  !> Copy a host vector to an existing device buffer.
  subroutine gpu_upload_vec(dst, v)
    integer(c_int64_t), intent(in) :: dst
    real(sp), intent(in), target :: v(:)
    call check(cuMemcpyHtoD(dst, c_loc(v), int(4 * size(v), c_size_t)), 'cuMemcpyHtoD')
  end subroutine gpu_upload_vec

  !> Copy a contiguous host matrix (column-major) to an existing device buffer.
  subroutine gpu_upload_mat(dst, a)
    integer(c_int64_t), intent(in) :: dst
    real(sp), intent(in), target, contiguous :: a(:,:)
    call check(cuMemcpyHtoD(dst, c_loc(a), int(4_i64 * size(a, kind=i64), c_size_t)), 'cuMemcpyHtoD')
  end subroutine gpu_upload_mat

  !> Device address of column k (1-based) of a buffer with n floats per column.
  pure integer(c_int64_t) function gpu_column(base, n, k)
    integer(c_int64_t), intent(in) :: base
    integer, intent(in) :: n, k
    gpu_column = base + 4_c_int64_t * n * (k - 1)
  end function gpu_column

  !> Copy a device buffer into a host vector (synchronises the GPU).
  subroutine gpu_download_vec(v, src)
    real(sp), intent(inout), target :: v(:)
    integer(c_int64_t), intent(in) :: src
    call check(cuMemcpyDtoH(c_loc(v), src, int(4 * size(v), c_size_t)), 'cuMemcpyDtoH')
  end subroutine gpu_download_vec

  !> Upload a weight matrix (GGML rows, any supported type) and optionally
  !> release the host copy.
  subroutine upload_mat(g, m, d, release)
    type(gpu_model_t), intent(inout) :: g
    type(qmatrix_t), intent(inout), target :: m
    type(gpu_mat_t), intent(out) :: d
    logical, intent(in) :: release
    integer(i64) :: bytes
    d%gtype = m%gtype; d%n_in = m%n_in; d%n_out = m%n_out
    if (m%gtype == ggml_f32) then
      d%row_bytes = 4_i64 * m%n_in
      bytes = d%row_bytes * m%n_out
      d%ptr = dalloc(g, bytes)
      call check(cuMemcpyHtoD(d%ptr, c_loc(m%f), int(bytes, c_size_t)), 'cuMemcpyHtoD')
      if (release) deallocate(m%f)
    else
      d%row_bytes = m%row_bytes
      bytes = d%row_bytes * m%n_out
      d%ptr = dalloc(g, bytes)
      call check(cuMemcpyHtoD(d%ptr, c_loc(m%q), int(bytes, c_size_t)), 'cuMemcpyHtoD')
      if (release) deallocate(m%q)
    end if
  end subroutine upload_mat

  pure integer(i64) function mat_bytes(m)
    type(qmatrix_t), intent(in) :: m
    if (m%gtype == ggml_f32) then
      mat_bytes = 4_i64 * m%n_in * m%n_out
    else
      mat_bytes = m%row_bytes * m%n_out
    end if
  end function mat_bytes

  ! =========================================================== offload =====

  !> Move the last n_gpu layers (all when n_gpu < 0 or >= n_layers, which also
  !> moves the output head) to the GPU, releasing their host weights.  The layer
  !> count is reduced automatically to what fits in free VRAM.  n_batch is the
  !> largest prompt chunk processed at once (capped so attention scratch <= 512 MiB).
  subroutine gpu_offload(cfg, w, g, n_gpu, n_done, n_batch)
    type(model_config_t),  intent(in)    :: cfg
    type(model_weights_t), intent(inout) :: w
    type(gpu_model_t),     intent(out)   :: g
    integer, intent(in)  :: n_gpu
    integer, intent(out) :: n_done
    integer, intent(in)  :: n_batch
    integer(c_size_t) :: vfree, vtotal
    integer :: nb
    integer(i64) :: per_layer, kv_bytes, act_bytes, head_bytes, budget, att_floats
    integer :: want, l, q_dim, kv_dim, max_in, hid
    type(qmatrix_t) :: gsh
    logical :: with_output

    n_done = 0
    if (.not. initialised .or. n_gpu == 0) return
    if (cfg%n_expert > 0 .and. .not. have_moe) return
    q_dim  = cfg%n_heads * cfg%head_dim
    kv_dim = cfg%n_kv_heads * cfg%head_dim
    hid    = max(cfg%hidden_dim, cfg%ff_exp, cfg%ff_shexp)
    max_in = max(cfg%dim, hid, cfg%n_heads * cfg%head_dim)
    want = cfg%n_layers
    if (n_gpu > 0) want = min(n_gpu, cfg%n_layers)
    ! attention scratch per token: chunk partials (m, l, acc(hd)) for every head
    att_floats = int(att_nchunk(cfg%max_seq), i64) * (cfg%head_dim + 2) * cfg%n_heads
    nb = int(max(1_i64, min(int(max(n_batch, 1), i64), 536870912_i64 / (4_i64 * att_floats))))

    ! --- size the request against free VRAM (keep 5% + 256 MiB headroom)
    call check(cuMemGetInfo(vfree, vtotal), 'cuMemGetInfo')
    budget = int(real(vfree, dp) * 0.95_dp, i64) - 268435456_i64
    g%kv_es = merge(2, 4, kv_f16)
    kv_bytes = 2_i64 * g%kv_es * kv_dim * cfg%max_seq
    per_layer = kv_bytes + mat_bytes(w%layers(1)%wq) + mat_bytes(w%layers(1)%wk) + &
                mat_bytes(w%layers(1)%wv) + mat_bytes(w%layers(1)%wo) + &
                mat_bytes(w%layers(1)%w_gate) + mat_bytes(w%layers(1)%w_up) + &
                mat_bytes(w%layers(1)%w_down) + 4_i64 * (2 * cfg%dim + 2 * q_dim + 2 * kv_dim)
    if (cfg%n_expert > 0) &            ! MoE layers: the dense FFN matrices are empty
      per_layer = per_layer + mat_bytes(w%layers(1)%w_gate_inp) + mat_bytes(w%layers(1)%w_gate_exps) + &
                  mat_bytes(w%layers(1)%w_up_exps) + mat_bytes(w%layers(1)%w_down_exps) + &
                  mat_bytes(w%layers(1)%w_gate_sh) + mat_bytes(w%layers(1)%w_up_sh) + &
                  mat_bytes(w%layers(1)%w_down_sh) + 4_i64 * cfg%dim
    act_bytes = 4_i64 * nb * (3 * cfg%dim + 2 * hid + 2 * q_dim + att_floats + 2 * kv_dim) + &
                4_i64 * cfg%vocab_size + &
                int(nb, i64) * max_in * 5 / 4
    if (cfg%tied_embeddings) then
      head_bytes = mat_bytes(w%token_embd) + 4_i64 * cfg%dim
    else
      head_bytes = mat_bytes(w%output) + 4_i64 * cfg%dim
    end if
    with_output = want == cfg%n_layers .and. act_bytes + head_bytes + per_layer * want <= budget
    if (.not. with_output) want = int(max(0_i64, min(int(want, i64), (budget - act_bytes) / per_layer)))
    if (want == 0) return

    g%first_layer = cfg%n_layers - want + 1
    if (allocated(w%rope_freqs)) g%rope_ff = upload_vec(g, w%rope_freqs)
    g%output_on_gpu = with_output
    allocate(g%layers(cfg%n_layers))

    g%n_batch = nb
    g%x       = dalloc(g, 4_i64 * nb * cfg%dim)
    g%xb      = dalloc(g, 4_i64 * nb * cfg%dim)
    g%xb2     = dalloc(g, 4_i64 * nb * cfg%dim)
    g%hb      = dalloc(g, 4_i64 * nb * hid)
    g%hb2     = dalloc(g, 4_i64 * nb * hid)
    if (cfg%n_expert > 0) then
      g%moe_x   = dalloc(g, 4_i64 * nb * cfg%dim)
      g%moe_y   = dalloc(g, 4_i64 * nb * cfg%dim)
      g%moe_r   = dalloc(g, 4_i64 * nb * (cfg%n_expert + 1))
      g%moe_idx = dalloc(g, 4_i64 * nb * (cfg%n_expert_used + 1))
      g%moe_w   = dalloc(g, 4_i64 * nb * (cfg%n_expert_used + 1))
    end if
    g%q       = dalloc(g, 4_i64 * nb * q_dim)
    g%att_out = dalloc(g, 4_i64 * nb * q_dim)
    ! decode splits into chunks of down to att_chunk / 8 positions: >= 8 token slots
    g%att     = dalloc(g, 4_i64 * max(nb, 8) * att_floats)
    g%rope_cs = dalloc(g, 4_i64 * nb * cfg%n_rot)
    if (cfg%rope_theta_swa > 0.0_sp) g%rope_cs_swa = dalloc(g, 4_i64 * nb * cfg%n_rot)
    if (kv_f16) then
      g%kst   = dalloc(g, 4_i64 * nb * kv_dim)
      g%vst   = dalloc(g, 4_i64 * nb * kv_dim)
    end if
    g%logits  = dalloc(g, 4_i64 * cfg%vocab_size)
    mmq_xq    = dalloc(g, int(nb, i64) * max_in)
    mmq_xd    = dalloc(g, int(nb, i64) * max_in / 4)       ! 8 bytes per 32 inputs

    do l = g%first_layer, cfg%n_layers
      associate (h => w%layers(l), d => g%layers(l))
        call upload_mat(g, h%wq, d%wq, .true.)
        call upload_mat(g, h%wk, d%wk, .true.)
        call upload_mat(g, h%wv, d%wv, .true.)
        call upload_mat(g, h%wo, d%wo, .true.)
        if (cfg%n_expert > 0) then
          call upload_mat(g, h%w_gate_inp,  d%w_gate_inp,  .true.)
          call upload_mat(g, h%w_gate_exps, d%w_gate_exps, .true.)
          call upload_mat(g, h%w_up_exps,   d%w_up_exps,   .true.)
          call upload_mat(g, h%w_down_exps, d%w_down_exps, .true.)
          if (cfg%ff_shexp > 0) then
            call upload_mat(g, h%w_gate_sh, d%w_gate_sh, .true.)
            call upload_mat(g, h%w_up_sh,   d%w_up_sh,   .true.)
            call upload_mat(g, h%w_down_sh, d%w_down_sh, .true.)
            gsh%gtype = ggml_f32; gsh%n_in = cfg%dim; gsh%n_out = 1
            gsh%f = reshape(h%gate_inp_sh, [cfg%dim, 1])
            call upload_mat(g, gsh, d%gate_inp_sh, .true.)
          end if
        else
          call upload_mat(g, h%w_gate, d%w_gate, .true.)
          call upload_mat(g, h%w_up,   d%w_up,   .true.)
          call upload_mat(g, h%w_down, d%w_down, .true.)
        end if
        d%attn_norm = upload_vec(g, h%attn_norm)
        d%ffn_norm  = upload_vec(g, h%ffn_norm)
        if (cfg%has_qkv_bias) then
          d%bq = upload_vec(g, h%bq); d%bk = upload_vec(g, h%bk); d%bv = upload_vec(g, h%bv)
        end if
        if (cfg%has_qk_norm) then
          d%q_norm = upload_vec(g, h%q_norm); d%k_norm = upload_vec(g, h%k_norm)
        end if
        if (cfg%has_post_norm) then
          d%post_attn_norm = upload_vec(g, h%post_attn_norm); d%post_ffn_norm = upload_vec(g, h%post_ffn_norm)
        end if
        d%kcache = dalloc(g, kv_bytes / 2)
        d%vcache = dalloc(g, kv_bytes / 2)
        call check(cuMemsetD8(d%kcache, 0_c_signed_char, int(kv_bytes / 2, c_size_t)), 'cuMemsetD8')
        call check(cuMemsetD8(d%vcache, 0_c_signed_char, int(kv_bytes / 2, c_size_t)), 'cuMemsetD8')
      end associate
    end do

    if (with_output) then
      g%output_norm = upload_vec(g, w%output_norm)
      if (cfg%tied_embeddings) then
        call upload_mat(g, w%token_embd, g%output, .false.)   ! host copy still used for lookup
      else
        call upload_mat(g, w%output, g%output, .true.)
      end if
    end if
    call check(cuCtxSynchronize(), 'cuCtxSynchronize')
    g%active = .true.
    n_done = want
  end subroutine gpu_offload

  !> Test hook: Y(:, 1:n) = W X(:, 1:n) through the GPU kernels exactly as the
  !> model uses them (mat-vec for n = 1, mat-mul otherwise).  Temporary device
  !> buffers are released afterwards.  Requires gpu_init.
  subroutine gpu_matmul_host(w, x, y)
    type(qmatrix_t), intent(inout), target :: w
    real(sp), intent(in), target, contiguous :: x(:,:)
    real(sp), intent(inout), target, contiguous :: y(:,:)
    type(gpu_model_t) :: g
    type(gpu_mat_t) :: d
    integer(c_int64_t) :: dx, dy, sq, sd
    integer :: n
    n = size(x, 2)
    sq = mmq_xq; sd = mmq_xd
    call upload_mat(g, w, d, .false.)
    dx = dalloc(g, 4_i64 * size(x, kind=i64)); dy = dalloc(g, 4_i64 * size(y, kind=i64))
    mmq_xq = dalloc(g, int(w%n_in, i64) * n); mmq_xd = dalloc(g, int(w%n_in, i64) * n / 4 + 8)
    call gpu_upload_mat(dx, x)
    call g_matmul(d, dx, dy, n)
    call check(cuMemcpyDtoH(c_loc(y), dy, int(4_i64 * size(y, kind=i64), c_size_t)), 'cuMemcpyDtoH')
    call check(cuMemFree(d%ptr), 'cuMemFree'); call check(cuMemFree(dx), 'cuMemFree')
    call check(cuMemFree(dy), 'cuMemFree'); call check(cuMemFree(mmq_xq), 'cuMemFree')
    call check(cuMemFree(mmq_xd), 'cuMemFree')
    mmq_xq = sq; mmq_xd = sd
  end subroutine gpu_matmul_host

  !> Choose the prefill mat-mul for Q4_K / Q6_K: int8 dp4a (default) or FP32.
  !> Use the tensor-core kernels for int8 prefill when the GPU has them (default on).
  !> fp16 (default) or fp32 GPU KV cache; call before gpu_offload.
  subroutine gpu_set_kv_f16(on)
    logical, intent(in) :: on
    kv_f16 = on
  end subroutine gpu_set_kv_f16

  !> CUDA graphs for decode (default on when the driver has them).
  subroutine gpu_set_graphs(on)
    logical, intent(in) :: on
    use_graphs = on
  end subroutine gpu_set_graphs

  subroutine gpu_set_tc(on)
    logical, intent(in) :: on
    use_tc = on
  end subroutine gpu_set_tc

  !> True when the int8 tensor-core kernels are loaded (sm_80+).
  logical function gpu_has_tc()
    gpu_has_tc = have_tc
  end function gpu_has_tc

  subroutine gpu_set_mmq(on)
    logical, intent(in) :: on
    use_mmq = on
  end subroutine gpu_set_mmq

  subroutine gpu_free(g)
    type(gpu_model_t), intent(inout) :: g
    type(gpu_model_t) :: empty
    ! Device memory is released with the process-wide context at exit.
    g = empty
    lora_u = 0; lora_t = 0; lora_dev_on = .false.
    nll_l = 0; nll_tg = 0; nll_o = 0
  end subroutine gpu_free

  ! ======================================================== launchers ======

  !> Profiler: events right before and after the launch of fn (kernel time only,
  !> launch gaps excluded).
  subroutine prof_event(fn)
    type(c_ptr), intent(in) :: fn
    if (prof_n == prof_cap) call prof_flush()
    prof_n = prof_n + 1
    prof_fn(prof_n) = fn
    call check(cuEventRecord(prof_ev(prof_n), stream), 'cuEventRecord')
  end subroutine prof_event
  subroutine prof_after()
    call check(cuEventRecord(prof_ev2(prof_n), stream), 'cuEventRecord')
  end subroutine prof_after

  !> Profiler: close the open interval, wait, and add each interval to its kernel.
  subroutine prof_flush()
    integer :: i, k
    real(c_float) :: ms
    if (prof_n == 0) return
    call check(cuCtxSynchronize(), 'cuCtxSynchronize')
    do i = 1, prof_n
      call check(cuEventElapsedTime(ms, prof_ev(i), prof_ev2(i)), 'cuEventElapsedTime')
      do k = 1, prof_nk
        if (c_associated(prof_kfn(k), prof_fn(i))) exit
      end do
      if (k > prof_nk) cycle
      prof_ms(k) = prof_ms(k) + ms; prof_cnt(k) = prof_cnt(k) + 1
    end do
    prof_n = 0
  end subroutine prof_flush

  !> Print and reset the per-kernel GPU times (FORTINFER_PROFILE=1), e.g. after
  !> the prompt and after generation.
  subroutine gpu_profile_report(label)
    character(len=*), intent(in) :: label
    integer :: k, best, done(prof_nmax)
    real(dp) :: tot
    if (.not. prof_on) return
    call prof_flush()
    tot = sum(prof_ms)
    write (0, '(a,a,a,f0.3,a)') '[profile ', label, '] GPU ', tot, ' ms'
    done = 0
    do
      best = 0
      do k = 1, prof_nk
        if (done(k) == 0 .and. prof_cnt(k) > 0) then
          if (best == 0) then
            best = k
          else if (prof_ms(k) > prof_ms(best)) then
            best = k
          end if
        end if
      end do
      if (best == 0) exit
      done(best) = 1
      write (0, '(2x,a24,f10.3,a,f6.1,a,i8,a,f9.2,a)') prof_kname(best), prof_ms(best), ' ms ', &
        100 * prof_ms(best) / max(tot, 1d-9), ' %', prof_cnt(best), ' calls ', &
        1000 * prof_ms(best) / prof_cnt(best), ' us'
    end do
    prof_ms = 0; prof_cnt = 0
  end subroutine gpu_profile_report

  subroutine keep_xq(on)
    logical, intent(in) :: on
    q_keep = on; q_src = 0
  end subroutine keep_xq

  subroutine launch(fn, grid, block, params)
    type(c_ptr), intent(in) :: fn
    integer,     intent(in) :: grid, block
    type(c_ptr), intent(in) :: params(:)
    if (prof_on) call prof_event(fn)
    call check(cuLaunchKernel(fn, int(grid, c_int), 1_c_int, 1_c_int, int(block, c_int), 1_c_int, 1_c_int, &
                              0_c_int, stream, params, c_null_ptr), 'cuLaunchKernel')
    if (prof_on) call prof_after()
  end subroutine launch

  !> Y(:, 1:n) = W X(:, 1:n).  A single token uses the mat-vec kernels
  !> (specialised Q8_0 / Q4_K / Q5_K / Q6_K); several tokens use the int8 dp4a
  !> kernels for Q8_0 / Q4_K / Q5_K / Q6_K (or FP32 tiled kernels with
  !> --no-mmq), and the generic per-element mat-mul for every other type.
  subroutine g_matmul(m, x, y, n)
    type(gpu_mat_t),    intent(in) :: m
    integer(c_int64_t), intent(in) :: x, y
    integer,            intent(in) :: n
    integer(c_int64_t), target :: a_w, a_rb, a_x, a_y, a_q, a_d
    integer(c_int),     target :: a_t, a_in, a_out, a_n
    type(c_ptr) :: fn
    integer :: tok
    a_w = m%ptr; a_rb = m%row_bytes; a_t = m%gtype; a_in = m%n_in; a_out = m%n_out
    a_x = x; a_y = y; a_n = n
    if (n > 1) then
      ! F16 / BF16 on tensor cores (activations converted to f16 / bf16)
      if (use_mmq .and. have_tc .and. use_tc .and. any(m%gtype == [ggml_f16, ggml_bf16]) .and. &
          mod(m%n_in, 32) == 0 .and. mod(x, 16_i64) == 0) then
        call launch2(merge(k_tc_bf16, k_tc_f16, m%gtype == ggml_bf16), (m%n_out + 63) / 64, (n + 63) / 64, 128, &
                     [c_loc(a_w), c_loc(a_rb), c_loc(a_in), c_loc(a_out), c_loc(a_x), c_loc(a_y), c_loc(a_n)])
        return
      end if
      ! int8 paths: dp4a and tensor cores for Q8_0 / Q4_K..Q6_K; Q4_0..Q5_1, Q2_K, Q3_K on tensor cores only
      ! (32-weight-block types on tensor cores also take n_in % 32 == 0, e.g. Gemma 3's 640)
      if (use_mmq .and. ((mod(m%n_in, 256) == 0 .and. &
          (any(m%gtype == [ggml_q4_k, ggml_q5_k, ggml_q6_k, ggml_q8_0]) .or. &
           (have_tc .and. use_tc .and. any(m%gtype == [ggml_q4_0, ggml_q4_1, ggml_q5_0, ggml_q5_1, ggml_q2_k, ggml_q3_k])))) &
          .or. (have_tc .and. use_tc .and. mod(m%n_in, 32) == 0 .and. &
                any(m%gtype == [ggml_q8_0, ggml_q4_0, ggml_q4_1, ggml_q5_0, ggml_q5_1])))) then
        a_q = mmq_xq; a_d = mmq_xd               ! int8 X + dp4a kernels
        ! one quantization per input shared by consecutive mat-muls (q/k/v, gate/up)
        if (.not. (q_keep .and. x == q_src .and. n == q_n .and. m%n_in == q_in)) then
          call launch(k_quantize_q8, int((int(n, i64) * (m%n_in / 32) + 7) / 8), 256, &
                      [c_loc(a_x), c_loc(a_q), c_loc(a_d), c_loc(a_in), c_loc(a_n)])
          q_src = merge(x, 0_c_int64_t, q_keep); q_n = n; q_in = m%n_in
        end if
        if (have_tc .and. use_tc) then         ! int8 tensor cores: 64 rows x 64 (Q2_K 32) tokens per block
          select case (m%gtype)
          case (ggml_q4_k); fn = k_tc_q4k
          case (ggml_q5_k); fn = k_tc_q5k
          case (ggml_q6_k); fn = k_tc_q6k
          case (ggml_q4_0); fn = k_tc_q4_0
          case (ggml_q4_1); fn = k_tc_q4_1
          case (ggml_q5_0); fn = k_tc_q5_0
          case (ggml_q5_1); fn = k_tc_q5_1
          case (ggml_q2_k); fn = k_tc_q2k
          case (ggml_q3_k); fn = k_tc_q3k
          case default;     fn = k_tc_q8_0
          end select
          tok = merge(32, 64, m%gtype == ggml_q2_k)   ! = TC_TOK(KIND) in gpu/kernels.cu
          call launch2(fn, (m%n_out + 63) / 64, (n + tok - 1) / tok, 128, &
                       [c_loc(a_w), c_loc(a_rb), c_loc(a_in), c_loc(a_out), c_loc(a_q), c_loc(a_d), &
                        c_loc(a_y), c_loc(a_n)])
          return
        end if
        select case (m%gtype)
        case (ggml_q4_k); fn = k_mmq_q4k
        case (ggml_q5_k); fn = k_mmq_q5k
        case (ggml_q6_k); fn = k_mmq_q6k
        case default;     fn = k_mmq_q8_0
        end select
        call launch2(fn, (m%n_out + 31) / 32, (n + 15) / 16, 256, &
                     [c_loc(a_w), c_loc(a_rb), c_loc(a_in), c_loc(a_out), c_loc(a_q), c_loc(a_d), &
                      c_loc(a_y), c_loc(a_n)])
        return
      end if
      select case (m%gtype)
      case (ggml_q4_k)       ! FP32: 32 rows x 16 tokens per block, X staged in shared memory
        call launch2(k_matmul_q4k, (m%n_out + 31) / 32, (n + 15) / 16, 256, &
                     [c_loc(a_w), c_loc(a_rb), c_loc(a_in), c_loc(a_out), c_loc(a_x), c_loc(a_y), c_loc(a_n)])
        return
      case (ggml_q6_k)
        call launch2(k_matmul_q6k, (m%n_out + 31) / 32, (n + 15) / 16, 256, &
                     [c_loc(a_w), c_loc(a_rb), c_loc(a_in), c_loc(a_out), c_loc(a_x), c_loc(a_y), c_loc(a_n)])
        return
      end select
      call launch2(k_matmul, (m%n_out + 7) / 8, (n + 15) / 16, 256, &
                   [c_loc(a_w), c_loc(a_rb), c_loc(a_t), c_loc(a_in), c_loc(a_out), c_loc(a_x), c_loc(a_y), &
                    c_loc(a_n)])
      return
    end if
    ! one token, Q4_K / Q5_K / Q6_K: int8 activations + dp4a, as llama.cpp's mmvq (the FP32
    ! kernels below with --no-mmq); Q4_K / Q5_K read 16-byte vectors: rows 16-byte aligned
    if (use_mmq .and. mod(m%n_in, 256) == 0 .and. (m%gtype == ggml_q6_k .or. &
        (any(m%gtype == [ggml_q4_k, ggml_q5_k]) .and. mod(m%ptr, 16_c_int64_t) == 0))) then
      select case (m%gtype)
      case (ggml_q4_k); fn = k_mvq_q4k
      case (ggml_q5_k); fn = k_mvq_q5k
      case default;     fn = k_mvq_q6k
      end select
      a_q = mmq_xq; a_d = mmq_xd
      if (.not. (q_keep .and. x == q_src .and. n == q_n .and. m%n_in == q_in)) then
        call launch(k_quantize_q8, (m%n_in / 32 + 7) / 8, 256, &
                    [c_loc(a_x), c_loc(a_q), c_loc(a_d), c_loc(a_in), c_loc(a_n)])
        q_src = merge(x, 0_c_int64_t, q_keep); q_n = n; q_in = m%n_in
      end if
      call launch(fn, (m%n_out + 8 * mvq_rows - 1) / (8 * mvq_rows), 256, &
                  [c_loc(a_w), c_loc(a_rb), c_loc(a_in), c_loc(a_out), c_loc(a_q), c_loc(a_d), c_loc(a_y)])
      return
    end if
    select case (m%gtype)
    case (ggml_q4_k)
      call launch(k_matvec_q4k, (m%n_out + 7) / 8, 256, &
                  [c_loc(a_w), c_loc(a_rb), c_loc(a_in), c_loc(a_out), c_loc(a_x), c_loc(a_y)])
    case (ggml_q6_k)
      call launch(k_matvec_q6k, (m%n_out + 7) / 8, 256, &
                  [c_loc(a_w), c_loc(a_rb), c_loc(a_in), c_loc(a_out), c_loc(a_x), c_loc(a_y)])
    case (ggml_q5_k)
      call launch(k_matvec_q5k, (m%n_out + 7) / 8, 256, &
                  [c_loc(a_w), c_loc(a_rb), c_loc(a_in), c_loc(a_out), c_loc(a_x), c_loc(a_y)])
    case (ggml_q8_0)
      call launch(k_matvec_q8_0, (m%n_out + 7) / 8, 256, &
                  [c_loc(a_w), c_loc(a_rb), c_loc(a_in), c_loc(a_out), c_loc(a_x), c_loc(a_y)])
    case (ggml_q4_0, ggml_q4_1, ggml_q5_0, ggml_q5_1)
      call launch(k_mv32(m%gtype), (m%n_out + 7) / 8, 256, &
                  [c_loc(a_w), c_loc(a_rb), c_loc(a_in), c_loc(a_out), c_loc(a_x), c_loc(a_y)])
    case (ggml_q2_k)
      call launch(k_matvec_q2k, (m%n_out + 7) / 8, 256, &
                  [c_loc(a_w), c_loc(a_rb), c_loc(a_in), c_loc(a_out), c_loc(a_x), c_loc(a_y)])
    case (ggml_q3_k)
      call launch(k_matvec_q3k, (m%n_out + 7) / 8, 256, &
                  [c_loc(a_w), c_loc(a_rb), c_loc(a_in), c_loc(a_out), c_loc(a_x), c_loc(a_y)])
    case (ggml_f16)
      if (mod(m%n_in, 8) == 0) then
        call launch(k_matvec_f16, (m%n_out + 7) / 8, 256, &
                    [c_loc(a_w), c_loc(a_rb), c_loc(a_in), c_loc(a_out), c_loc(a_x), c_loc(a_y)])
      else
        call launch(k_matvec, (m%n_out + 7) / 8, 256, &
                    [c_loc(a_w), c_loc(a_rb), c_loc(a_t), c_loc(a_in), c_loc(a_out), c_loc(a_x), c_loc(a_y)])
      end if
    case default
      call launch(k_matvec, (m%n_out + 7) / 8, 256, &
                  [c_loc(a_w), c_loc(a_rb), c_loc(a_t), c_loc(a_in), c_loc(a_out), c_loc(a_x), c_loc(a_y)])
    end select
  end subroutine g_matmul

  subroutine launch2(fn, gx, gy, block, params)
    type(c_ptr), intent(in) :: fn
    integer,     intent(in) :: gx, gy, block
    type(c_ptr), intent(in) :: params(:)
    if (prof_on) call prof_event(fn)
    call check(cuLaunchKernel(fn, int(gx, c_int), int(gy, c_int), 1_c_int, int(block, c_int), 1_c_int, 1_c_int, &
                              0_c_int, stream, params, c_null_ptr), 'cuLaunchKernel')
    if (prof_on) call prof_after()
  end subroutine launch2

  subroutine launch3(fn, gx, gy, gz, block, params)
    type(c_ptr), intent(in) :: fn
    integer,     intent(in) :: gx, gy, gz, block
    type(c_ptr), intent(in) :: params(:)
    if (prof_on) call prof_event(fn)
    call check(cuLaunchKernel(fn, int(gx, c_int), int(gy, c_int), int(gz, c_int), int(block, c_int), 1_c_int, &
                              1_c_int, 0_c_int, stream, params, c_null_ptr), 'cuLaunchKernel')
    if (prof_on) call prof_after()
  end subroutine launch3

  !> RMSNorm of n token columns of length dim.
  subroutine g_rmsnorm(o, x, w, dim, eps, n)
    integer(c_int64_t), intent(in) :: o, x, w
    integer,  intent(in) :: dim, n
    real(sp), intent(in) :: eps
    integer(c_int64_t), target :: a_o, a_x, a_w
    integer(c_int), target :: a_n
    real(c_float),  target :: a_eps
    a_o = o; a_x = x; a_w = w; a_n = dim; a_eps = eps
    call launch(k_rmsnorm, n, 1024, [c_loc(a_o), c_loc(a_x), c_loc(a_w), c_loc(a_n), c_loc(a_eps)])
  end subroutine g_rmsnorm

  !> x += r (r first RMSNorm-ed with pw when pw /= 0); then o = RMSNorm(x) * w
  !> unless w == 0.  n token columns of length dim.
  subroutine g_add_rmsnorm(x, r, pw, w, o, dim, eps, n)
    integer(c_int64_t), intent(in) :: x, r, pw, w, o
    integer,  intent(in) :: dim, n
    real(sp), intent(in) :: eps
    integer(c_int64_t), target :: a_x, a_r, a_pw, a_w, a_o
    integer(c_int), target :: a_n
    real(c_float),  target :: a_eps
    a_x = x; a_r = r; a_pw = pw; a_w = w; a_o = o; a_n = dim; a_eps = eps
    call launch(k_add_rmsnorm, n, 1024, [c_loc(a_x), c_loc(a_r), c_loc(a_pw), c_loc(a_w), c_loc(a_o), &
                                         c_loc(a_n), c_loc(a_eps)])
  end subroutine g_add_rmsnorm

  !> Per-head RMSNorm (qn / kn, 0 = none) + RoPE (table cs) of q(hd, nh, ntok)
  !> and k(hd, nkv, ntok) in place, plus fp16 stores of k and v to kh / vh
  !> when vh /= 0.  Replaces g_rmsnorm_heads x2 + g_rope_cs x2 + g_store_h x2.
  subroutine g_qkv_post(q, k, v, qn, kn, hd, nh, nkv, n_rot, rope_type, ntok, cs, eps, kh, vh)
    integer(c_int64_t), intent(in) :: q, k, v, qn, kn, cs, kh, vh
    integer,  intent(in) :: hd, nh, nkv, n_rot, rope_type, ntok
    real(sp), intent(in) :: eps
    integer(c_int64_t), target :: a_q, a_k, a_v, a_qn, a_kn, a_cs, a_kh, a_vh
    integer(c_int), target :: a_hd, a_nh, a_nkv, a_rot, a_neox
    real(c_float),  target :: a_eps
    a_q = q; a_k = k; a_v = v; a_qn = qn; a_kn = kn; a_cs = cs; a_kh = kh; a_vh = vh
    a_hd = hd; a_nh = nh; a_nkv = nkv; a_rot = n_rot; a_eps = eps
    a_neox = merge(1, 0, rope_type == rope_neox)
    call launch2(k_qkv_post, nh + nkv + merge(nkv, 0, vh /= 0), ntok, 128, &
                 [c_loc(a_q), c_loc(a_k), c_loc(a_v), c_loc(a_qn), c_loc(a_kn), c_loc(a_hd), c_loc(a_nh), &
                  c_loc(a_nkv), c_loc(a_rot), c_loc(a_neox), c_loc(a_cs), c_loc(a_eps), c_loc(a_kh), c_loc(a_vh)])
  end subroutine g_qkv_post

  subroutine g_rmsnorm_heads(v, w, hd, nheads, eps)
    integer(c_int64_t), intent(in) :: v, w
    integer,  intent(in) :: hd, nheads
    real(sp), intent(in) :: eps
    integer(c_int64_t), target :: a_v, a_w
    integer(c_int), target :: a_hd
    real(c_float),  target :: a_eps
    a_v = v; a_w = w; a_hd = hd; a_eps = eps
    call launch(k_rmsnorm_heads, nheads, 128, [c_loc(a_v), c_loc(a_w), c_loc(a_hd), c_loc(a_eps)])
  end subroutine g_rmsnorm_heads

  subroutine g_add(y, x, n)
    integer(c_int64_t), intent(in) :: y, x
    integer, intent(in) :: n
    integer(c_int64_t), target :: a_y, a_x
    integer(c_int), target :: a_n
    a_y = y; a_x = x; a_n = n
    call launch(k_add, (n + 255) / 256, 256, [c_loc(a_y), c_loc(a_x), c_loc(a_n)])
  end subroutine g_add

  subroutine g_add_bias(y, b, n, ntok)
    integer(c_int64_t), intent(in) :: y, b
    integer, intent(in) :: n, ntok
    integer(c_int64_t), target :: a_y, a_b
    integer(c_int), target :: a_n, a_t
    a_y = y; a_b = b; a_n = n; a_t = ntok
    call launch(k_add_bias, (n * ntok + 255) / 256, 256, [c_loc(a_y), c_loc(a_b), c_loc(a_n), c_loc(a_t)])
  end subroutine g_add_bias

  subroutine g_swiglu(gt, u, n)
    integer(c_int64_t), intent(in) :: gt, u
    integer, intent(in) :: n
    integer(c_int64_t), target :: a_g, a_u
    integer(c_int), target :: a_n
    a_g = gt; a_u = u; a_n = n
    call launch(k_swiglu, (n + 255) / 256, 256, [c_loc(a_g), c_loc(a_u), c_loc(a_n)])
  end subroutine g_swiglu

  subroutine g_geglu(gt, u, n)
    integer(c_int64_t), intent(in) :: gt, u
    integer, intent(in) :: n
    integer(c_int64_t), target :: a_g, a_u
    integer(c_int), target :: a_n
    a_g = gt; a_u = u; a_n = n
    call launch(k_geglu, (n + 255) / 256, 256, [c_loc(a_g), c_loc(a_u), c_loc(a_n)])
  end subroutine g_geglu

  subroutine g_rope(v, hd, nheads, n_rot, pos0, theta, rope_type, ntok, ff, f16)
    integer(c_int64_t), intent(in) :: v, ff
    integer,  intent(in) :: hd, nheads, n_rot, pos0, rope_type, ntok
    real(sp), intent(in) :: theta
    logical,  intent(in), optional :: f16  !< v is fp16 (KV cache)
    type(c_ptr) :: fn
    integer(c_int64_t), target :: a_v, a_ff
    integer(c_int), target :: a_hd, a_nh, a_rot, a_pos, a_neox, a_nt
    real(c_float),  target :: a_theta
    a_ff = ff
    a_v = v; a_hd = hd; a_nh = nheads; a_rot = n_rot; a_pos = pos0; a_theta = theta; a_nt = ntok
    a_neox = merge(1, 0, rope_type == rope_neox)
    fn = k_rope
    if (present(f16)) then
      if (f16) fn = k_rope_h
    end if
    call launch(fn, ((n_rot / 2) * nheads * ntok + 127) / 128, 128, &
                [c_loc(a_v), c_loc(a_hd), c_loc(a_nh), c_loc(a_rot), c_loc(a_pos), c_loc(a_theta), &
                 c_loc(a_neox), c_loc(a_nt), c_loc(a_ff)])
  end subroutine g_rope

  subroutine g_rope_table(cs, n_rot, pos0, theta, ntok, ff)
    integer(c_int64_t), intent(in) :: cs, ff
    integer,  intent(in) :: n_rot, pos0, ntok
    real(sp), intent(in) :: theta
    integer(c_int64_t), target :: a_cs, a_ff
    integer(c_int), target :: a_rot, a_pos, a_nt
    real(c_float),  target :: a_theta
    a_cs = cs; a_ff = ff; a_rot = n_rot; a_pos = pos0; a_nt = ntok; a_theta = theta
    call launch(k_rope_table, ((n_rot / 2) * ntok + 127) / 128, 128, &
                [c_loc(a_cs), c_loc(a_rot), c_loc(a_pos), c_loc(a_theta), c_loc(a_nt), c_loc(a_ff)])
  end subroutine g_rope_table

  subroutine g_rope_cs(v, hd, nheads, n_rot, rope_type, ntok, cs)
    integer(c_int64_t), intent(in) :: v, cs
    integer, intent(in) :: hd, nheads, n_rot, rope_type, ntok
    integer(c_int64_t), target :: a_v, a_cs
    integer(c_int), target :: a_hd, a_nh, a_rot, a_neox, a_nt
    a_v = v; a_cs = cs; a_hd = hd; a_nh = nheads; a_rot = n_rot; a_nt = ntok
    a_neox = merge(1, 0, rope_type == rope_neox)
    call launch(k_rope_cs, ((n_rot / 2) * nheads * ntok + 127) / 128, 128, &
                [c_loc(a_v), c_loc(a_hd), c_loc(a_nh), c_loc(a_rot), c_loc(a_neox), c_loc(a_nt), c_loc(a_cs)])
  end subroutine g_rope_cs

  !> dst(1:n) fp16 <- src(1:n) fp32
  subroutine g_store_h(src, dst, n)
    integer(c_int64_t), intent(in) :: src, dst
    integer, intent(in) :: n
    integer(c_int64_t), target :: a_s, a_d
    integer(c_int), target :: a_n
    a_s = src; a_d = dst; a_n = n
    call launch(k_store_h, (n + 255) / 256, 256, [c_loc(a_s), c_loc(a_d), c_loc(a_n)])
  end subroutine g_store_h

  !> Chunks of att_chunk positions per (head, token) in the attention scratch.
  pure integer function att_nchunk(max_seq)
    integer, intent(in) :: max_seq
    att_nchunk = (max_seq + att_chunk - 1) / att_chunk
  end function att_nchunk

  !> Causal attention for ntok query tokens; token k sees n_pos0 + k - 1 + 1
  !> positions.  Split-K: fi_attn_part per (chunk, head, token), then
  !> fi_attn_combine merges the chunk softmax partials.
  subroutine g_attention(q, kc, vc, att, o, hd, nh, nkv, n_pos0, max_seq, ntok, f16, win, cap)
    integer(c_int64_t), intent(in) :: q, kc, vc, att, o
    integer, intent(in) :: hd, nh, nkv, n_pos0, max_seq, ntok
    logical, intent(in) :: f16             !< KV cache in fp16
    integer,  intent(in) :: win            !< sliding window (0 = none)
    real(sp), intent(in) :: cap            !< score soft-cap (0 = none)
    integer(c_int64_t), target :: a_q, a_k, a_v, a_a, a_o
    integer(c_int), target :: a_hd, a_nh, a_nkv, a_np, a_nc, a_gb, a_nt, a_ch, a_win
    real(c_float),  target :: a_cap
    integer :: gq, tq
    a_q = q; a_k = kc; a_v = vc; a_a = att; a_o = o; a_win = win; a_cap = cap
    a_hd = hd; a_nh = nh; a_nkv = nkv; a_np = n_pos0; a_nc = att_nchunk(max_seq); a_ch = att_chunk
    ! query heads per block: the largest divisor of the GQA ratio <= att_gmax
    gq = nh / nkv
    a_gb = min(gq, att_gmax)
    do while (mod(gq, a_gb) /= 0)
      a_gb = a_gb - 1
    end do
    if (ntok == 1) then                    ! decode: one query row per head
      ! Short contexts: halve the chunk (down to 32 positions) until there are
      ! at least 64 blocks, otherwise only nh / gb blocks run (8 for Qwen3-0.6B).
      do while (a_ch > 32 .and. ((n_pos0 + a_ch - 1) / a_ch) * (nh / a_gb) < 64)
        a_ch = a_ch / 2
      end do
      a_nc = (max_seq + a_ch - 1) / a_ch   ! token 0's partials only: fits (see gpu_offload)
      if (hd == 64 .or. hd == 128 .or. hd == 256) then
        ! vector kernel: lane-owned dims, per-warp online softmax (fi_attn_dec)
        call launch3(merge(k_attn_dec_h, k_attn_dec, f16), (n_pos0 + a_ch - 1) / a_ch, nh / a_gb, 1, 128, &
                     [c_loc(a_q), c_loc(a_k), c_loc(a_v), c_loc(a_a), &
                      c_loc(a_hd), c_loc(a_nh), c_loc(a_nkv), c_loc(a_np), c_loc(a_nc), c_loc(a_gb), c_loc(a_ch), &
                      c_loc(a_win), c_loc(a_cap)])
      else
        call launch3(merge(k_attn_part_h, k_attn_part, f16), (n_pos0 + a_ch - 1) / a_ch, nh / a_gb, 1, 256, &
                     [c_loc(a_q), c_loc(a_k), c_loc(a_v), c_loc(a_a), &
                      c_loc(a_hd), c_loc(a_nh), c_loc(a_nkv), c_loc(a_np), c_loc(a_nc), c_loc(a_gb), c_loc(a_ch), &
                      c_loc(a_win), c_loc(a_cap)])
      end if
    else if (f16 .and. have_tc .and. use_tc .and. (hd == 64 .or. hd == 128 .or. hd == 256)) then
      ! prefill on tensor cores: 64 query rows (64/gb tokens x gb heads) per block
      a_nt = ntok
      tq = 64 / a_gb
      call launch3(merge(k_fa_tc256, merge(k_fa_tc128, k_fa_tc64, hd == 128), hd == 256), &
                   att_nchunk(n_pos0 + ntok - 1), &
                   nh / a_gb, (ntok + tq - 1) / tq, 128, &
                   [c_loc(a_q), c_loc(a_k), c_loc(a_v), c_loc(a_a), &
                    c_loc(a_nh), c_loc(a_nkv), c_loc(a_np), c_loc(a_nc), c_loc(a_gb), c_loc(a_nt), &
                    c_loc(a_win), c_loc(a_cap)])
    else                                   ! prefill: K/V tiles shared by tq tokens
      a_nt = ntok
      tq = min(32, 4096 / hd) / a_gb
      call launch3(merge(k_attn_part_tile_h, k_attn_part_tile, f16), att_nchunk(n_pos0 + ntok - 1), &
                   nh / a_gb, (ntok + tq - 1) / tq, 256, &
                   [c_loc(a_q), c_loc(a_k), c_loc(a_v), c_loc(a_a), &
                    c_loc(a_hd), c_loc(a_nh), c_loc(a_nkv), c_loc(a_np), c_loc(a_nc), c_loc(a_gb), c_loc(a_nt), &
                    c_loc(a_win), c_loc(a_cap)])
    end if
    call launch2(k_attn_combine, nh, ntok, hd, &
                 [c_loc(a_a), c_loc(a_o), c_loc(a_hd), c_loc(a_nh), c_loc(a_np), c_loc(a_nc), c_loc(a_ch)])
  end subroutine g_attention

  !> Test helper: causal attention of ntok query tokens q(hd, nh, ntok) at
  !> positions pos0 .. pos0+ntok-1 over a cache k/v(hd, nkv, pos0+ntok) on the
  !> GPU, through the same kernels as the model (f16: fp16 cache).
  subroutine gpu_attention_host(q, k, v, pos0, f16, o, win, cap)
    real(sp), intent(in), target :: q(:,:,:), k(:,:,:), v(:,:,:)
    integer,  intent(in)  :: pos0
    logical,  intent(in)  :: f16
    real(sp), intent(out), target :: o(:,:,:)
    integer,  intent(in), optional :: win
    real(sp), intent(in), optional :: cap
    type(gpu_model_t) :: g
    integer :: hd, nh, nkv, ntok, npos, w_
    real(sp) :: c_
    integer(c_int64_t) :: dq, dk, dv, da, do_, tmp

    hd = size(q, 1); nh = size(q, 2); ntok = size(q, 3)
    nkv = size(k, 2); npos = size(k, 3)
    dq = upload_vec(g, reshape(q, [size(q)]))
    do_ = dalloc(g, 4_i64 * size(o))
    da = dalloc(g, 4_i64 * max(ntok, 8) * nh * att_nchunk(npos) * (hd + 2))
    if (f16) then
      dk = dalloc(g, 2_i64 * size(k)); dv = dalloc(g, 2_i64 * size(v))
      tmp = upload_vec(g, reshape(k, [size(k)])); call g_store_h(tmp, dk, size(k))
      tmp = upload_vec(g, reshape(v, [size(v)])); call g_store_h(tmp, dv, size(v))
    else
      dk = upload_vec(g, reshape(k, [size(k)])); dv = upload_vec(g, reshape(v, [size(v)]))
    end if
    w_ = 0; c_ = 0.0_sp
    if (present(win)) w_ = win
    if (present(cap)) c_ = cap
    call g_attention(dq, dk, dv, da, do_, hd, nh, nkv, pos0 + 1, npos, ntok, f16, w_, c_)
    call check(cuCtxSynchronize(), 'cuCtxSynchronize')
    call check(cuMemcpyDtoH(c_loc(o), do_, int(4_i64 * size(o), c_size_t)), 'cuMemcpyDtoH')
    ! (test-only buffers are released with the context at exit)
  end subroutine gpu_attention_host

  ! ===================================================== layer forward =====

  !> One decoder layer on the GPU for n consecutive tokens at positions
  !> pos0 .. pos0+n-1; reads and updates columns 1..n of g%x in place.
  subroutine gpu_layer_forward(cfg, g, l, pos0, n)
    type(model_config_t), intent(in) :: cfg
    type(gpu_model_t),    intent(in) :: g
    integer, intent(in) :: l, pos0, n
    integer :: hd, nh, nkv, kv_dim, q_dim
    integer(c_int64_t) :: kslot, vslot, cs, qn, kn, kh, vh, pw, nw

    hd = cfg%head_dim; nh = cfg%n_heads; nkv = cfg%n_kv_heads
    q_dim = hd * nh; kv_dim = hd * nkv
    associate (d => g%layers(l))
      ! fp32 cache: K/V for all n tokens are written straight into consecutive
      ! cache slots; fp16 cache: into fp32 staging, converted after RoPE
      if (g%kv_es == 2) then
        kslot = g%kst
        vslot = g%vst
      else
        kslot = d%kcache + 4_c_int64_t * kv_dim * pos0
        vslot = d%vcache + 4_c_int64_t * kv_dim * pos0
      end if

      ! the previous GPU layer already left RMSNorm(x) * attn_norm in g%xb (fused add)
      if (l == g%first_layer) call g_rmsnorm(g%xb, g%x, d%attn_norm, cfg%dim, cfg%norm_eps, n)
      call keep_xq(.true.)                   ! q, k, v share one quantized g%xb
      call g_matmul(d%wq, g%xb, g%q, n)
      call g_matmul(d%wk, g%xb, kslot, n)
      call g_matmul(d%wv, g%xb, vslot, n)
      call keep_xq(.false.)
      if (lora_dev_on .and. d%lqa%ptr /= 0) then
        call g_lora(d%lqa, d%lqb, g%xb, g%q, q_dim, n)
        call g_lora(d%lva, d%lvb, g%xb, vslot, kv_dim, n)
      end if
      if (cfg%has_qkv_bias) then
        call g_add_bias(g%q,  d%bq, q_dim,  n)
        call g_add_bias(kslot, d%bk, kv_dim, n)
        call g_add_bias(vslot, d%bv, kv_dim, n)
      end if
      ! RoPE table: same for every layer of this pass, built at the first GPU layer
      if (l == g%first_layer) then
        call g_rope_table(g%rope_cs, cfg%n_rot, pos0, cfg%rope_theta, n, g%rope_ff)
        if (g%rope_cs_swa /= 0) call g_rope_table(g%rope_cs_swa, cfg%n_rot, pos0, cfg%rope_theta_swa, n, 0_c_int64_t)
      end if
      cs = g%rope_cs
      if (layer_local_rope(cfg, l)) cs = g%rope_cs_swa
      qn = 0; kn = 0
      if (cfg%qk_norm_full) then             ! OLMoE: one RMSNorm over all heads (in place)
        call g_rmsnorm(g%q,  g%q,  d%q_norm, q_dim,  cfg%norm_eps, n)
        call g_rmsnorm(kslot, kslot, d%k_norm, kv_dim, cfg%norm_eps, n)
      else if (cfg%has_qk_norm) then
        qn = d%q_norm; kn = d%k_norm
      end if
      kh = 0; vh = 0
      if (g%kv_es == 2) then
        kh = d%kcache + 2_c_int64_t * kv_dim * pos0
        vh = d%vcache + 2_c_int64_t * kv_dim * pos0
      end if
      ! QK-norm + RoPE + fp16 K/V stores in one launch
      call g_qkv_post(g%q, kslot, vslot, qn, kn, hd, nh, nkv, cfg%n_rot, cfg%rope_type, n, cs, cfg%norm_eps, kh, vh)
      call g_attention(g%q, d%kcache, d%vcache, g%att, g%att_out, hd, nh, nkv, pos0 + 1, cfg%max_seq, n, &
                       g%kv_es == 2, layer_window(cfg, l), cfg%attn_softcap)
      call g_matmul(d%wo, g%att_out, g%xb2, n)
      ! x += [post_attn_norm](xb2); xb = RMSNorm(x) * ffn_norm
      pw = 0
      if (cfg%has_post_norm) pw = d%post_attn_norm
      call g_add_rmsnorm(g%x, g%xb2, pw, d%ffn_norm, g%xb, cfg%dim, cfg%norm_eps, n)
      if (cfg%n_expert > 0) then
        call g_moe_ffn(cfg, g, d, n)
      else
        call keep_xq(.true.)                   ! gate and up share one quantized g%xb
        call g_matmul(d%w_gate, g%xb, g%hb, n)
        call g_matmul(d%w_up,   g%xb, g%hb2, n)
        call keep_xq(.false.)
        if (cfg%ffn_gelu) then
          call g_geglu(g%hb, g%hb2, cfg%hidden_dim * n)
        else
          call g_swiglu(g%hb, g%hb2, cfg%hidden_dim * n)
        end if
        call g_matmul(d%w_down, g%hb, g%xb2, n)
      end if
      ! x += [post_ffn_norm](xb2); xb = RMSNorm(x) * attn_norm of the next layer
      pw = 0
      if (cfg%has_post_norm) pw = d%post_ffn_norm
      nw = 0
      if (l < cfg%n_layers) nw = g%layers(l + 1)%attn_norm
      call g_add_rmsnorm(g%x, g%xb2, pw, nw, g%xb, cfg%dim, cfg%norm_eps, n)
    end associate
  end subroutine gpu_layer_forward

  !> MoE feed-forward of n token columns: g%xb (normed) -> g%xb2.  The router
  !> logits are copied to the host, which picks the top-k experts per token
  !> (moe_route, as the CPU path) and sorts the (token, slot) pairs by expert.
  !> Each active expert then gathers its tokens into g%moe_x and runs its slice
  !> of the stacked weights (a gpu_mat_t view at byte offset (e-1)*rows*row_bytes)
  !> through the ordinary mat-vec / MMQ / tensor-core kernels, and the weighted
  !> outputs are scatter-added into g%xb2.  One token (decode) skips the gather.
  subroutine g_moe_ffn(cfg, g, d, n)
    type(model_config_t), intent(in) :: cfg
    type(gpu_model_t),    intent(in) :: g
    type(gpu_layer_t),    intent(in) :: d
    integer, intent(in) :: n
    real(sp),       allocatable, target :: lg(:,:), wl(:), gs(:)
    integer(c_int), allocatable, target :: idx(:)
    integer,  allocatable :: sel(:,:), cnt(:), start(:)
    real(sp), allocatable :: wts(:,:)
    integer :: k, ff, dm, ne, t, i, e, m, p, np
    integer(c_int64_t) :: xin
    type(gpu_mat_t) :: wg, wu, wd

    k = cfg%n_expert_used; ff = cfg%ff_exp; dm = cfg%dim; ne = cfg%n_expert
    allocate(lg(ne, n), sel(k, n), wts(k, n), cnt(ne), start(ne + 1))
    np = n * k
    if (cfg%ff_shexp > 0) np = np + n
    allocate(idx(np), wl(np))
    call g_matmul(d%w_gate_inp, g%xb, g%moe_r, n)
    call check(cuMemcpyDtoH(c_loc(lg), g%moe_r, int(4 * ne * n, c_size_t)), 'cuMemcpyDtoH')
    cnt = 0
    do t = 1, n
      call moe_route(lg(:, t), k, cfg%moe_norm_w, sel(:, t), wts(:, t))
      do i = 1, k
        cnt(sel(i, t)) = cnt(sel(i, t)) + 1
      end do
    end do
    start(1) = 1
    do e = 1, ne
      start(e + 1) = start(e) + cnt(e)
    end do
    cnt = 0
    do t = 1, n
      do i = 1, k
        e = sel(i, t)
        p = start(e) + cnt(e)
        idx(p) = int(t - 1, c_int); wl(p) = wts(i, t)
        cnt(e) = cnt(e) + 1
      end do
    end do
    if (cfg%ff_shexp > 0) then                 ! shared expert: sigmoid(gate_inp_sh . x) per token
      allocate(gs(n))
      call g_matmul(d%gate_inp_sh, g%xb, g%moe_r, n)
      call check(cuMemcpyDtoH(c_loc(gs), g%moe_r, int(4 * n, c_size_t)), 'cuMemcpyDtoH')
      do t = 1, n
        idx(n * k + t) = int(t - 1, c_int)
        wl(n * k + t) = 1.0_sp / (1.0_sp + exp(-gs(t)))
      end do
    end if
    call check(cuMemcpyHtoD(g%moe_idx, c_loc(idx), int(4 * np, c_size_t)), 'cuMemcpyHtoD')
    call check(cuMemcpyHtoD(g%moe_w,   c_loc(wl),  int(4 * np, c_size_t)), 'cuMemcpyHtoD')
    call check(cuMemsetD8(g%xb2, 0_c_signed_char, int(4_i64 * dm * n, c_size_t)), 'cuMemsetD8')

    do e = 1, ne
      m = cnt(e)
      if (m == 0) cycle
      p = start(e) - 1                         ! 0-based offset of this expert's pairs
      xin = g%xb
      if (n > 1) then
        call g_moe_gather(g%xb, g%moe_x, g%moe_idx + 4_c_int64_t * p, dm, m)
        xin = g%moe_x
      end if
      wg = expert_view(d%w_gate_exps, e, ff)
      wu = expert_view(d%w_up_exps,   e, ff)
      wd = expert_view(d%w_down_exps, e, dm)
      call keep_xq(.true.)
      call g_matmul(wg, xin, g%hb,  m)
      call g_matmul(wu, xin, g%hb2, m)
      call keep_xq(.false.)
      call g_swiglu(g%hb, g%hb2, ff * m)
      call g_matmul(wd, g%hb, g%moe_y, m)
      call g_moe_scatter(g%xb2, g%moe_y, g%moe_idx + 4_c_int64_t * p, g%moe_w + 4_c_int64_t * p, dm, m)
    end do
    if (cfg%ff_shexp > 0) then
      call keep_xq(.true.)
      call g_matmul(d%w_gate_sh, g%xb, g%hb,  n)
      call g_matmul(d%w_up_sh,   g%xb, g%hb2, n)
      call keep_xq(.false.)
      call g_swiglu(g%hb, g%hb2, cfg%ff_shexp * n)
      call g_matmul(d%w_down_sh, g%hb, g%moe_y, n)
      call g_moe_scatter(g%xb2, g%moe_y, g%moe_idx + 4_c_int64_t * n * k, g%moe_w + 4_c_int64_t * n * k, dm, n)
    end if
  end subroutine g_moe_ffn

  !> Expert e (1-based) of a stacked weight: rows (e-1)*rows+1 .. e*rows.
  pure function expert_view(m, e, rows) result(v)
    type(gpu_mat_t), intent(in) :: m
    integer,         intent(in) :: e, rows
    type(gpu_mat_t) :: v
    v = m
    v%n_out = rows
    v%ptr = m%ptr + int(e - 1, c_int64_t) * rows * m%row_bytes
  end function expert_view

  subroutine g_moe_gather(x, xg, idx, dim, m)
    integer(c_int64_t), intent(in) :: x, xg, idx
    integer, intent(in) :: dim, m
    integer(c_int64_t), target :: a_x, a_g, a_i
    integer(c_int), target :: a_n
    a_x = x; a_g = xg; a_i = idx; a_n = dim
    call launch(k_moe_gather, m, 256, [c_loc(a_x), c_loc(a_g), c_loc(a_i), c_loc(a_n)])
  end subroutine g_moe_gather

  subroutine g_moe_scatter(y, yg, idx, w, dim, m)
    integer(c_int64_t), intent(in) :: y, yg, idx, w
    integer, intent(in) :: dim, m
    integer(c_int64_t), target :: a_y, a_g, a_i, a_w
    integer(c_int), target :: a_n
    a_y = y; a_g = yg; a_i = idx; a_w = w; a_n = dim
    call launch(k_moe_scatter, m, 256, [c_loc(a_y), c_loc(a_g), c_loc(a_i), c_loc(a_w), c_loc(a_n)])
  end subroutine g_moe_scatter

  !> Context shift on the GPU layers: drop cache positions n_keep .. n_keep+d-1
  !> (0-based), move positions n_keep+d .. n_past-1 down by d, and rotate the
  !> moved keys by -d positions (RoPE is a rotation: R(p-d) = R(-d) R(p)).
  subroutine gpu_kv_shift(cfg, g, n_keep, d, n_past)
    type(model_config_t), intent(in) :: cfg
    type(gpu_model_t),    intent(in) :: g
    integer, intent(in) :: n_keep, d, n_past
    integer :: l, kv_dim, p, m, n_move
    integer(c_int64_t) :: slot

    if (.not. g%active .or. d <= 0) return
    kv_dim = cfg%head_dim * cfg%n_kv_heads
    slot = int(g%kv_es, c_int64_t) * kv_dim
    n_move = n_past - n_keep - d
    do l = g%first_layer, cfg%n_layers
      associate (dl => g%layers(l))
        ! copy in chunks of <= d positions so source and destination never overlap
        p = 0
        do while (p < n_move)
          m = min(d, n_move - p)
          call check(cuMemcpyDtoD(dl%kcache + slot * (n_keep + p), dl%kcache + slot * (n_keep + d + p), &
                                  int(slot * m, c_size_t)), 'cuMemcpyDtoD')
          call check(cuMemcpyDtoD(dl%vcache + slot * (n_keep + p), dl%vcache + slot * (n_keep + d + p), &
                                  int(slot * m, c_size_t)), 'cuMemcpyDtoD')
          p = p + m
        end do
        ! all moved heads at the same "position" -d: nheads = nkv * n_move, one token
        if (n_move > 0) then
          if (layer_local_rope(cfg, l)) then
            call g_rope(dl%kcache + slot * n_keep, cfg%head_dim, cfg%n_kv_heads * n_move, cfg%n_rot, -d, &
                        cfg%rope_theta_swa, cfg%rope_type, 1, 0_c_int64_t, g%kv_es == 2)
          else
            call g_rope(dl%kcache + slot * n_keep, cfg%head_dim, cfg%n_kv_heads * n_move, cfg%n_rot, -d, &
                        cfg%rope_theta, cfg%rope_type, 1, g%rope_ff, g%kv_es == 2)
          end if
        end if
      end associate
    end do
    call check(cuCtxSynchronize(), 'cuCtxSynchronize')
  end subroutine gpu_kv_shift

  !> One decode step on a fully offloaded tail: layers first_layer..L plus the
  !> output head for the token at pos, logits copied to the host.  g%x must
  !> already hold the residual stream.  With graphs, the ~20 kernels per layer
  !> are captured and replayed as one graph; re-capturing every token keeps the
  !> per-token arguments (pos, attention chunks) current, and cuGraphExecUpdate
  !> patches the instantiated graph instead of rebuilding it.
  subroutine gpu_decode(cfg, g, pos, logits)
    type(model_config_t), intent(in) :: cfg
    type(gpu_model_t),    intent(in) :: g
    integer,  intent(in)    :: pos
    real(sp), intent(inout) :: logits(:)
    type(c_ptr) :: graph
    integer(c_int64_t) :: info(4)
    integer :: l
    logical :: capture

    ! events need direct launches; MoE routing reads the router logits on the host mid-layer
    capture = have_graphs .and. use_graphs .and. .not. prof_on .and. cfg%n_expert == 0
    if (capture) call check(cuStreamBeginCapture(stream, 2_c_int), 'cuStreamBeginCapture')   ! relaxed
    do l = g%first_layer, cfg%n_layers
      call gpu_layer_forward(cfg, g, l, pos, 1)
    end do
    call g_rmsnorm(g%xb, g%x, g%output_norm, cfg%dim, cfg%norm_eps, 1)
    call g_matmul(g%output, g%xb, g%logits, 1)
    if (capture) then
      call check(cuStreamEndCapture(stream, graph), 'cuStreamEndCapture')
      if (c_associated(graph_exec)) then
        if (cuGraphExecUpdate(graph_exec, graph, info) /= cuda_success) then
          call check(cuGraphExecDestroy(graph_exec), 'cuGraphExecDestroy')
          graph_exec = c_null_ptr
        end if
      end if
      if (.not. c_associated(graph_exec)) &
        call check(cuGraphInstantiateWithFlags(graph_exec, graph, 0_c_long_long), 'cuGraphInstantiate')
      call check(cuGraphLaunch(graph_exec, stream), 'cuGraphLaunch')
      call check(cuGraphDestroy(graph), 'cuGraphDestroy')
    end if
    call gpu_download_vec(logits, g%logits)
  end subroutine gpu_decode

  !> Final norm + output projection for token column k; logits copied to host.
  subroutine gpu_output(cfg, g, logits, k)
    type(model_config_t), intent(in) :: cfg
    type(gpu_model_t),    intent(in) :: g
    real(sp), intent(inout) :: logits(:)
    integer,  intent(in)    :: k
    call g_rmsnorm(g%xb, gpu_column(g%x, cfg%dim, k), g%output_norm, cfg%dim, cfg%norm_eps, 1)
    call g_matmul(g%output, g%xb, g%logits, 1)
    call gpu_download_vec(logits, g%logits)
  end subroutine gpu_output

  ! ======================================================== LoRA / loss ====

  !> y(n_out, n) += B^T (A^T x): two small FP32 mat-muls through scratch.
  subroutine g_lora(a, b, x, y, n_out, n)
    type(gpu_mat_t),    intent(in) :: a, b
    integer(c_int64_t), intent(in) :: x, y
    integer,            intent(in) :: n_out, n
    call g_matmul(a, x, lora_u, n)
    call g_matmul(b, lora_u, lora_t, n)
    call g_add(y, lora_t, n_out * n)
  end subroutine g_lora

  !> Upload the LoRA blocks of GPU layer l (b already multiplied by the scale).
  !> Device buffers are allocated on the first call and overwritten afterwards,
  !> so the pointers captured in a decode CUDA graph stay valid.
  subroutine gpu_lora_set(cfg, g, l, aq, bq, av, bv)
    type(model_config_t), intent(in)    :: cfg
    type(gpu_model_t),    intent(inout) :: g
    integer,              intent(in)    :: l
    real(sp), intent(in), contiguous    :: aq(:,:), bq(:,:), av(:,:), bv(:,:)
    integer :: r, q_dim, kv_dim
    if (.not. g%active .or. l < g%first_layer) return
    r = size(aq, 2)
    q_dim = cfg%head_dim * cfg%n_heads; kv_dim = cfg%head_dim * cfg%n_kv_heads
    if (lora_u == 0) then
      lora_u = dalloc(g, 4_i64 * max(r, 16) * g%n_batch)
      lora_t = dalloc(g, 4_i64 * max(q_dim, kv_dim) * g%n_batch)
    end if
    associate (d => g%layers(l))
      call put(d%lqa, aq); call put(d%lqb, bq)
      call put(d%lva, av); call put(d%lvb, bv)
    end associate
  contains
    subroutine put(m, a)
      type(gpu_mat_t), intent(inout) :: m
      real(sp), intent(in), contiguous, target :: a(:,:)
      if (m%ptr == 0) then
        m%gtype = ggml_f32; m%n_in = size(a, 1); m%n_out = size(a, 2)
        m%row_bytes = 4_i64 * m%n_in
        m%ptr = dalloc(g, 4_i64 * size(a, kind=i64))
      end if
      call gpu_upload_mat(m%ptr, a)
    end subroutine put
  end subroutine gpu_lora_set

  subroutine gpu_lora_enable(on)
    logical, intent(in) :: on
    lora_dev_on = on
  end subroutine gpu_lora_enable

  !> Per-token negative log-likelihood after a forward pass over n tokens with
  !> everything (output head included) on the GPU: nll(t) = -log p(tgt(t) | tokens
  !> <= t) for the residual stream left in column t of g%x; tgt(t) < 0 skips t.
  subroutine gpu_seq_nll(cfg, g, n, tgt, nll)
    type(model_config_t), intent(in)    :: cfg
    type(gpu_model_t),    intent(inout) :: g
    integer,              intent(in)    :: n
    real(sp), intent(in)  :: tgt(:)
    real(sp), intent(out) :: nll(:)
    integer :: c0, nc, nmax
    integer(c_int64_t), target :: a_l, a_t, a_o
    integer(c_int), target :: a_v
    real(c_float), target :: a_c
    nmax = min(nll_cols, g%n_batch)
    if (nll_l == 0) then
      nll_l  = dalloc(g, 4_i64 * g%output%n_out * nmax)
      nll_tg = dalloc(g, 4_i64 * g%n_batch)
      nll_o  = dalloc(g, 4_i64 * g%n_batch)
    end if
    call gpu_upload_vec(nll_tg, tgt(1:n))
    call g_rmsnorm(g%xb, g%x, g%output_norm, cfg%dim, cfg%norm_eps, n)
    a_v = g%output%n_out; a_c = cfg%final_softcap
    do c0 = 1, n, nmax
      nc = min(nmax, n - c0 + 1)
      call g_matmul(g%output, gpu_column(g%xb, cfg%dim, c0), nll_l, nc)
      a_l = nll_l; a_t = nll_tg + 4_c_int64_t * (c0 - 1); a_o = nll_o + 4_c_int64_t * (c0 - 1)
      call launch(k_nll, nc, 256, [c_loc(a_l), c_loc(a_v), c_loc(a_t), c_loc(a_c), c_loc(a_o)])
    end do
    call gpu_download_vec(nll(1:n), nll_o)
  end subroutine gpu_seq_nll

end module fortinfer_cuda
