!> GGUF (v2/v3) reader.  The metadata/tensor-info header is pulled into a byte
!> buffer and decoded in memory; tensor payloads are then streamed straight from
!> the file into their final arrays.  GGML stores ne[0] as the contiguous axis,
!> which maps 1:1 onto Fortran's first (column-major) dimension.
module fortinfer_loader
  use fortinfer_types
  use fortinfer_math, only: u8, dequant_row, ggml_block_elems, ggml_block_bytes, &
                            ggml_type_supported, ggml_type_name
  implicit none
  private

  ! GGUF metadata value types
  integer, parameter :: gt_u8 = 0, gt_i8 = 1, gt_u16 = 2, gt_i16 = 3, gt_u32 = 4, &
                        gt_i32 = 5, gt_f32 = 6, gt_bool = 7, gt_str = 8, gt_arr = 9, &
                        gt_u64 = 10, gt_i64 = 11, gt_f64 = 12
  integer(i32), parameter :: gguf_magic = 1179993927_i32   ! "GGUF" little-endian

  type :: gguf_kv_t
    character(len=:), allocatable :: key
    integer      :: vtype = -1
    integer(i64) :: ival  = 0
    real(dp)     :: rval  = 0
    character(len=:), allocatable :: sval
    integer      :: arr_type = -1
    integer(i64) :: arr_len  = 0
    integer(i64) :: arr_pos  = 0   !< header-buffer offset of first element
  end type gguf_kv_t

  type :: gguf_tensor_t
    character(len=:), allocatable :: name
    integer      :: n_dims = 0, gtype = -1
    integer(i64) :: ne(4)  = 1
    integer(i64) :: offset = 0
  end type gguf_tensor_t

  type, public :: gguf_file_t
    integer      :: unit = -1
    integer      :: version = 0
    integer(i64) :: file_size = 0
    integer(i64) :: pos = 1                  !< cursor into hdr (1-based)
    integer(i64) :: data_start = 0           !< file position of tensor data (1-based)
    integer(i8), allocatable :: hdr(:)
    type(gguf_kv_t),     allocatable :: kv(:)
    type(gguf_tensor_t), allocatable :: tensors(:)
    character(len=:),    allocatable :: errmsg
  end type gguf_file_t

  public :: gguf_open, gguf_close, gguf_ok
  public :: gguf_has, gguf_get_int, gguf_get_real, gguf_get_str, gguf_get_bool
  public :: gguf_array_len, gguf_get_str_array, gguf_get_real_array, gguf_get_int_array
  public :: gguf_has_tensor
  public :: load_model, itoa

contains

  ! ------------------------------------------------------------- helpers --

  pure function itoa(i) result(s)
    integer, intent(in) :: i
    character(len=:), allocatable :: s
    character(len=24) :: buf
    write (buf, '(i0)') i
    s = trim(buf)
  end function itoa

  logical function gguf_ok(g)
    type(gguf_file_t), intent(in) :: g
    gguf_ok = .not. allocated(g%errmsg)
  end function gguf_ok

  subroutine fail(g, msg)
    type(gguf_file_t), intent(inout) :: g
    character(len=*),  intent(in)    :: msg
    if (.not. allocated(g%errmsg)) g%errmsg = msg
  end subroutine fail

  !> Make sure hdr(pos : pos+n-1) is resident, growing the buffer if needed.
  subroutine need(g, n)
    type(gguf_file_t), intent(inout) :: g
    integer(i64),      intent(in)    :: n
    integer(i64) :: want, newlen
    integer :: ios

    want = g%pos + n - 1
    if (want <= size(g%hdr, kind=i64)) return
    if (want > g%file_size) then
      call fail(g, 'GGUF: unexpected end of file while parsing header')
      return
    end if
    newlen = min(g%file_size, max(2_i64 * size(g%hdr, kind=i64), want + 1048576_i64))
    deallocate(g%hdr)
    allocate(g%hdr(newlen))
    read (g%unit, pos=1, iostat=ios) g%hdr
    if (ios /= 0) call fail(g, 'GGUF: read error while parsing header')
  end subroutine need

  integer(i64) function rd_int(g, nbytes, signed) result(v)
    type(gguf_file_t), intent(inout) :: g
    integer,           intent(in)    :: nbytes
    logical,           intent(in)    :: signed
    integer(i64) :: p
    v = 0
    call need(g, int(nbytes, i64))
    if (.not. gguf_ok(g)) return
    p = g%pos
    select case (nbytes)
    case (1)
      if (signed) then
        v = int(g%hdr(p), i64)
      else
        v = int(u8(g%hdr(p)), i64)
      end if
    case (2)
      v = int(transfer(g%hdr(p:p + 1), 0_i16), i64)
      if (.not. signed) v = iand(v, 65535_i64)
    case (4)
      v = int(transfer(g%hdr(p:p + 3), 0_i32), i64)
      if (.not. signed) v = iand(v, 4294967295_i64)
    case (8)
      v = transfer(g%hdr(p:p + 7), 0_i64)
    end select
    g%pos = g%pos + nbytes
  end function rd_int

  real(dp) function rd_real(g, nbytes) result(v)
    type(gguf_file_t), intent(inout) :: g
    integer,           intent(in)    :: nbytes
    v = 0
    call need(g, int(nbytes, i64))
    if (.not. gguf_ok(g)) return
    if (nbytes == 4) then
      v = real(transfer(g%hdr(g%pos:g%pos + 3), 0.0_sp), dp)
    else
      v = transfer(g%hdr(g%pos:g%pos + 7), 0.0_dp)
    end if
    g%pos = g%pos + nbytes
  end function rd_real

  function rd_str(g) result(s)
    type(gguf_file_t), intent(inout) :: g
    character(len=:), allocatable :: s
    integer(i64) :: n
    n = rd_int(g, 8, .true.)
    if (n < 0) call fail(g, 'GGUF: negative string length')
    if (.not. gguf_ok(g)) then
      s = ''
      return
    end if
    call need(g, n)
    if (.not. gguf_ok(g)) then
      s = ''
      return
    end if
    allocate(character(len=n) :: s)
    if (n > 0) s = transfer(g%hdr(g%pos:g%pos + n - 1), s)
    g%pos = g%pos + n
  end function rd_str

  pure integer function scalar_size(t)
    integer, intent(in) :: t
    select case (t)
    case (gt_u8, gt_i8, gt_bool); scalar_size = 1
    case (gt_u16, gt_i16);        scalar_size = 2
    case (gt_u32, gt_i32, gt_f32); scalar_size = 4
    case (gt_u64, gt_i64, gt_f64); scalar_size = 8
    case default;                 scalar_size = 0
    end select
  end function scalar_size

  !> Read a scalar metadata value of type t into kv.
  subroutine rd_value(g, t, kv)
    type(gguf_file_t), intent(inout) :: g
    integer,           intent(in)    :: t
    type(gguf_kv_t),   intent(inout) :: kv
    integer(i64) :: k, n
    select case (t)
    case (gt_u8, gt_u16, gt_u32, gt_bool)
      kv%ival = rd_int(g, scalar_size(t), .false.)
    case (gt_i8, gt_i16, gt_i32, gt_u64, gt_i64)
      kv%ival = rd_int(g, scalar_size(t), .true.)
    case (gt_f32, gt_f64)
      kv%rval = rd_real(g, scalar_size(t))
      kv%ival = int(kv%rval, i64)
    case (gt_str)
      kv%sval = rd_str(g)
    case (gt_arr)
      kv%arr_type = int(rd_int(g, 4, .false.))
      kv%arr_len  = rd_int(g, 8, .true.)
      kv%arr_pos  = g%pos
      if (kv%arr_type == gt_str) then
        do k = 1, kv%arr_len
          n = rd_int(g, 8, .true.)
          if (.not. gguf_ok(g)) return
          call need(g, n)
          g%pos = g%pos + n
        end do
      else if (scalar_size(kv%arr_type) > 0) then
        call need(g, kv%arr_len * scalar_size(kv%arr_type))
        g%pos = g%pos + kv%arr_len * scalar_size(kv%arr_type)
      else
        call fail(g, 'GGUF: nested or unknown array type in key ' // kv%key)
      end if
    case default
      call fail(g, 'GGUF: unknown metadata type ' // itoa(t))
    end select
  end subroutine rd_value

  ! ------------------------------------------------------------ open/close --

  !> Open a GGUF file and parse metadata + tensor infos.  Check gguf_ok(g).
  subroutine gguf_open(g, path)
    type(gguf_file_t), intent(out) :: g
    character(len=*),  intent(in)  :: path
    integer      :: ios, i, j
    integer(i64) :: n_tensors, n_kv, align
    logical      :: exists

    inquire (file=path, exist=exists, size=g%file_size)
    if (.not. exists) then
      call fail(g, 'cannot find model file: ' // path)
      return
    end if
    open (newunit=g%unit, file=path, access='stream', form='unformatted', &
          action='read', status='old', iostat=ios)
    if (ios /= 0) then
      call fail(g, 'cannot open model file: ' // path)
      return
    end if
    allocate(g%hdr(min(g%file_size, 16777216_i64)))
    read (g%unit, pos=1, iostat=ios) g%hdr
    if (ios /= 0) then
      call fail(g, 'cannot read model file: ' // path)
      return
    end if

    g%pos = 1
    if (int(rd_int(g, 4, .true.), i32) /= gguf_magic) then
      call fail(g, 'not a GGUF file (bad magic): ' // path)
      return
    end if
    g%version = int(rd_int(g, 4, .false.))
    if (g%version < 2 .or. g%version > 3) then
      call fail(g, 'unsupported GGUF version ' // itoa(g%version))
      return
    end if
    n_tensors = rd_int(g, 8, .true.)
    n_kv      = rd_int(g, 8, .true.)

    allocate(g%kv(n_kv))
    do i = 1, int(n_kv)
      g%kv(i)%key   = rd_str(g)
      g%kv(i)%vtype = int(rd_int(g, 4, .false.))
      call rd_value(g, g%kv(i)%vtype, g%kv(i))
      if (.not. gguf_ok(g)) return
    end do

    allocate(g%tensors(n_tensors))
    do i = 1, int(n_tensors)
      g%tensors(i)%name   = rd_str(g)
      g%tensors(i)%n_dims = int(rd_int(g, 4, .false.))
      if (g%tensors(i)%n_dims > 4) then
        call fail(g, 'GGUF: tensor with more than 4 dims: ' // g%tensors(i)%name)
        return
      end if
      do j = 1, g%tensors(i)%n_dims
        g%tensors(i)%ne(j) = rd_int(g, 8, .true.)
      end do
      g%tensors(i)%gtype  = int(rd_int(g, 4, .false.))
      g%tensors(i)%offset = rd_int(g, 8, .true.)
      if (.not. gguf_ok(g)) return
    end do

    align = gguf_get_int(g, 'general.alignment', 32)
    g%data_start = ((g%pos - 1 + align - 1) / align) * align + 1
  end subroutine gguf_open

  !> Close the file and release the header buffer.
  subroutine gguf_close(g)
    type(gguf_file_t), intent(inout) :: g
    logical :: opened
    if (g%unit /= -1) then
      inquire (unit=g%unit, opened=opened)
      if (opened) close (g%unit)
    end if
    g%unit = -1
    if (allocated(g%hdr)) deallocate(g%hdr)
  end subroutine gguf_close

  ! ------------------------------------------------------ metadata access --

  integer function find_kv(g, key)
    type(gguf_file_t), intent(in) :: g
    character(len=*),  intent(in) :: key
    integer :: i
    find_kv = 0
    if (.not. allocated(g%kv)) return
    do i = 1, size(g%kv)
      if (len(g%kv(i)%key) == len(key)) then
        if (g%kv(i)%key == key) then
          find_kv = i
          return
        end if
      end if
    end do
  end function find_kv

  logical function gguf_has(g, key)
    type(gguf_file_t), intent(in) :: g
    character(len=*),  intent(in) :: key
    gguf_has = find_kv(g, key) > 0
  end function gguf_has

  integer(i64) function gguf_get_int(g, key, default) result(v)
    type(gguf_file_t), intent(in) :: g
    character(len=*),  intent(in) :: key
    integer,           intent(in) :: default
    integer :: i
    i = find_kv(g, key)
    v = default
    if (i > 0) then
      if (g%kv(i)%vtype /= gt_str .and. g%kv(i)%vtype /= gt_arr) v = g%kv(i)%ival
    end if
  end function gguf_get_int

  real(dp) function gguf_get_real(g, key, default) result(v)
    type(gguf_file_t), intent(in) :: g
    character(len=*),  intent(in) :: key
    real(dp),          intent(in) :: default
    integer :: i
    i = find_kv(g, key)
    v = default
    if (i > 0) then
      select case (g%kv(i)%vtype)
      case (gt_f32, gt_f64); v = g%kv(i)%rval
      case (gt_str, gt_arr)
      case default;          v = real(g%kv(i)%ival, dp)
      end select
    end if
  end function gguf_get_real

  logical function gguf_get_bool(g, key, default) result(v)
    type(gguf_file_t), intent(in) :: g
    character(len=*),  intent(in) :: key
    logical,           intent(in) :: default
    integer :: i
    i = find_kv(g, key)
    v = default
    if (i > 0) v = g%kv(i)%ival /= 0
  end function gguf_get_bool

  function gguf_get_str(g, key, default) result(v)
    type(gguf_file_t), intent(in) :: g
    character(len=*),  intent(in) :: key, default
    character(len=:), allocatable :: v
    integer :: i
    i = find_kv(g, key)
    v = default
    if (i > 0) then
      if (g%kv(i)%vtype == gt_str) v = g%kv(i)%sval
    end if
  end function gguf_get_str

  !> Number of elements of an array-valued key (0 when missing / not array).
  integer function gguf_array_len(g, key)
    type(gguf_file_t), intent(in) :: g
    character(len=*),  intent(in) :: key
    integer :: i
    gguf_array_len = 0
    i = find_kv(g, key)
    if (i > 0) then
      if (g%kv(i)%vtype == gt_arr) gguf_array_len = int(g%kv(i)%arr_len)
    end if
  end function gguf_array_len

  !> Concatenate a string array into buf, with off(k):off(k+1)-1 spanning item k.
  subroutine gguf_get_str_array(g, key, buf, off, ok)
    type(gguf_file_t), intent(in) :: g
    character(len=*),  intent(in) :: key
    character(len=:),  allocatable, intent(out) :: buf
    integer(i64),      allocatable, intent(out) :: off(:)
    logical,           intent(out) :: ok
    integer      :: i, k
    integer(i64) :: p, n, total, nitems

    ok = .false.
    i = find_kv(g, key)
    if (i == 0) return
    if (g%kv(i)%vtype /= gt_arr .or. g%kv(i)%arr_type /= gt_str) return
    nitems = g%kv(i)%arr_len
    allocate(off(nitems + 1))
    ! pass 1: lengths
    p = g%kv(i)%arr_pos; total = 0
    do k = 1, int(nitems)
      n = transfer(g%hdr(p:p + 7), 0_i64)
      off(k) = total + 1
      total = total + n
      p = p + 8 + n
    end do
    off(nitems + 1) = total + 1
    allocate(character(len=total) :: buf)
    ! pass 2: bytes
    p = g%kv(i)%arr_pos
    do k = 1, int(nitems)
      n = transfer(g%hdr(p:p + 7), 0_i64)
      if (n > 0) buf(off(k):off(k + 1) - 1) = transfer(g%hdr(p + 8:p + 7 + n), buf(off(k):off(k + 1) - 1))
      p = p + 8 + n
    end do
    ok = .true.
  end subroutine gguf_get_str_array

  subroutine gguf_get_real_array(g, key, arr, ok)
    type(gguf_file_t), intent(in) :: g
    character(len=*),  intent(in) :: key
    real(sp), allocatable, intent(out) :: arr(:)
    logical,           intent(out) :: ok
    integer      :: i
    integer(i64) :: p, n
    ok = .false.
    i = find_kv(g, key)
    if (i == 0) return
    if (g%kv(i)%vtype /= gt_arr .or. g%kv(i)%arr_type /= gt_f32) return
    n = g%kv(i)%arr_len; p = g%kv(i)%arr_pos
    allocate(arr(n))
    if (n > 0) arr = transfer(g%hdr(p:p + 4 * n - 1), arr)
    ok = .true.
  end subroutine gguf_get_real_array

  subroutine gguf_get_int_array(g, key, arr, ok)
    type(gguf_file_t), intent(in) :: g
    character(len=*),  intent(in) :: key
    integer, allocatable, intent(out) :: arr(:)
    logical,           intent(out) :: ok
    integer      :: i
    integer(i64) :: p, n
    ok = .false.
    i = find_kv(g, key)
    if (i == 0) return
    if (g%kv(i)%vtype /= gt_arr) return
    if (g%kv(i)%arr_type /= gt_i32 .and. g%kv(i)%arr_type /= gt_u32) return
    n = g%kv(i)%arr_len; p = g%kv(i)%arr_pos
    allocate(arr(n))
    if (n > 0) arr = transfer(g%hdr(p:p + 4 * n - 1), 0_i32, int(n))
    ok = .true.
  end subroutine gguf_get_int_array

  ! ---------------------------------------------------------- tensors ------

  integer function find_tensor(g, name)
    type(gguf_file_t), intent(in) :: g
    character(len=*),  intent(in) :: name
    integer :: i
    find_tensor = 0
    do i = 1, size(g%tensors)
      if (len(g%tensors(i)%name) == len(name)) then
        if (g%tensors(i)%name == name) then
          find_tensor = i
          return
        end if
      end if
    end do
  end function find_tensor

  logical function gguf_has_tensor(g, name)
    type(gguf_file_t), intent(in) :: g
    character(len=*),  intent(in) :: name
    gguf_has_tensor = find_tensor(g, name) > 0
  end function gguf_has_tensor

  !> Load a 2-D weight of GGML shape ne = [n_in, n_out] into a qmatrix, or a
  !> stacked 3-D MoE weight [n_in, n_out, n_exp] as n_out * n_exp rows.
  subroutine load_qmatrix(g, name, n_in, n_out, m, n_exp)
    type(gguf_file_t), intent(inout) :: g
    character(len=*),  intent(in)    :: name
    integer,           intent(in)    :: n_in, n_out
    type(qmatrix_t),   intent(out)   :: m
    integer, intent(in), optional    :: n_exp
    integer      :: it, ios, bs, ne3, n_rows
    integer(i64) :: fpos

    ne3 = 1
    if (present(n_exp)) ne3 = n_exp
    n_rows = n_out * ne3
    if (.not. gguf_ok(g)) return
    it = find_tensor(g, name)
    if (it == 0) then
      call fail(g, 'missing tensor: ' // name)
      return
    end if
    associate (t => g%tensors(it))
      if (t%ne(1) /= n_in .or. t%ne(2) /= n_out .or. t%ne(3) /= ne3 .or. t%ne(4) /= 1) then
        call fail(g, 'shape mismatch for ' // name // ': expected [' // itoa(n_in) // ',' // &
                  itoa(n_out) // ',' // itoa(ne3) // '] got [' // itoa(int(t%ne(1))) // ',' // &
                  itoa(int(t%ne(2))) // ',' // itoa(int(t%ne(3))) // ']')
        return
      end if
      if (.not. ggml_type_supported(t%gtype)) then
        call fail(g, 'unsupported tensor type ' // ggml_type_name(t%gtype) // ' for ' // name)
        return
      end if
      bs = ggml_block_elems(t%gtype)
      if (mod(n_in, bs) /= 0) then
        call fail(g, 'row length not a multiple of block size for ' // name)
        return
      end if
      m%gtype = t%gtype; m%n_in = n_in; m%n_out = n_rows
      m%row_bytes = int(n_in / bs, i64) * ggml_block_bytes(t%gtype)
      fpos = g%data_start + t%offset
      if (t%gtype == ggml_f32) then
        allocate(m%f(n_in, n_rows))
        read (g%unit, pos=fpos, iostat=ios) m%f
      else
        allocate(m%q(m%row_bytes, n_rows))
        read (g%unit, pos=fpos, iostat=ios) m%q
      end if
      if (ios /= 0) call fail(g, 'read error for tensor ' // name)
    end associate
  end subroutine load_qmatrix

  !> Load a 1-D tensor of length n, dequantized to f32.
  subroutine load_vector(g, name, n, v)
    type(gguf_file_t), intent(inout) :: g
    character(len=*),  intent(in)    :: name
    integer,           intent(in)    :: n
    real(sp), allocatable, intent(out) :: v(:)
    type(qmatrix_t) :: m
    integer :: it

    if (.not. gguf_ok(g)) return
    it = find_tensor(g, name)
    if (it == 0) then
      call fail(g, 'missing tensor: ' // name)
      return
    end if
    if (g%tensors(it)%ne(1) /= n .or. g%tensors(it)%ne(2) /= 1) then
      call fail(g, 'shape mismatch for ' // name)
      return
    end if
    call load_qmatrix(g, name, n, 1, m)
    if (.not. gguf_ok(g)) return
    allocate(v(n))
    if (m%gtype == ggml_f32) then
      v = m%f(:, 1)
    else
      call dequant_row(m%q(:, 1), m%gtype, n, v)
    end if
  end subroutine load_vector

  ! -------------------------------------------------------------- model ----

  !> Read hyper-parameters and all weights.  max_seq <= 0 means "use the
  !> training context length".
  subroutine load_model(g, cfg, w, max_seq)
    type(gguf_file_t),     intent(inout) :: g
    type(model_config_t),  intent(out)   :: cfg
    type(model_weights_t), intent(out)   :: w
    integer,               intent(in)    :: max_seq
    character(len=:), allocatable :: a, p
    integer :: l, q_dim, kv_dim, it

    if (.not. gguf_ok(g)) return
    cfg%arch = gguf_get_str(g, 'general.architecture', '')
    cfg%name = gguf_get_str(g, 'general.name', cfg%arch)
    a = cfg%arch
    select case (a)
    case ('llama')                       ! also Mixtral (llama + <arch>.expert_count)
      cfg%rope_type = rope_norm
      cfg%moe_norm_w = .true.
    case ('qwen2', 'qwen3', 'qwen2moe', 'olmoe')
      cfg%rope_type = rope_neox
    case ('qwen3moe')
      cfg%rope_type = rope_neox
      cfg%moe_norm_w = .true.
    case ('gemma', 'gemma2', 'gemma3')
      cfg%rope_type = rope_neox
      cfg%ffn_gelu  = .true.
    case default
      call fail(g, 'unsupported architecture "' // a // &
                '" (supported: llama/mixtral, qwen2, qwen3, qwen2moe, qwen3moe, olmoe, gemma, gemma2, gemma3)')
      return
    end select

    if (gguf_array_len(g, a // '.attention.head_count_kv') > 0) then
      call fail(g, 'per-layer head_count_kv arrays are not supported')
      return
    end if
    cfg%dim        = int(gguf_get_int(g, a // '.embedding_length', 0))
    cfg%hidden_dim = int(gguf_get_int(g, a // '.feed_forward_length', 0))
    cfg%n_layers   = int(gguf_get_int(g, a // '.block_count', 0))
    cfg%n_heads    = int(gguf_get_int(g, a // '.attention.head_count', 0))
    cfg%n_kv_heads = int(gguf_get_int(g, a // '.attention.head_count_kv', cfg%n_heads))
    cfg%ctx_train  = int(gguf_get_int(g, a // '.context_length', 2048))
    cfg%norm_eps   = real(gguf_get_real(g, a // '.attention.layer_norm_rms_epsilon', 1.0e-5_dp), sp)
    cfg%rope_theta = real(gguf_get_real(g, a // '.rope.freq_base', 10000.0_dp), sp)
    ! Mixture of experts (llama.cpp build_moe_ffn, softmax gating).  Which archs
    ! renormalise the top-k weights follows llama.cpp's graphs; a GGUF may
    ! override it with <arch>.expert_weights_norm.
    cfg%n_expert = int(gguf_get_int(g, a // '.expert_count', 0))
    if (cfg%n_expert > 0) then
      cfg%n_expert_used = int(gguf_get_int(g, a // '.expert_used_count', 0))
      cfg%ff_exp   = int(gguf_get_int(g, a // '.expert_feed_forward_length', cfg%hidden_dim))
      cfg%moe_norm_w = gguf_get_bool(g, a // '.expert_weights_norm', cfg%moe_norm_w)
      if (a == 'qwen2moe') &
        cfg%ff_shexp = int(gguf_get_int(g, a // '.expert_shared_feed_forward_length', cfg%hidden_dim))
      if (cfg%hidden_dim <= 0) cfg%hidden_dim = cfg%ff_exp
      if (cfg%n_expert_used <= 0 .or. cfg%n_expert_used > cfg%n_expert .or. cfg%ff_exp <= 0) then
        call fail(g, 'bad MoE hyper-parameters (expert_used_count / expert_feed_forward_length)')
        return
      end if
      if (gguf_get_int(g, a // '.expert_gating_func', 1) /= 1) then
        call fail(g, 'only softmax expert gating is supported')
        return
      end if
      if (abs(gguf_get_real(g, a // '.expert_weights_scale', 1.0_dp) - 1.0_dp) > 1.0e-6_dp .and. &
          gguf_get_real(g, a // '.expert_weights_scale', 1.0_dp) /= 0.0_dp) then
        call fail(g, 'expert_weights_scale is not supported')
        return
      end if
    else if (any(a == [character(len=8) :: 'qwen2moe', 'qwen3moe', 'olmoe'])) then
      call fail(g, a // ': missing ' // a // '.expert_count')
      return
    end if
    if (cfg%dim <= 0 .or. cfg%n_layers <= 0 .or. cfg%n_heads <= 0 .or. cfg%hidden_dim <= 0) then
      call fail(g, 'GGUF is missing core hyper-parameters for ' // a)
      return
    end if
    cfg%head_dim = int(gguf_get_int(g, a // '.attention.key_length', cfg%dim / cfg%n_heads))
    cfg%n_rot    = int(gguf_get_int(g, a // '.rope.dimension_count', cfg%head_dim))
    ! Gemma (llama.cpp's graphs): embeddings * sqrt(dim); the converter already
    ! stores the RMSNorm weights as (1 + w).  Gemma 2: every other layer has a
    ! sliding window, scores and logits are soft-capped.  Gemma 3: 5 of every 6
    ! layers have a sliding window, with RoPE base 10000 there.
    if (a(1:min(5, len(a))) == 'gemma') then
      cfg%embd_scale = sqrt(real(cfg%dim, sp))
      if (a /= 'gemma') cfg%swa_window = int(gguf_get_int(g, a // '.attention.sliding_window', 0))
      if (a == 'gemma2') then
        cfg%swa_pattern   = 2
        cfg%attn_softcap  = real(gguf_get_real(g, a // '.attn_logit_softcapping', 50.0_dp), sp)
        cfg%final_softcap = real(gguf_get_real(g, a // '.final_logit_softcapping', 30.0_dp), sp)
      else if (a == 'gemma3') then
        cfg%swa_pattern    = 6
        cfg%rope_theta_swa = real(gguf_get_real(g, a // '.rope.freq_base_swa', 10000.0_dp), sp)
      end if
      ! optional override (as llama.cpp); a per-layer array form is not supported
      if (cfg%swa_window > 0 .and. gguf_array_len(g, a // '.attention.sliding_window_pattern') > 0) then
        call fail(g, 'per-layer sliding_window_pattern arrays are not supported')
        return
      end if
      cfg%swa_pattern = int(gguf_get_int(g, a // '.attention.sliding_window_pattern', cfg%swa_pattern))
    end if
    if (mod(cfg%n_heads, cfg%n_kv_heads) /= 0) then
      call fail(g, 'n_heads must be a multiple of n_kv_heads')
      return
    end if

    it = find_tensor(g, 'token_embd.weight')
    if (it == 0) then
      call fail(g, 'missing tensor: token_embd.weight')
      return
    end if
    cfg%vocab_size = int(g%tensors(it)%ne(2))
    cfg%max_seq = cfg%ctx_train
    if (max_seq > 0) cfg%max_seq = min(max_seq, cfg%ctx_train)

    cfg%has_qkv_bias    = gguf_has_tensor(g, 'blk.0.attn_q.bias')
    cfg%has_qk_norm     = gguf_has_tensor(g, 'blk.0.attn_q_norm.weight')
    cfg%tied_embeddings = .not. gguf_has_tensor(g, 'output.weight')
    cfg%has_post_norm   = gguf_has_tensor(g, 'blk.0.post_attention_norm.weight')

    q_dim  = cfg%n_heads * cfg%head_dim
    kv_dim = cfg%n_kv_heads * cfg%head_dim
    if (cfg%has_qk_norm .and. q_dim /= cfg%head_dim) then
      it = find_tensor(g, 'blk.0.attn_q_norm.weight')
      cfg%qk_norm_full = g%tensors(it)%ne(1) == q_dim    ! OLMoE: one norm over all heads
    end if

    call load_qmatrix(g, 'token_embd.weight', cfg%dim, cfg%vocab_size, w%token_embd)
    call load_vector(g, 'output_norm.weight', cfg%dim, w%output_norm)
    if (gguf_has_tensor(g, 'rope_freqs.weight')) &        ! Llama 3.1+: per-frequency divisors
      call load_vector(g, 'rope_freqs.weight', cfg%n_rot / 2, w%rope_freqs)
    ! Linear RoPE scaling: angle = (pos / f) * freq = pos * freq / (divisor * f), so
    ! the factor folds into the per-frequency divisors and CPU/GPU kernels are unchanged.
    ! (legacy GGUFs: `<arch>.rope.scale_linear` without a scaling type)
    if (gguf_get_str(g, a // '.rope.scaling.type', 'linear') == 'linear') then
      cfg%rope_scale = real(gguf_get_real(g, a // '.rope.scaling.factor', &
                            gguf_get_real(g, a // '.rope.scale_linear', 1.0_dp)), sp)
      if (cfg%rope_scale <= 0.0_sp) cfg%rope_scale = 1.0_sp
      if (cfg%rope_scale /= 1.0_sp) then
        if (.not. allocated(w%rope_freqs)) then
          allocate(w%rope_freqs(cfg%n_rot / 2))
          w%rope_freqs = 1.0_sp
        end if
        w%rope_freqs = w%rope_freqs * cfg%rope_scale
      end if
    end if
    if (.not. cfg%tied_embeddings) &
      call load_qmatrix(g, 'output.weight', cfg%dim, cfg%vocab_size, w%output)

    allocate(w%layers(cfg%n_layers))
    do l = 1, cfg%n_layers
      p = 'blk.' // itoa(l - 1) // '.'
      associate (lw => w%layers(l))
        call load_vector (g, p // 'attn_norm.weight',   cfg%dim, lw%attn_norm)
        call load_qmatrix(g, p // 'attn_q.weight',      cfg%dim, q_dim,  lw%wq)
        call load_qmatrix(g, p // 'attn_k.weight',      cfg%dim, kv_dim, lw%wk)
        call load_qmatrix(g, p // 'attn_v.weight',      cfg%dim, kv_dim, lw%wv)
        call load_qmatrix(g, p // 'attn_output.weight', q_dim,   cfg%dim, lw%wo)
        if (cfg%has_qkv_bias) then
          call load_vector(g, p // 'attn_q.bias', q_dim,  lw%bq)
          call load_vector(g, p // 'attn_k.bias', kv_dim, lw%bk)
          call load_vector(g, p // 'attn_v.bias', kv_dim, lw%bv)
        end if
        if (cfg%qk_norm_full) then
          call load_vector(g, p // 'attn_q_norm.weight', q_dim,  lw%q_norm)
          call load_vector(g, p // 'attn_k_norm.weight', kv_dim, lw%k_norm)
        else if (cfg%has_qk_norm) then
          call load_vector(g, p // 'attn_q_norm.weight', cfg%head_dim, lw%q_norm)
          call load_vector(g, p // 'attn_k_norm.weight', cfg%head_dim, lw%k_norm)
        end if
        call load_vector (g, p // 'ffn_norm.weight', cfg%dim, lw%ffn_norm)
        if (cfg%has_post_norm) then
          call load_vector(g, p // 'post_attention_norm.weight', cfg%dim, lw%post_attn_norm)
          call load_vector(g, p // 'post_ffw_norm.weight',       cfg%dim, lw%post_ffn_norm)
        end if
        if (cfg%n_expert > 0) then
          call load_qmatrix(g, p // 'ffn_gate_inp.weight',  cfg%dim, cfg%n_expert, lw%w_gate_inp)
          call load_qmatrix(g, p // 'ffn_gate_exps.weight', cfg%dim, cfg%ff_exp, lw%w_gate_exps, cfg%n_expert)
          call load_qmatrix(g, p // 'ffn_up_exps.weight',   cfg%dim, cfg%ff_exp, lw%w_up_exps,   cfg%n_expert)
          call load_qmatrix(g, p // 'ffn_down_exps.weight', cfg%ff_exp, cfg%dim, lw%w_down_exps, cfg%n_expert)
          if (cfg%ff_shexp > 0) then
            call load_vector (g, p // 'ffn_gate_inp_shexp.weight', cfg%dim, lw%gate_inp_sh)
            call load_qmatrix(g, p // 'ffn_gate_shexp.weight', cfg%dim, cfg%ff_shexp, lw%w_gate_sh)
            call load_qmatrix(g, p // 'ffn_up_shexp.weight',   cfg%dim, cfg%ff_shexp, lw%w_up_sh)
            call load_qmatrix(g, p // 'ffn_down_shexp.weight', cfg%ff_shexp, cfg%dim, lw%w_down_sh)
          end if
        else
          call load_qmatrix(g, p // 'ffn_gate.weight', cfg%dim, cfg%hidden_dim, lw%w_gate)
          call load_qmatrix(g, p // 'ffn_up.weight',   cfg%dim, cfg%hidden_dim, lw%w_up)
          call load_qmatrix(g, p // 'ffn_down.weight', cfg%hidden_dim, cfg%dim, lw%w_down)
        end if
      end associate
      if (.not. gguf_ok(g)) return
    end do
  end subroutine load_model

end module fortinfer_loader
