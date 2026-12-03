!> Low-rank adapters (LoRA) on the attention q and v projections, and the
!> counter-based Gaussian noise used by forward-only (zeroth-order) training.
!>
!>   q += scale * Bq^T (Aq^T h),   v += scale * Bv^T (Av^T h),   scale = alpha / r
!>
!> A(dim, r) and B(r, out) of every layer live in one flat vector `theta`, so a
!> training step is a few axpy's over theta.  The noise z(seed, i) is a pure
!> function of (seed, index): it is never stored, any element can be
!> regenerated in any order (and on any number of threads) bit-identically.
!> That is what lets an adapter be saved as its replay log -- the init seed
!> plus one (seed, coefficient) pair per step -- instead of its weights.
module fortinfer_lora
  use fortinfer_types
  implicit none
  private

  type, public :: lora_t
    integer  :: r = 0, n_layers = 0, dim = 0, q_dim = 0, kv_dim = 0
    real(sp) :: alpha = 0, scale = 0
    integer(i64) :: per_layer = 0                 !< parameters per layer (Aq, Bq, Av, Bv)
    !> train only B (A stays at its random init, as in LoRA-FA): with B = 0 at
    !> the start, directions in A carry no gradient and would only add noise
    logical :: train_a = .false.
    real(sp), allocatable :: theta(:)
    ! replay log: theta = init(init_seed, init_std); theta += coef(k) * z(seed(k)) for every k
    integer(i64) :: init_seed = 0
    real(sp)     :: init_std = 0
    integer      :: n_log = 0
    integer(i64), allocatable :: log_seed(:)
    real(dp),     allocatable :: log_coef(:)
  end type lora_t

  !> The adapter applied by the forward passes while lora_on is set.
  type(lora_t), target, public :: lora
  logical, public :: lora_on = .false.

  public :: lora_init, lora_noise, lora_axpy_noise, lora_axpy_noise_v, lora_log_step, lora_add, lora_add_vec, &
            lora_view, lora_save, lora_load, lora_replay

contains

  ! ------------------------------------------------------------- noise ----

  !> 32-bit integer hash (xorshift-multiply; both multipliers < 2^31 so the
  !> products of 32-bit values never overflow a signed 64-bit integer).
  pure elemental integer(i64) function h32(x0)
    integer(i64), intent(in) :: x0
    integer(i64), parameter :: m32 = 4294967295_i64
    integer(i64) :: x
    x = iand(x0, m32)
    x = ieor(x, shiftr(x, 16))
    x = iand(x * 2146121005_i64, m32)
    x = ieor(x, shiftr(x, 15))
    x = iand(x * 1540483477_i64, m32)
    x = ieor(x, shiftr(x, 16))
    h32 = x
  end function h32

  !> Standard normal sample number i of stream `seed` (Box-Muller).
  pure elemental real(sp) function lora_noise(seed, i)
    integer(i64), intent(in) :: seed, i
    integer(i64) :: k
    real(dp) :: u1, u2
    real(dp), parameter :: two_pi = 6.283185307179586_dp, inv32 = 1.0_dp / 4294967296.0_dp
    k = h32(ieor(h32(seed), h32(seed / 4294967296_i64 + 40503_i64)))
    k = h32(ieor(k, iand(i, 4294967295_i64)))
    u1 = (real(h32(ieor(k, 1759714724_i64)), dp) + 0.5_dp) * inv32
    u2 = (real(h32(ieor(k, 668265261_i64)),  dp) + 0.5_dp) * inv32
    lora_noise = real(sqrt(-2.0_dp * log(u1)) * cos(two_pi * u2), sp)
  end function lora_noise

  !> theta += coef * z(seed)
  subroutine lora_axpy_noise(a, coef, seed)
    type(lora_t), intent(inout) :: a
    real(dp),     intent(in)    :: coef
    integer(i64), intent(in)    :: seed
    integer(i64) :: i
    !$omp parallel do default(shared) private(i) schedule(static)
    do i = 1, size(a%theta, kind=i64)
      if (trained(a, i)) a%theta(i) = a%theta(i) + real(coef * lora_noise(seed, i), sp)
    end do
    !$omp end parallel do
  end subroutine lora_axpy_noise

  !> Element i of theta is a trained parameter (always B; A only with train_a).
  pure logical function trained(a, i)
    type(lora_t), intent(in) :: a
    integer(i64), intent(in) :: i
    integer(i64) :: o, na, nbq
    if (a%train_a) then
      trained = .true.
      return
    end if
    na = int(a%dim, i64) * a%r
    nbq = int(a%r, i64) * a%q_dim
    o = mod(i - 1, a%per_layer)                  ! 0-based offset in the layer block
    trained = (o >= na .and. o < na + nbq) .or. o >= 2 * na + nbq
  end function trained

  !> v += coef * z(seed) for any vector of the adapter's size (momentum buffer)
  subroutine lora_axpy_noise_v(a, v, coef, seed)
    type(lora_t), intent(in)    :: a
    real(sp),     intent(inout) :: v(:)
    real(dp),     intent(in)    :: coef
    integer(i64), intent(in)    :: seed
    integer(i64) :: i
    !$omp parallel do default(shared) private(i) schedule(static)
    do i = 1, size(v, kind=i64)
      if (trained(a, i)) v(i) = v(i) + real(coef * lora_noise(seed, i), sp)
    end do
    !$omp end parallel do
  end subroutine lora_axpy_noise_v

  !> Apply and record one update theta += coef * z(seed).
  subroutine lora_log_step(a, seed, coef)
    type(lora_t), intent(inout) :: a
    integer(i64), intent(in)    :: seed
    real(dp),     intent(in)    :: coef
    integer(i64), allocatable :: s2(:)
    real(dp),     allocatable :: c2(:)
    call lora_axpy_noise(a, coef, seed)
    if (.not. allocated(a%log_seed)) allocate(a%log_seed(256), a%log_coef(256))
    if (a%n_log == size(a%log_seed)) then
      allocate(s2(2 * a%n_log), c2(2 * a%n_log))
      s2(1:a%n_log) = a%log_seed; c2(1:a%n_log) = a%log_coef
      call move_alloc(s2, a%log_seed); call move_alloc(c2, a%log_coef)
    end if
    a%n_log = a%n_log + 1
    a%log_seed(a%n_log) = seed
    a%log_coef(a%n_log) = coef
  end subroutine lora_log_step

  ! ------------------------------------------------------------ set-up ----

  !> Fresh adapter: A ~ N(0, init_std^2) (default 1/sqrt(dim)), B = 0, so the
  !> adapted model starts out identical to the base model.
  subroutine lora_init(a, cfg, r, alpha, seed, init_std, train_a)
    type(lora_t),         intent(out) :: a
    type(model_config_t), intent(in)  :: cfg
    integer,              intent(in)  :: r
    real(sp),             intent(in)  :: alpha
    integer(i64),         intent(in)  :: seed
    real(sp), intent(in), optional    :: init_std
    logical,  intent(in), optional    :: train_a
    integer :: l
    integer(i64) :: o, i, na
    a%r = r; a%alpha = alpha; a%scale = alpha / real(r, sp)
    a%n_layers = cfg%n_layers; a%dim = cfg%dim
    a%q_dim = cfg%head_dim * cfg%n_heads; a%kv_dim = cfg%head_dim * cfg%n_kv_heads
    a%per_layer = int(r, i64) * (2 * a%dim + a%q_dim + a%kv_dim)
    allocate(a%theta(a%per_layer * a%n_layers))
    a%theta = 0
    a%init_seed = seed
    a%init_std = 1.0_sp / sqrt(real(a%dim, sp))
    if (present(init_std)) a%init_std = init_std
    if (present(train_a)) a%train_a = train_a
    na = int(a%dim, i64) * r
    do l = 1, a%n_layers
      o = (l - 1) * a%per_layer
      do i = 1, na                                         ! Aq
        a%theta(o + i) = a%init_std * lora_noise(seed, o + i)
      end do
      o = o + na + int(r, i64) * a%q_dim
      do i = 1, na                                         ! Av
        a%theta(o + i) = a%init_std * lora_noise(seed, o + i)
      end do
    end do
    a%n_log = 0
  end subroutine lora_init

  !> Pointers to the A (dim, r) and B (r, n_out) blocks of layer l; which = 1
  !> for q, 2 for v.
  subroutine lora_view(a, l, which, pa, pb)
    type(lora_t), intent(in), target :: a
    integer, intent(in) :: l, which
    real(sp), pointer, intent(out) :: pa(:,:), pb(:,:)
    integer(i64) :: o, na, nbq
    na = int(a%dim, i64) * a%r
    nbq = int(a%r, i64) * a%q_dim
    o = (l - 1) * a%per_layer
    if (which == 1) then
      pa(1:a%dim, 1:a%r)   => a%theta(o + 1:o + na)
      pb(1:a%r, 1:a%q_dim) => a%theta(o + na + 1:o + na + nbq)
    else
      o = o + na + nbq
      pa(1:a%dim, 1:a%r)    => a%theta(o + 1:o + na)
      pb(1:a%r, 1:a%kv_dim) => a%theta(o + na + 1:o + na + int(a%r, i64) * a%kv_dim)
    end if
  end subroutine lora_view

  ! ----------------------------------------------------------- forward ----

  !> Y(:, t) += scale * B^T (A^T X(:, t)) for layer l (which: 1 = q, 2 = v).
  subroutine lora_add(l, which, x, y)
    integer,  intent(in)    :: l, which
    real(sp), intent(in)    :: x(:,:)
    real(sp), intent(inout) :: y(:,:)
    real(sp), pointer :: pa(:,:), pb(:,:)
    real(sp), allocatable :: u(:,:)
    if (.not. lora_on .or. l > lora%n_layers) return
    call lora_view(lora, l, which, pa, pb)
    u = matmul(transpose(pa), x) * lora%scale
    y = y + matmul(transpose(pb), u)
  end subroutine lora_add

  subroutine lora_add_vec(l, which, x, y)
    integer,  intent(in)    :: l, which
    real(sp), intent(in)    :: x(:)
    real(sp), intent(inout) :: y(:)
    real(sp), pointer :: pa(:,:), pb(:,:)
    real(sp) :: u(lora%r)
    if (.not. lora_on .or. l > lora%n_layers) return
    call lora_view(lora, l, which, pa, pb)
    u = matmul(x, pa) * lora%scale
    y = y + matmul(u, pb)
  end subroutine lora_add_vec

  ! ------------------------------------------------------------ file I/O --

  !> Save the adapter as its replay log (text, a few bytes per training step).
  subroutine lora_save(a, path, model_name, ok)
    type(lora_t),     intent(in)  :: a
    character(len=*), intent(in)  :: path, model_name
    logical,          intent(out) :: ok
    integer :: u, ios, k
    open (newunit=u, file=path, status='replace', action='write', iostat=ios)
    ok = ios == 0
    if (.not. ok) return
    write (u, '(a)') 'fortinfer-lora 1'
    write (u, '(a)') 'model ' // trim(model_name)
    write (u, '(a,5(1x,i0))') 'shape', a%n_layers, a%dim, a%q_dim, a%kv_dim, a%r
    write (u, '(a,1x,es24.16)') 'alpha', real(a%alpha, dp)
    write (u, '(a,1x,i0,1x,es24.16)') 'init', a%init_seed, real(a%init_std, dp)
    write (u, '(a,1x,i0)') 'train_a', merge(1, 0, a%train_a)
    write (u, '(a,1x,i0)') 'steps', a%n_log
    do k = 1, a%n_log
      write (u, '(i0,1x,es24.16)') a%log_seed(k), a%log_coef(k)
    end do
    close (u)
  end subroutine lora_save

  !> Load an adapter saved by lora_save and rebuild theta by replaying its log.
  subroutine lora_load(a, cfg, path, ok, msg)
    type(lora_t),         intent(out) :: a
    type(model_config_t), intent(in)  :: cfg
    character(len=*),     intent(in)  :: path
    logical,              intent(out) :: ok
    character(len=:), allocatable, intent(out) :: msg
    character(len=256) :: key
    integer :: u, ios, k, nl, dm, qd, kd, r, n, ta
    integer(i64) :: s0
    real(dp) :: alpha, std
    integer(i64), allocatable :: sd(:)
    real(dp),     allocatable :: cf(:)
    ok = .false.; msg = ''
    open (newunit=u, file=path, status='old', action='read', iostat=ios)
    if (ios /= 0) then
      msg = 'cannot open adapter ' // path
      return
    end if
    read (u, '(a)', iostat=ios) key
    if (ios /= 0 .or. key(1:14) /= 'fortinfer-lora') then
      msg = 'not a FortInfer adapter: ' // path
      close (u); return
    end if
    read (u, '(a)', iostat=ios) key                          ! model name (informational)
    read (u, *, iostat=ios) key, nl, dm, qd, kd, r
    if (ios == 0) read (u, *, iostat=ios) key, alpha
    if (ios == 0) read (u, *, iostat=ios) key, s0, std
    if (ios == 0) read (u, *, iostat=ios) key, ta
    if (ios == 0) read (u, *, iostat=ios) key, n
    if (ios /= 0) then
      msg = 'malformed adapter header: ' // path
      close (u); return
    end if
    if (nl /= cfg%n_layers .or. dm /= cfg%dim .or. qd /= cfg%head_dim * cfg%n_heads .or. &
        kd /= cfg%head_dim * cfg%n_kv_heads) then
      msg = 'adapter shape does not match this model: ' // path
      close (u); return
    end if
    allocate(sd(n), cf(n))
    do k = 1, n
      read (u, *, iostat=ios) sd(k), cf(k)
      if (ios /= 0) then
        msg = 'truncated adapter: ' // path
        close (u); return
      end if
    end do
    close (u)
    call lora_init(a, cfg, r, real(alpha, sp), s0, real(std, sp), ta == 1)
    call lora_replay(a, sd, cf)
    ok = .true.
  end subroutine lora_load

  !> theta += sum_k coef(k) z(seed(k)), one pass over theta for all steps.
  subroutine lora_replay(a, seed, coef)
    type(lora_t), intent(inout) :: a
    integer(i64), intent(in)    :: seed(:)
    real(dp),     intent(in)    :: coef(:)
    integer(i64) :: i
    integer :: k
    real(dp) :: acc
    !$omp parallel do default(shared) private(i, k, acc) schedule(static)
    do i = 1, size(a%theta, kind=i64)
      if (.not. trained(a, i)) cycle
      acc = a%theta(i)
      do k = 1, size(seed)
        acc = acc + coef(k) * lora_noise(seed(k), i)
      end do
      a%theta(i) = real(acc, sp)
    end do
    !$omp end parallel do
    if (allocated(a%log_seed)) deallocate(a%log_seed, a%log_coef)
    a%log_seed = seed; a%log_coef = coef; a%n_log = size(seed)
  end subroutine lora_replay

end module fortinfer_lora
