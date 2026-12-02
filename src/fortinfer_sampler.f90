!> Token sampling: greedy, temperature, top-k and nucleus (top-p), driven by a
!> deterministic xorshift64 generator so runs are reproducible per seed.
module fortinfer_sampler
  use fortinfer_types
  use fortinfer_math, only: softmax, argmax
  implicit none
  private

  type, public :: sampler_t
    real(sp)     :: temperature = 0.8_sp   !< <= 0 means greedy
    real(sp)     :: top_p = 0.9_sp         !< >= 1 disables nucleus filtering
    integer      :: top_k = 40             !< <= 0 disables top-k
    integer(i64) :: state = 88172645463325252_i64
  end type sampler_t

  public :: sampler_seed, random_f32, sample, sort_desc

contains

  subroutine sampler_seed(s, seed)
    type(sampler_t), intent(inout) :: s
    integer(i64),    intent(in)    :: seed
    s%state = seed
    if (s%state == 0) s%state = 88172645463325252_i64
  end subroutine sampler_seed

  !> Uniform [0,1) from xorshift64 (shift/xor only: no signed overflow).
  real(sp) function random_f32(s)
    type(sampler_t), intent(inout) :: s
    integer(i64) :: x
    x = s%state
    x = ieor(x, ishft(x, 13))
    x = ieor(x, ishft(x, -7))
    x = ieor(x, ishft(x, 17))
    s%state = x
    random_f32 = real(ishft(x, -40), sp) / 16777216.0_sp
  end function random_f32

  !> Heap sort of idx so that p(idx) is non-increasing.
  pure subroutine sort_desc(p, idx)
    real(sp), intent(in)    :: p(:)
    integer,  intent(inout) :: idx(:)
    integer :: n, i, t

    n = size(idx)
    do i = n / 2, 1, -1
      call sift(idx, i, n)
    end do
    do i = n, 2, -1
      t = idx(1); idx(1) = idx(i); idx(i) = t
      call sift(idx, 1, i - 1)
    end do

  contains

    pure subroutine sift(ix, start, last)   ! min-heap on p -> descending output
      integer, intent(inout) :: ix(:)
      integer, intent(in)    :: start, last
      integer :: root, child, tmp
      root = start
      do
        child = 2 * root
        if (child > last) exit
        if (child < last) then
          if (p(ix(child + 1)) < p(ix(child))) child = child + 1
        end if
        if (p(ix(child)) < p(ix(root))) then
          tmp = ix(root); ix(root) = ix(child); ix(child) = tmp
          root = child
        else
          exit
        end if
      end do
    end subroutine sift

  end subroutine sort_desc

  !> Draw the next 0-based token id.  `logits` is overwritten (probabilities).
  integer function sample(s, logits) result(tok)
    type(sampler_t), intent(inout) :: s
    real(sp),        intent(inout) :: logits(:)
    integer, allocatable :: idx(:)
    integer  :: n, m, i, k
    real(sp) :: cutoff, cum, r, total

    n = size(logits)
    if (s%temperature <= 0.0_sp) then
      tok = argmax(logits) - 1
      return
    end if
    logits = logits / s%temperature
    call softmax(logits)

    ! Candidates that could possibly fall inside the nucleus (llama2.c trick):
    ! anything below (1 - top_p)/(n - 1) can never be needed.
    cutoff = 0.0_sp
    if (s%top_p > 0.0_sp .and. s%top_p < 1.0_sp .and. n > 1) &
      cutoff = (1.0_sp - s%top_p) / real(n - 1, sp)
    m = count(logits >= cutoff)
    allocate(idx(m))
    m = 0
    do i = 1, n
      if (logits(i) >= cutoff) then
        m = m + 1
        idx(m) = i
      end if
    end do
    call sort_desc(logits, idx)

    k = m
    if (s%top_k > 0) k = min(k, s%top_k)
    if (s%top_p > 0.0_sp .and. s%top_p < 1.0_sp) then
      cum = 0.0_sp
      do i = 1, k
        cum = cum + logits(idx(i))
        if (cum > s%top_p) then
          k = i
          exit
        end if
      end do
    end if

    total = sum(logits(idx(1:k)))
    r = random_f32(s) * total
    cum = 0.0_sp
    tok = idx(k) - 1
    do i = 1, k
      cum = cum + logits(idx(i))
      if (r < cum) then
        tok = idx(i) - 1
        exit
      end if
    end do
  end function sample

end module fortinfer_sampler
