!> Small OS helpers.  On Windows, GET_COMMAND_ARGUMENT goes through the ANSI
!> code page and destroys non-Latin text (Thai, CJK, ...), so arguments are
!> read as UTF-16 via the Win32 API and converted to UTF-8.  Elsewhere the
!> standard intrinsic already yields the raw (UTF-8) bytes.
module fortinfer_os
  use, intrinsic :: iso_c_binding
  implicit none
  private
  public :: os_argument, os_console_utf8, os_read_line

#ifdef _WIN32
  integer(c_int), parameter :: cp_utf8 = 65001

  interface
    function GetCommandLineW() bind(C, name='GetCommandLineW') result(p)
      import :: c_ptr
      type(c_ptr) :: p
    end function GetCommandLineW
    function CommandLineToArgvW(cmd, argc) bind(C, name='CommandLineToArgvW') result(argv)
      import :: c_ptr, c_int
      type(c_ptr), value :: cmd
      integer(c_int), intent(out) :: argc
      type(c_ptr) :: argv
    end function CommandLineToArgvW
    function WideCharToMultiByte(cp, flags, wstr, wlen, mbstr, mblen, defchar, used) &
        bind(C, name='WideCharToMultiByte') result(n)
      import :: c_ptr, c_int, c_char
      integer(c_int), value :: cp, flags, wlen, mblen
      type(c_ptr), value :: wstr, defchar, used
      character(kind=c_char), intent(out) :: mbstr(*)
      integer(c_int) :: n
    end function WideCharToMultiByte
    function SetConsoleOutputCP(cp) bind(C, name='SetConsoleOutputCP') result(ok)
      import :: c_int
      integer(c_int), value :: cp
      integer(c_int) :: ok
    end function SetConsoleOutputCP
    function LocalFree(p) bind(C, name='LocalFree') result(r)
      import :: c_ptr
      type(c_ptr), value :: p
      type(c_ptr) :: r
    end function LocalFree
    function GetStdHandle(which) bind(C, name='GetStdHandle') result(h)
      import :: c_ptr, c_int
      integer(c_int), value :: which
      type(c_ptr) :: h
    end function GetStdHandle
    function GetConsoleMode(h, mode) bind(C, name='GetConsoleMode') result(ok)
      import :: c_ptr, c_int
      type(c_ptr), value :: h
      integer(c_int), intent(out) :: mode
      integer(c_int) :: ok
    end function GetConsoleMode
    function ReadConsoleW(h, buf, nchars, nread, ctl) bind(C, name='ReadConsoleW') result(ok)
      import :: c_ptr, c_int
      type(c_ptr), value :: h, buf, ctl
      integer(c_int), value :: nchars
      integer(c_int), intent(out) :: nread
      integer(c_int) :: ok
    end function ReadConsoleW
  end interface
#endif

contains

  !> Make the Windows console render the UTF-8 bytes we write (Thai, CJK, ...);
  !> without this it uses the OEM code page and shows mojibake.  No-op elsewhere.
  subroutine os_console_utf8()
#ifdef _WIN32
    integer(c_int) :: ok
    ok = SetConsoleOutputCP(cp_utf8)
#endif
  end subroutine os_console_utf8

  !> Command-line argument k (1-based) as UTF-8.
  function os_argument(k) result(s)
    integer, intent(in) :: k
    character(len=:), allocatable :: s
#ifdef _WIN32
    type(c_ptr), pointer :: argv(:)
    type(c_ptr) :: pargv, dummy
    integer(c_int) :: argc, n
    character(kind=c_char), allocatable :: buf(:)
    integer :: i

    s = ''
    pargv = CommandLineToArgvW(GetCommandLineW(), argc)
    if (.not. c_associated(pargv)) then
      s = std_argument(k)
      return
    end if
    call c_f_pointer(pargv, argv, [argc])
    if (k < argc) then
      allocate(buf(1))
      n = WideCharToMultiByte(cp_utf8, 0_c_int, argv(k + 1), -1_c_int, buf, 0_c_int, c_null_ptr, c_null_ptr)
      deallocate(buf)
      allocate(buf(max(n, 1)))
      n = WideCharToMultiByte(cp_utf8, 0_c_int, argv(k + 1), -1_c_int, buf, n, c_null_ptr, c_null_ptr)
      deallocate(s)
      allocate(character(len=max(n - 1, 0)) :: s)
      do i = 1, n - 1
        s(i:i) = buf(i)
      end do
    end if
    dummy = LocalFree(pargv)
#else
    s = std_argument(k)
#endif
  end function os_argument

  !> One line from standard input as UTF-8, without the line terminator.
  !> eof is set at end of input (or Ctrl+Z / Ctrl+D on an empty line).
  !> On a Windows console the line is read as UTF-16 (ReadConsoleW) because
  !> byte reads through the console code page lose Thai/CJK text.
  subroutine os_read_line(line, eof)
    character(len=:), allocatable, intent(out) :: line
    logical, intent(out) :: eof
#ifdef _WIN32
    integer(c_int), parameter :: std_input = -10, chunk = 1024
    integer(c_int16_t), target :: wbuf(chunk)
    character(kind=c_char), allocatable :: mb(:)
    character(kind=c_char) :: one(1)
    type(c_ptr) :: h
    integer(c_int) :: mode, nread, n
    integer :: i
    logical :: done

    h = GetStdHandle(std_input)
    if (GetConsoleMode(h, mode) /= 0) then
      line = ''
      eof = .false.
      done = .false.
      do while (.not. done)
        if (ReadConsoleW(h, c_loc(wbuf), chunk, nread, c_null_ptr) == 0 .or. nread <= 0) then
          eof = len(line) == 0
          exit
        end if
        if (any(wbuf(1:nread) == 10_c_int16_t)) done = .true.
        if (wbuf(1) == 26_c_int16_t .and. len(line) == 0) then   ! Ctrl+Z
          eof = .true.
          return
        end if
        n = WideCharToMultiByte(cp_utf8, 0_c_int, c_loc(wbuf), nread, one, 0_c_int, c_null_ptr, c_null_ptr)
        allocate(mb(max(n, 1)))
        n = WideCharToMultiByte(cp_utf8, 0_c_int, c_loc(wbuf), nread, mb, n, c_null_ptr, c_null_ptr)
        do i = 1, n
          line = line // mb(i)
        end do
        deallocate(mb)
      end do
      call strip_eol(line)
      return
    end if
#endif
    call std_read_line(line, eof)
  end subroutine os_read_line

  subroutine std_read_line(line, eof)
    use, intrinsic :: iso_fortran_env, only: input_unit, iostat_eor, iostat_end
    character(len=:), allocatable, intent(out) :: line
    logical, intent(out) :: eof
    character(len=512) :: buf
    integer :: ios, n
    line = ''
    eof = .false.
    do
      read (input_unit, '(a)', advance='no', size=n, iostat=ios) buf
      if (ios == iostat_end) then
        eof = len(line) == 0
        exit
      end if
      line = line // buf(1:n)
      if (ios /= 0) exit                     ! iostat_eor: end of this line
    end do
    call strip_eol(line)
  end subroutine std_read_line

  subroutine strip_eol(s)
    character(len=:), allocatable, intent(inout) :: s
    integer :: n
    n = len(s)
    do while (n > 0)
      if (s(n:n) /= achar(10) .and. s(n:n) /= achar(13)) exit
      n = n - 1
    end do
    s = s(1:n)
  end subroutine strip_eol

  function std_argument(k) result(s)
    integer, intent(in) :: k
    character(len=:), allocatable :: s
    integer :: n
    call get_command_argument(k, length=n)
    allocate(character(len=n) :: s)
    if (n > 0) call get_command_argument(k, s)
  end function std_argument

end module fortinfer_os
