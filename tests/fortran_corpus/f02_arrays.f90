module stats
  implicit none
  real(8) :: scale = 2.0d0
contains
  function mean(a, n) result(m)
    integer, intent(in) :: n
    real(8), intent(in) :: a(n)
    real(8) :: m
    integer :: i
    m = 0.0d0
    do i = 1, n
      m = m + a(i)
    end do
    m = m / n
  end function mean

  subroutine minmax(a, n, lo, hi)
    integer, intent(in) :: n
    real(8), intent(in) :: a(n)
    real(8), intent(out) :: lo, hi
    integer :: i
    lo = a(1)
    hi = a(1)
    do i = 2, n
      lo = min(lo, a(i))
      hi = max(hi, a(i))
    end do
  end subroutine minmax

  subroutine double_it(a, n)
    integer, intent(in) :: n
    real(8), intent(inout) :: a(n)
    a = a * scale
  end subroutine double_it
end module stats

program arrays
  use stats
  implicit none
  real(8) :: v(5), lo, hi, mat(2, 3)
  integer :: i, j, counts(3)
  do i = 1, 5
    v(i) = i * 1.5d0
  end do
  print *, mean(v, 5)
  call minmax(v, 5, lo, hi)
  print *, lo, hi
  call double_it(v, 5)
  print *, v(1), v(5), sum(v), size(v)
  counts = 0
  counts(2) = 7
  print *, counts(2), sum(counts)
  do i = 1, 2
    do j = 1, 3
      mat(i, j) = 10 * i + j
    end do
  end do
  print *, mat(2, 3), maxval(mat), size(mat, 2)
  print *, v(2:3)
end program arrays
