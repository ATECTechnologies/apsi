program sel
  implicit none
  integer :: k
  real :: r
  do k = 0, 6
    select case (k)
    case (0)
      print *, k, 'zero'
    case (1:2)
      print *, k, 'small'
    case (3, 5)
      print *, k, 'odd three or five'
    case default
      print *, k, 'other'
    end select
  end do
  r = nint(2.5) + nint(-2.5) + int(3.9) + int(-3.9)
  print *, r, sign(3.0, -1.0), abs(-4)
  print *, fact(5)
contains
  recursive function fact(n) result(f)
    integer, intent(in) :: n
    integer :: f
    if (n <= 1) then
      f = 1
    else
      f = n * fact(n - 1)
    end if
  end function fact
end program sel
