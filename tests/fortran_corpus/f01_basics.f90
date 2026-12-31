program basics
  implicit none
  integer :: i, n, total
  real(8) :: x, y
  integer, parameter :: m = 5
  logical :: flag
  character(len=20) :: name
  n = 10
  total = 0
  do i = 1, n
    total = total + i
  end do
  print *, 'sum', total
  x = 7.0d0 / 2.0d0
  y = 7 / 2
  print *, x, y, -7 / 2, mod(-7, 2), modulo(-7, 2)
  flag = (n > m) .and. .not. (n == 3)
  print *, flag, m ** 2, 2.0d0 ** 0.5d0
  name = 'Fortran'
  print *, trim(name) // ' in Apsi'
  do i = 10, 1, -3
    if (i == 4) then
      print *, 'four'
    else if (i > 5) then
      print *, 'big', i
    else
      print *, 'small', i
    end if
  end do
  i = 0
  do while (i < 3)
    i = i + 1
    if (i == 2) cycle
    print *, 'loop', i
  end do
  do
    i = i + 1
    if (i > 5) exit
  end do
  print *, 'after', i
end program basics
