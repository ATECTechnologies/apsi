program bench
  implicit none
  integer :: r1
  real(8) :: r2
  integer(8) :: r3
  r1 = sieve(5000000)
  print *, r1
  r2 = matmul_(200)
  print *, r2
  r3 = collatz(300000)
  print *, r3
contains
  integer function sieve(n)
    integer, intent(in) :: n
    logical, allocatable :: comp(:)
    integer :: i, count
    integer(8) :: j
    allocate(comp(0:n))
    comp = .false.
    count = 0
    do i = 2, n
      if (.not. comp(i)) then
        count = count + 1
        j = int(i, 8) * i
        do while (j <= n)
          comp(j) = .true.
          j = j + i
        end do
      end if
    end do
    sieve = count
  end function

  real(8) function matmul_(n)
    integer, intent(in) :: n
    real(8), allocatable :: a(:), b(:), c(:)
    integer :: i, j, k
    real(8) :: aik, s
    allocate(a(0:n*n-1), b(0:n*n-1), c(0:n*n-1))
    do i = 0, n*n-1
      a(i) = mod(i, 7)
      b(i) = mod(i, 5)
      c(i) = 0.0d0
    end do
    do i = 0, n-1
      do k = 0, n-1
        aik = a(i*n+k)
        do j = 0, n-1
          c(i*n+j) = c(i*n+j) + aik * b(k*n+j)
        end do
      end do
    end do
    s = 0.0d0
    do i = 0, n*n-1
      s = s + c(i)
    end do
    matmul_ = s
  end function

  integer(8) function collatz(limit)
    integer, intent(in) :: limit
    integer(8) :: best, x, steps
    integer :: s
    best = 0
    do s = 1, limit - 1
      x = s
      steps = 0
      do while (x /= 1)
        if (mod(x, 2_8) == 0) then
          x = x / 2
        else
          x = 3 * x + 1
        end if
        steps = steps + 1
      end do
      if (steps > best) best = steps
    end do
    collatz = best
  end function
end program
