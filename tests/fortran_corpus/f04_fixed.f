C     a fixed-form FORTRAN 77 program
      PROGRAM FIXED
      INTEGER I, ISUM
      REAL X
      ISUM = 0
      DO 10 I = 1, 4
         ISUM = ISUM + I * I
   10 CONTINUE
      X = SQRT(16.0)
      WRITE(*,*) 'SQUARES', ISUM,
     &   X
      END
