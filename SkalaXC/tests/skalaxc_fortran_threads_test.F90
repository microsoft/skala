! Concurrent creation, copying and release of Fortran handles.
!
! Every owned handle is recorded in a module-level registry. When several threads
! create and release their own handles at the same time, that registry must be
! synchronized: a race shows up as a crash, a handle that reports itself invalid
! right after it was created, or an object released twice.
program skalaxc_fortran_threads_test
   use, intrinsic :: iso_c_binding
   use skalaxc
   !$ use omp_lib
   implicit none

   integer, parameter :: iterations = 300
   integer :: failures, iteration, max_threads_seen

   failures = 0
   max_threads_seen = 1

   !$omp parallel default(shared) private(iteration) reduction(+:failures)
   !$omp single
   !$ max_threads_seen = omp_get_num_threads()
   !$omp end single
   block
      type(skalaxc_molecule_t) :: mol, other
      type(skalaxc_molecule_t), allocatable :: copy
      integer(c_int) :: status
      integer(c_int64_t) :: natoms
      logical :: valid
      do iteration = 1, iterations
         status = mol%create()
         if (status /= SKALAXC_SUCCESS) then
            failures = failures + 1
            cycle
         end if
         status = mol%add_atom(1_c_int64_t, 0.0_c_double, 0.0_c_double, 0.0_c_double)
         natoms = mol%natoms()
         valid = mol%is_valid()
         if (status /= SKALAXC_SUCCESS .or. .not. valid .or. natoms /= 1_c_int64_t) &
            failures = failures + 1
         allocate (copy, source=mol)
         call mol%destroy()
         ! The copy shares the object that was just released.
         valid = copy%is_valid()
         if (valid) failures = failures + 1
         deallocate (copy)
         status = other%create()
         valid = other%is_valid()
         if (status /= SKALAXC_SUCCESS .or. .not. valid) failures = failures + 1
         call other%destroy()
      end do
   end block
   !$omp end parallel

   ! Without several threads this test would not exercise the registry at all.
   if (max_threads_seen < 2) then
      write (*, '(A)') '[FAIL] Fortran concurrent handle ownership ran on a single thread'
      stop 1
   end if
   if (failures /= 0) then
      write (*, '(A,I0)') '[FAIL] Fortran concurrent handle ownership, failures: ', failures
      stop 1
   end if
   write (*, '(A)') '[PASS] Fortran concurrent handle ownership'
end program skalaxc_fortran_threads_test
