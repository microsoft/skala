! The timing settings of an integrator must reach the library.
!
! With the argument "debug" the integrator is created with debug_logging set and
! the library then writes rank-local lines containing "phase=" to stderr; with
! any other argument (or none) logging stays off. CTest matches that output.
program skalaxc_fortran_timing_test
   use, intrinsic :: iso_c_binding
   use skalaxc
#ifdef SKALAXC_HAS_MPI
   use mpi
#endif
   implicit none

#ifdef SKALAXC_HAS_MPI
   integer :: ierr
#endif
   character(len=16) :: mode

   mode = ''
   if (command_argument_count() >= 1) call get_command_argument(1, mode)
#ifdef SKALAXC_HAS_MPI
   call MPI_Init(ierr)
#endif
   ! The handles are scoped so they are released before MPI_Finalize.
   call run(trim(mode))
#ifdef SKALAXC_HAS_MPI
   call MPI_Finalize(ierr)
#endif

contains

   subroutine run(mode)
   character(len=*), intent(in) :: mode
   type(skalaxc_runtime_environment_t) :: rt
   type(skalaxc_molecule_t) :: mol
   type(skalaxc_basisset_t) :: basis
   type(skalaxc_molgrid_t) :: mg
   type(skalaxc_load_balancer_t) :: lb
   type(skalaxc_molecular_weights_t) :: mw
   type(skalaxc_functional_t) :: func
   type(skalaxc_xc_integrator_t) :: xc
   type(skalaxc_timing_settings_t) :: timing
   integer(c_int64_t) :: atomic_numbers(2)
   integer(c_int32_t) :: shell_l(2), shell_pure(2), shell_nprim(2)
   real(c_double) :: xyz(6), exponents(6), coefficients(6)
   real(c_double) :: Ps(4), Pz(4), VXCs(4), VXCz(4), exc
   integer(c_int) :: status

   atomic_numbers = [1_c_int64_t, 1_c_int64_t]
   shell_l = 0_c_int32_t
   shell_pure = 0_c_int32_t
   shell_nprim = 3_c_int32_t
   xyz = [-0.7_c_double, 0.0_c_double, 0.0_c_double, 0.7_c_double, 0.0_c_double, 0.0_c_double]
   exponents = [3.42525091_c_double, 0.62391373_c_double, 0.16885540_c_double, &
                3.42525091_c_double, 0.62391373_c_double, 0.16885540_c_double]
   coefficients = [0.15432897_c_double, 0.53532814_c_double, 0.44463454_c_double, &
                   0.15432897_c_double, 0.53532814_c_double, 0.44463454_c_double]
   Ps = 0.5_c_double
   Pz = 0.0_c_double

   timing = skalaxc_timing_settings_default()
   if (mode == 'debug') timing%debug_logging = 1_c_int32_t

#ifdef SKALAXC_HAS_MPI
   status = skalaxc_runtime_environment_create(rt, MPI_COMM_SELF)
#else
   status = skalaxc_runtime_environment_create(rt)
#endif
   if (status == SKALAXC_SUCCESS) status = mol%from_arrays(atomic_numbers, xyz)
   if (status == SKALAXC_SUCCESS) status = basis%from_arrays(shell_l, shell_pure, xyz, &
                                                             shell_nprim, exponents, coefficients)
   if (status == SKALAXC_SUCCESS) status = mg%create_default(mol)
   if (status == SKALAXC_SUCCESS) status = lb%create(skalaxc_executionspace%host, rt, mol, mg, basis)
   if (status == SKALAXC_SUCCESS) status = mw%create(skalaxc_executionspace%host, skalaxc_xcweightalg%ssf)
   if (status == SKALAXC_SUCCESS) status = mw%modify_weights(lb)
   if (status == SKALAXC_SUCCESS) status = func%create('LDA')
   if (status == SKALAXC_SUCCESS) status = xc%create(skalaxc_executionspace%host, func, lb, &
                                                     timing_settings=timing)
   if (status == SKALAXC_SUCCESS) status = xc%eval_exc_vxc_uks(Ps, Pz, VXCs, VXCz, exc)
   if (status /= SKALAXC_SUCCESS) then
      write (*, '(A,A)') '[FAIL] Fortran timing settings: ', trim(skalaxc_last_error())
      stop 1
   end if
   write (*, '(A,A)') '[PASS] Fortran timing settings, mode: ', mode
   end subroutine run
end program skalaxc_fortran_timing_test
