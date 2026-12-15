! SkalaXC black-box Fortran test.
!
! A pure Fortran consumer: it `use`s ONLY the `skalaxc` module and links ONLY
! libskalaxc (via skalaxc_fortran), plus HDF5-Fortran to load its own density
! input. It has NO access to GauXC or LibTorch. Successful compilation and link
! prove the Fortran API is self-contained and ABI-isolated.
!
! It drives the per-stage pipeline (runtime -> molecule/basis -> molgrid ->
! load balancer -> molecular weights -> functional -> integrator), mirroring
! the C++ and C surfaces.
!
! Usage: skalaxc_fortran_test <ref_data_dir>

program skalaxc_fortran_test
   use, intrinsic :: iso_c_binding
   use, intrinsic :: ieee_arithmetic, only: ieee_is_finite, ieee_value, ieee_quiet_nan
   use skalaxc
#ifdef SKALAXC_HAS_MPI
   use mpi
#endif
   use hdf5
   implicit none

   character(len=1024) :: ref_dir
   integer :: nargs, herr, failures, total
#ifdef SKALAXC_HAS_MPI
   integer :: mpi_err
#endif
   character(len=1024) :: path

   nargs = command_argument_count()
   if (nargs < 1) then
      write (*, *) 'usage: skalaxc_fortran_test <ref_data_dir>'
      stop 2
   end if
   call get_command_argument(1, ref_dir)

#ifdef SKALAXC_HAS_MPI
   block
      logical :: inited
      call MPI_Initialized(inited, mpi_err)
      if (.not. inited) call MPI_Init(mpi_err)
   end block
#endif

   call h5open_f(herr)
   if (herr /= 0) stop 'h5open failed'

   failures = 0
   total = 0

   block
      type(skalaxc_molecular_weights_t) :: weights
      logical :: weights_valid
      integer(c_int) :: status
      status = weights%create(skalaxc_executionspace%host, 3_c_int)
      weights_valid = weights%is_valid()
      if (status == SKALAXC_INVALID_ARGUMENT .and. .not. weights_valid) then
         write (*, '(A)') '[PASS] removed weight algorithm rejected'
      else
         write (*, '(A)') '[FAIL] removed weight algorithm rejected'
         failures = failures + 1
      end if
      total = total + 1
   end block

   block
      character(len=:), allocatable :: version
      version = skalaxc_version()
      if (version == SKALAXC_EXPECTED_VERSION) then
         write (*, '(A)') '[PASS] SkalaXC version '//version
      else
         write (*, '(A)') '[FAIL] SkalaXC version: expected '// &
            SKALAXC_EXPECTED_VERSION//', got '//version
         failures = failures + 1
      end if
      total = total + 1
   end block

   block
      type(skalaxc_device_runtime_settings_t) :: device_settings
      type(skalaxc_timing_settings_t) :: timing_settings
      type(skalaxc_integrator_settings_t) :: integrator_settings
      device_settings = skalaxc_device_runtime_settings_default()
      timing_settings = skalaxc_timing_settings_default()
      integrator_settings = skalaxc_integrator_settings_default()
      if (device_settings%device_id == 0 .and. &
          abs(device_settings%memory_fraction - 0.75_c_double) < 1e-15_c_double &
          .and. timing_settings%verbose == 0_c_int32_t .and. &
          timing_settings%debug_logging == 0_c_int32_t .and. &
          integrator_settings%timing%verbose == 0_c_int32_t .and. &
          integrator_settings%timing%debug_logging == 0_c_int32_t .and. &
          integrator_settings%domain_batch_mode == &
          skalaxc_domainbatchmode%conservative) then
         write (*, '(A)') '[PASS] runtime and timing defaults'
      else
         write (*, '(A)') '[FAIL] runtime and timing defaults'
         failures = failures + 1
      end if
      total = total + 1
   end block

   failures = failures + run_native_case(.false., 'incremental')
   total = total + 1
   failures = failures + run_native_case(.true., 'arrays')
   total = total + 1
   failures = failures + run_native_case(.true., 'conventional BLYP', conventional='BLYP')
   total = total + 1

   failures = failures + run_handle_lifecycle_case()
   total = total + 1

   path = trim(ref_dir)//'/skala_he_def2qzvp_lda_uks.hdf5'
   failures = failures + run_case(trim(path), 'LDA', 'HE/def2-qzvp/lda', &
                                  enable_diagnostics=.true.)
   total = total + 1

   path = trim(ref_dir)//'/skala_he_def2qzvp_pbe_uks.hdf5'
   failures = failures + run_case(trim(path), 'PBE', 'HE/def2-qzvp/pbe')
   total = total + 1

   path = trim(ref_dir)//'/skala_he_def2qzvp_tpss_uks.hdf5'
   failures = failures + run_case(trim(path), 'TPSS', 'HE/def2-qzvp/tpss')
   total = total + 1

   failures = failures + run_h2_consistency_case()
   total = total + 1
   failures = failures + run_ownership_case()
   total = total + 1
   failures = failures + run_optional_arguments_case()
   total = total + 1
#ifdef SKALAXC_HAS_MPI
   failures = failures + run_mpi_collective_case()
   total = total + 1
#endif

   path = trim(ref_dir)//'/h2o2_def2-tzvp.hdf5'
   failures = failures + run_gradient_case(trim(path), 'TPSS', &
                                           skalaxc_executionspace%host, 'H2O2 gradient')
   total = total + 1

#ifdef SKALAXC_HAS_CUDA
   path = trim(ref_dir)//'/skala_he_def2qzvp_tpss_uks.hdf5'
   failures = failures + run_case(trim(path), 'TPSS', &
                                  'HE/def2-qzvp/tpss [cuda]', skalaxc_executionspace%device)
   total = total + 1

   path = trim(ref_dir)//'/h2o2_def2-tzvp.hdf5'
   ! The current TPSS trace can exceed sm_120 resources during backward.
   ! PBE keeps this language-binding test focused on the public gradient API
   ! until TPSS is retraced with a smaller TensorExpr kernel.
   failures = failures + run_gradient_case(trim(path), 'PBE', &
                                           skalaxc_executionspace%device, 'H2O2 gradient [cuda]')
   total = total + 1
#endif

   write (*, '(/,I0,A,I0,A)') total - failures, ' / ', total, &
      ' Fortran public-API cases passed'

   call h5close_f(herr)

#ifdef SKALAXC_HAS_MPI
   block
      logical :: fin
      call MPI_Finalized(fin, mpi_err)
      if (.not. fin) call MPI_Finalize(mpi_err)
   end block
#endif

   if (failures /= 0) stop 1

contains

   integer function run_handle_lifecycle_case() result(rc)
      type(skalaxc_runtime_environment_t) :: rt, moved_rt
      type(skalaxc_molecule_t) :: mol, moved_mol
      type(skalaxc_basisset_t) :: basis, moved_basis
      type(skalaxc_molgrid_t) :: mg, moved_mg
      type(skalaxc_load_balancer_t) :: lb, moved_lb
      type(skalaxc_molecular_weights_t) :: mw, moved_mw
      type(skalaxc_functional_t) :: func, moved_func
      type(skalaxc_xc_integrator_t) :: xc, moved_xc
      logical :: source_valid(8), moved_valid(8)
      integer(c_int) :: status
      integer(c_int64_t) :: moved_mol_natoms, moved_xc_nbf, moved_basis_nbf

      rc = 1
      status = mol%create()
      if (status /= SKALAXC_SUCCESS) goto 100
      status = mol%add_atom(2_c_int64_t, 0.0_c_double, 0.0_c_double, &
                            0.0_c_double)
      if (status /= SKALAXC_SUCCESS) goto 100
      status = basis%from_hdf5(trim(ref_dir)// &
                               '/skala_he_def2qzvp_lda_uks.hdf5', '/BASIS')
      if (status /= SKALAXC_SUCCESS) goto 100
#ifdef SKALAXC_HAS_MPI
      status = skalaxc_runtime_environment_create(rt, MPI_COMM_WORLD)
#else
      status = skalaxc_runtime_environment_create(rt)
#endif
      if (status /= SKALAXC_SUCCESS) goto 100
      status = mg%create_default(mol)
      if (status /= SKALAXC_SUCCESS) goto 100
      status = lb%create(skalaxc_executionspace%host, rt, mol, mg, basis)
      if (status /= SKALAXC_SUCCESS) goto 100
      status = mw%create(skalaxc_executionspace%host, skalaxc_xcweightalg%ssf)
      if (status /= SKALAXC_SUCCESS) goto 100
      status = mw%modify_weights(lb)
      if (status /= SKALAXC_SUCCESS) goto 100
      status = func%create('LDA')
      if (status /= SKALAXC_SUCCESS) goto 100
      status = xc%create(skalaxc_executionspace%host, func, lb)
      if (status /= SKALAXC_SUCCESS) goto 100

      status = moved_mol%create()
      if (status /= SKALAXC_SUCCESS) goto 100
      call moved_rt%move_from(rt)
      call moved_mol%move_from(mol)
      call moved_basis%move_from(basis)
      call moved_mg%move_from(mg)
      call moved_lb%move_from(lb)
      call moved_mw%move_from(mw)
      call moved_func%move_from(func)
      call moved_xc%move_from(xc)

      ! is_valid() is not pure, so evaluate each call on its own rather than in
      ! one logical expression whose operands the compiler may skip.
      source_valid = [rt%is_valid(), mol%is_valid(), basis%is_valid(), mg%is_valid(), &
                      lb%is_valid(), mw%is_valid(), func%is_valid(), xc%is_valid()]
      if (any(source_valid)) goto 100
      moved_valid = [moved_rt%is_valid(), moved_mol%is_valid(), moved_basis%is_valid(), &
                     moved_mg%is_valid(), moved_lb%is_valid(), moved_mw%is_valid(), &
                     moved_func%is_valid(), moved_xc%is_valid()]
      if (.not. all(moved_valid)) goto 100
      moved_mol_natoms = moved_mol%natoms()
      moved_xc_nbf = moved_xc%nbf()
      moved_basis_nbf = moved_basis%nbf()
      if (moved_mol_natoms /= 1_c_int64_t .or. &
          moved_xc_nbf /= moved_basis_nbf) goto 100
      rc = 0

100   continue
      if (rc == 0) then
         write (*, '(A)') '[PASS] Fortran unique handle ownership'
      else if (status /= SKALAXC_SUCCESS) then
         write (*, '(A,A)') '[FAIL] Fortran unique handle ownership: ', &
            trim(skalaxc_last_error())
      else
         write (*, '(A)') '[FAIL] Fortran unique handle ownership'
      end if
   end function run_handle_lifecycle_case

   integer function run_native_case(use_arrays, name, conventional) result(rc)
      logical, intent(in) :: use_arrays
      character(len=*), intent(in) :: name
      character(len=*), intent(in), optional :: conventional
      type(skalaxc_runtime_environment_t) :: rt
      type(skalaxc_molecule_t)            :: mol
      type(skalaxc_basisset_t)            :: basis
      type(skalaxc_molgrid_t)             :: mg
      type(skalaxc_load_balancer_t)       :: lb
      type(skalaxc_molecular_weights_t)   :: mw
      type(skalaxc_functional_t)          :: func
      type(skalaxc_xc_integrator_t)       :: xc
      integer(c_int64_t) :: atomic_numbers(2)
      integer(c_int64_t) :: strided_atomic_numbers(4)
      integer(c_int32_t) :: shell_l(2), shell_pure(2), shell_nprim(2)
      integer(c_int32_t) :: strided_shell_l(4)
      real(c_double) :: atom_xyz(6), exponents(3), coefficients(3)
      real(c_double) :: primitive_exponents(6), primitive_coefficients(6)
      real(c_double) :: old_cutoff, new_cutoff
      real(c_double) :: Ps(4), Pz(4), VXCs(4), VXCz(4), exc
      real(c_double) :: strided_matrix_storage(8), strided_gradient_storage(12)
      real(c_double) :: short_matrix(3)
      character(len=:), allocatable :: message
      integer(c_int) :: status
      integer(c_int64_t) :: molecule_atoms, basis_functions
      integer(c_int64_t) :: integrator_atoms, integrator_basis_functions
#ifdef SKALAXC_HAS_MPI
      integer(c_int) :: runtime_rank, runtime_size
      integer :: world_rank, world_size, mpi_error
#endif

      atomic_numbers = [1_c_int64_t, 1_c_int64_t]
      strided_atomic_numbers = [1_c_int64_t, 0_c_int64_t, 1_c_int64_t, 0_c_int64_t]
      shell_l = [0_c_int32_t, 0_c_int32_t]
      strided_shell_l = [0_c_int32_t, 0_c_int32_t, 0_c_int32_t, 0_c_int32_t]
      shell_pure = [0_c_int32_t, 0_c_int32_t]
      shell_nprim = [3_c_int32_t, 3_c_int32_t]
      atom_xyz = [-0.7_c_double, 0.0_c_double, 0.0_c_double, &
                  0.7_c_double, 0.0_c_double, 0.0_c_double]
      exponents = [3.42525091_c_double, 0.62391373_c_double, &
                   0.16885540_c_double]
      coefficients = [0.15432897_c_double, 0.53532814_c_double, &
                      0.44463454_c_double]
      primitive_exponents = [exponents, exponents]
      primitive_coefficients = [coefficients, coefficients]
      rc = 1

      if (use_arrays) then
         status = mol%from_arrays(atomic_numbers, atom_xyz(1:5))
         message = skalaxc_last_error()
         if (status /= SKALAXC_INVALID_ARGUMENT .or. index(message, 'atom_xyz') == 0) goto 100
         status = mol%from_arrays(strided_atomic_numbers(1:3:2), atom_xyz)
         if (status /= SKALAXC_INVALID_ARGUMENT) goto 100
         status = basis%from_arrays(shell_l, shell_pure, atom_xyz, &
                                    shell_nprim, primitive_exponents(1:5), &
                                    primitive_coefficients)
         if (status /= SKALAXC_INVALID_ARGUMENT) goto 100
         status = basis%from_arrays(strided_shell_l(1:3:2), shell_pure, &
                                    atom_xyz, shell_nprim, primitive_exponents, &
                                    primitive_coefficients)
         if (status /= SKALAXC_INVALID_ARGUMENT) goto 100
         status = basis%from_arrays(shell_l, shell_pure, atom_xyz, -shell_nprim, &
                                    primitive_exponents, primitive_coefficients)
         message = skalaxc_last_error()
         if (status /= SKALAXC_INVALID_ARGUMENT .or. index(message, 'non-negative') == 0) goto 100
         status = mol%from_arrays(atomic_numbers, atom_xyz)
         if (status == SKALAXC_SUCCESS) then
            status = basis%from_arrays(shell_l, shell_pure, atom_xyz, &
                                       shell_nprim, primitive_exponents, &
                                       primitive_coefficients)
         end if
      else
         status = mol%create()
         if (status == SKALAXC_SUCCESS) then
            status = mol%add_atom(1_c_int64_t, atom_xyz(1), atom_xyz(2), atom_xyz(3))
         end if
         if (status == SKALAXC_SUCCESS) then
            status = mol%add_atom(1_c_int64_t, atom_xyz(4), atom_xyz(5), atom_xyz(6))
         end if
         if (status == SKALAXC_SUCCESS) status = basis%create()
         if (status == SKALAXC_SUCCESS) then
            status = basis%add_shell(0_c_int32_t, 0_c_int32_t, atom_xyz(1:5:2), &
                                     exponents, coefficients)
            if (status /= SKALAXC_INVALID_ARGUMENT) goto 100
            status = basis%add_shell(0_c_int32_t, 0_c_int32_t, atom_xyz(1:3), &
                                     exponents, coefficients)
         end if
         if (status == SKALAXC_SUCCESS) then
            status = basis%add_shell(0_c_int32_t, 0_c_int32_t, atom_xyz(4:6), &
                                     exponents, coefficients, tolerance=1e-8_c_double)
         end if
      end if
      if (status /= SKALAXC_SUCCESS) goto 100

      status = basis%set_shell_tolerance(0_c_int64_t, 1e-12_c_double)
      if (status /= SKALAXC_INVALID_ARGUMENT) goto 100
      status = basis%shell_cutoff_radius(2_c_int64_t, old_cutoff)
      if (status /= SKALAXC_SUCCESS) goto 100
      status = basis%set_shell_tolerance(2_c_int64_t, 1e-12_c_double)
      if (status /= SKALAXC_SUCCESS) goto 100
      status = basis%shell_cutoff_radius(2_c_int64_t, new_cutoff)
      if (status /= SKALAXC_SUCCESS) goto 100
      if (.not. (new_cutoff > old_cutoff)) goto 100
      status = basis%set_shell_tolerance(3_c_int64_t, 1e-12_c_double)
      if (status /= SKALAXC_INVALID_ARGUMENT) goto 100
#ifdef SKALAXC_HAS_MPI
      status = skalaxc_runtime_environment_create(rt, MPI_COMM_WORLD)
#else
      status = skalaxc_runtime_environment_create(rt)
#endif
      if (status /= SKALAXC_SUCCESS) goto 100
#ifdef SKALAXC_HAS_MPI
      call MPI_Comm_rank(MPI_COMM_WORLD, world_rank, mpi_error)
      call MPI_Comm_size(MPI_COMM_WORLD, world_size, mpi_error)
      runtime_rank = rt%comm_rank()
      runtime_size = rt%comm_size()
      if (runtime_rank /= world_rank .or. runtime_size /= world_size) goto 100
#endif
      status = mg%create_default(mol, skalaxc_pruningscheme%unpruned, 128_c_int64_t, &
                                 skalaxc_radialquad%mura_knowles, 35_c_int64_t, 110_c_int64_t)
      if (status /= SKALAXC_SUCCESS) goto 100
      ! A failed replacement must leave the preceding grid usable.
      status = mg%create_default(mol, skalaxc_pruningscheme%unpruned, 128_c_int64_t, &
                                 skalaxc_radialquad%mura_knowles, 0_c_int64_t, 110_c_int64_t)
      if (status == SKALAXC_SUCCESS) goto 100
      status = lb%create(skalaxc_executionspace%host, rt, mol, mg, basis)
      if (status /= SKALAXC_SUCCESS) goto 100
      status = mw%create(skalaxc_executionspace%host, skalaxc_xcweightalg%ssf)
      if (status /= SKALAXC_SUCCESS) goto 100
      status = mw%modify_weights(lb)
      if (status /= SKALAXC_SUCCESS) goto 100
      if (present(conventional)) then
         status = func%create_conventional(conventional)
      else
         status = func%create_torchscript('LDA')
      end if
      if (status /= SKALAXC_SUCCESS) goto 100
      status = func%create_conventional('')
      if (status /= SKALAXC_INVALID_ARGUMENT) goto 100
      status = xc%create(skalaxc_executionspace%host, func, lb)
      if (status /= SKALAXC_SUCCESS) goto 100

      Ps = 0.5_c_double
      Pz = 0.0_c_double
      status = xc%eval_exc_vxc_uks(Ps, Pz, VXCs, VXCz, exc)
      if (status /= SKALAXC_SUCCESS) goto 100
      ! Check the results now: output arguments are undefined after a failing call.
      if (.not. ieee_is_finite(exc) .or. exc >= 0.0_c_double .or. .not. all(ieee_is_finite(VXCs)) .or. &
          .not. all(ieee_is_finite(VXCz))) goto 100
      if (abs(VXCs(2) - VXCs(3)) >= 1e-10_c_double .or. &
          abs(VXCz(2) - VXCz(3)) >= 1e-10_c_double) goto 100
      status = xc%eval_exc_vxc_uks(short_matrix, Pz, VXCs, VXCz, exc)
      message = skalaxc_last_error()
      if (status /= SKALAXC_ERROR .or. index(message, 'nbf*nbf') == 0) goto 100
      strided_matrix_storage = 0.0_c_double
      status = xc%eval_exc_vxc_uks(strided_matrix_storage(1:8:2), Pz, &
                                   VXCs, VXCz, exc)
      if (status /= SKALAXC_ERROR) goto 100
      strided_gradient_storage = 0.0_c_double
      status = xc%eval_exc_grad_uks(Ps, Pz, strided_gradient_storage(1:12:2))
      if (status /= SKALAXC_ERROR) goto 100
      status = SKALAXC_SUCCESS
      molecule_atoms = mol%natoms()
      basis_functions = basis%nbf()
      integrator_atoms = xc%natoms()
      integrator_basis_functions = xc%nbf()
      if (molecule_atoms /= 2_c_int64_t .or. &
          basis_functions /= 2_c_int64_t .or. &
          integrator_atoms /= 2_c_int64_t .or. &
          integrator_basis_functions /= 2_c_int64_t) goto 100
      rc = 0

100   continue
      if (rc == 0) then
         write (*, '(A,A)') '[PASS] Fortran native construction: ', trim(name)
      else if (status /= SKALAXC_SUCCESS) then
         write (*, '(A,A,A,A)') '[FAIL] Fortran native construction: ', &
            trim(name), ' : ', trim(skalaxc_last_error())
      else
         write (*, '(A,A,A)') '[FAIL] Fortran native construction: ', &
            trim(name), ' : validation failed'
      end if
   end function run_native_case

   !> @brief Build an H2 pipeline with the given nuclear coordinates and evaluate it.
   subroutine h2_evaluate(xyz, via_arrays, Ps, Pz, want_gradient, exc, VXCs, VXCz, &
                          gradient, status, grid, normalize, domain_batch_mode, &
                          reported_batch_mode, probe_status, probe_message)
      real(c_double), intent(in)  :: xyz(6)
      logical, intent(in)         :: via_arrays, want_gradient
      real(c_double), intent(in)  :: Ps(4), Pz(4)
      real(c_double), intent(out) :: exc, VXCs(4), VXCz(4), gradient(6)
      integer(c_int), intent(out) :: status
      type(skalaxc_grid_settings_t), intent(in), optional :: grid
      !> When present, the basis is built shell by shell with this normalize flag.
      integer(c_int32_t), intent(in), optional :: normalize
      integer(c_int), intent(in), optional     :: domain_batch_mode
      !> Batch mode that the integrator reports in its diagnostics.
      integer(c_int32_t), intent(out), optional :: reported_batch_mode
      !> When present, a gradient call with a too short array is attempted and its
      !> status and error message are returned here.
      integer(c_int), intent(out), optional :: probe_status
      character(len=:), allocatable, intent(out), optional :: probe_message
      real(c_double) :: short_gradient(5)
      type(skalaxc_diagnostics_snapshot_t) :: diagnostics
      type(skalaxc_runtime_environment_t) :: rt
      type(skalaxc_molecule_t)            :: mol
      type(skalaxc_basisset_t)            :: basis
      type(skalaxc_molgrid_t)             :: mg
      type(skalaxc_load_balancer_t)       :: lb
      type(skalaxc_molecular_weights_t)   :: mw
      type(skalaxc_functional_t)          :: func
      type(skalaxc_xc_integrator_t)       :: xc
      real(c_double) :: exponents(3), coefficients(3)
      exponents = [3.42525091_c_double, 0.62391373_c_double, 0.16885540_c_double]
      coefficients = [0.15432897_c_double, 0.53532814_c_double, 0.44463454_c_double]
      exc = 0.0_c_double
      VXCs = 0.0_c_double
      VXCz = 0.0_c_double
      gradient = 0.0_c_double
#ifdef SKALAXC_HAS_MPI
      status = skalaxc_runtime_environment_create(rt, MPI_COMM_WORLD)
#else
      status = skalaxc_runtime_environment_create(rt)
#endif
      if (status /= SKALAXC_SUCCESS) return
      if (via_arrays) then
         status = mol%from_arrays([1_c_int64_t, 1_c_int64_t], xyz)
      else
         status = mol%create()
         if (status == SKALAXC_SUCCESS) status = mol%add_atom(1_c_int64_t, xyz(1), xyz(2), xyz(3))
         if (status == SKALAXC_SUCCESS) status = mol%add_atom(1_c_int64_t, xyz(4), xyz(5), xyz(6))
      end if
      if (status /= SKALAXC_SUCCESS) return
      if (present(normalize)) then
         status = basis%create()
         if (status == SKALAXC_SUCCESS) status = basis%add_shell(0_c_int32_t, 0_c_int32_t, &
                                                                 xyz(1:3), exponents, coefficients, normalize)
         if (status == SKALAXC_SUCCESS) status = basis%add_shell(0_c_int32_t, 0_c_int32_t, &
                                                                 xyz(4:6), exponents, coefficients, normalize)
      else
         status = basis%from_arrays([0_c_int32_t, 0_c_int32_t], [0_c_int32_t, 0_c_int32_t], &
                                    xyz, [3_c_int32_t, 3_c_int32_t], &
                                    [exponents, exponents], [coefficients, coefficients])
      end if
      if (status /= SKALAXC_SUCCESS) return
      if (present(grid)) then
         status = mg%create_default(mol, grid)
      else
         status = mg%create_default(mol)
      end if
      if (status /= SKALAXC_SUCCESS) return
      status = lb%create(skalaxc_executionspace%host, rt, mol, mg, basis)
      if (status /= SKALAXC_SUCCESS) return
      status = mw%create(skalaxc_executionspace%host, skalaxc_xcweightalg%ssf)
      if (status /= SKALAXC_SUCCESS) return
      status = mw%modify_weights(lb)
      if (status /= SKALAXC_SUCCESS) return
      status = func%create('LDA')
      if (status /= SKALAXC_SUCCESS) return
      if (present(domain_batch_mode)) then
         status = xc%create(skalaxc_executionspace%host, func, lb, &
                            domain_batch_mode=domain_batch_mode)
      else
         status = xc%create(skalaxc_executionspace%host, func, lb)
      end if
      if (status /= SKALAXC_SUCCESS) return
      status = xc%eval_exc_vxc_uks(Ps, Pz, VXCs, VXCz, exc)
      if (status /= SKALAXC_SUCCESS) return
      if (want_gradient) status = xc%eval_exc_grad_uks(Ps, Pz, gradient)
      if (status /= SKALAXC_SUCCESS) return
      ! Ordered comparisons with NaN are false, so reject non-finite results here.
      if (.not. ieee_is_finite(exc) .or. .not. all(ieee_is_finite(VXCs)) .or. &
          .not. all(ieee_is_finite(VXCz))) status = SKALAXC_ERROR
      if (want_gradient .and. status == SKALAXC_SUCCESS) then
         if (.not. all(ieee_is_finite(gradient))) status = SKALAXC_ERROR
      end if
      if (status /= SKALAXC_SUCCESS) return
      if (present(reported_batch_mode)) then
         status = xc%diagnostics(diagnostics)
         reported_batch_mode = diagnostics%domain_batch_mode
      end if
      if (present(probe_status)) then
         probe_status = xc%eval_exc_grad_uks(Ps, Pz, short_gradient)
         probe_message = skalaxc_last_error()
      end if
   end subroutine h2_evaluate

   !> @brief Physical consistency of the binding on an off-axis H2 molecule.
   !> @details The checks fail if the binding reorders coordinates, flips the sign of
   !> the gradient, or drops the spin channel: the add_atom and from_arrays paths
   !> must agree, the gradient must match a finite difference of the energy for
   !> every Cartesian component, and a polarised density must give a nonzero
   !> spin potential that flips sign with the spin density.
   integer function run_h2_consistency_case() result(rc)
      real(c_double), parameter :: h = 1.0e-3_c_double
      real(c_double) :: xyz(6), shifted(6), Ps(4), Pz(4), zero_spin(4)
      real(c_double) :: exc, exc_other, exc_plus, exc_minus, exc_flipped
      real(c_double) :: VXCs(4), VXCz(4), VXCs_other(4), VXCz_other(4), VXCz_flipped(4)
      real(c_double) :: unused_s(4), unused_z(4), gradient(6), unused_gradient(6)
      real(c_double) :: finite_difference, worst, d_scalar(4), d_spin(4), potential_error
      real(c_double) :: e_plus_s, e_minus_s, e_plus_z, e_minus_z, fd_scalar, fd_spin
      integer(c_int) :: status
      integer :: k
      character(len=64) :: why

      rc = 1
      why = 'setup'
      xyz = [-0.7_c_double, 0.2_c_double, 0.1_c_double, &
             0.7_c_double, -0.3_c_double, 0.4_c_double]
      Ps = [0.9_c_double, 0.3_c_double, 0.3_c_double, 0.7_c_double]
      Pz = [0.3_c_double, 0.1_c_double, 0.1_c_double, 0.2_c_double]
      zero_spin = 0.0_c_double

      call h2_evaluate(xyz, .true., Ps, Pz, .true., exc, VXCs, VXCz, gradient, status)
      if (status /= SKALAXC_SUCCESS) goto 100

      why = 'add_atom and from_arrays disagree'
      call h2_evaluate(xyz, .false., Ps, Pz, .false., exc_other, VXCs_other, VXCz_other, &
                       unused_gradient, status)
      if (status /= SKALAXC_SUCCESS) goto 100
      if (abs(exc - exc_other) > 1e-10_c_double .or. &
          maxval(abs(VXCs - VXCs_other)) > 1e-10_c_double .or. &
          maxval(abs(VXCz - VXCz_other)) > 1e-10_c_double) goto 100

      why = 'gradient differs from finite difference'
      worst = 0.0_c_double
      do k = 1, 6
         shifted = xyz
         shifted(k) = xyz(k) + h
         call h2_evaluate(shifted, .true., Ps, Pz, .false., exc_plus, unused_s, unused_z, &
                          unused_gradient, status)
         if (status /= SKALAXC_SUCCESS) goto 100
         shifted(k) = xyz(k) - h
         call h2_evaluate(shifted, .true., Ps, Pz, .false., exc_minus, unused_s, unused_z, &
                          unused_gradient, status)
         if (status /= SKALAXC_SUCCESS) goto 100
         finite_difference = (exc_plus - exc_minus)/(2.0_c_double*h)
         worst = max(worst, abs(gradient(k) - finite_difference))
      end do
      if (worst > 1e-6_c_double .or. maxval(abs(gradient)) < 1e-3_c_double) goto 100

      why = 'potentials differ from finite differences in the densities'
      ! VXCs and VXCz are the derivatives of the energy with respect to Ps and Pz,
      ! so a wrong sign or scale on either channel fails here.
      d_scalar = [0.2_c_double, 0.05_c_double, 0.05_c_double, -0.1_c_double]
      d_spin = [0.1_c_double, -0.03_c_double, -0.03_c_double, 0.05_c_double]
      call h2_evaluate(xyz, .true., Ps + h*d_scalar, Pz, .false., e_plus_s, unused_s, unused_z, &
                       unused_gradient, status)
      if (status /= SKALAXC_SUCCESS) goto 100
      call h2_evaluate(xyz, .true., Ps - h*d_scalar, Pz, .false., e_minus_s, unused_s, unused_z, &
                       unused_gradient, status)
      if (status /= SKALAXC_SUCCESS) goto 100
      call h2_evaluate(xyz, .true., Ps, Pz + h*d_spin, .false., e_plus_z, unused_s, unused_z, &
                       unused_gradient, status)
      if (status /= SKALAXC_SUCCESS) goto 100
      call h2_evaluate(xyz, .true., Ps, Pz - h*d_spin, .false., e_minus_z, unused_s, unused_z, &
                       unused_gradient, status)
      if (status /= SKALAXC_SUCCESS) goto 100
      fd_scalar = (e_plus_s - e_minus_s)/(2.0_c_double*h)
      fd_spin = (e_plus_z - e_minus_z)/(2.0_c_double*h)
      potential_error = max(abs(fd_scalar - sum(VXCs*d_scalar)), abs(fd_spin - sum(VXCz*d_spin)))
      if (potential_error > 1e-6_c_double .or. abs(fd_spin) < 1e-6_c_double) goto 100

      why = 'spin potential missing or not odd in the spin density'
      call h2_evaluate(xyz, .true., Ps, -Pz, .false., exc_flipped, unused_s, VXCz_flipped, &
                       unused_gradient, status)
      if (status /= SKALAXC_SUCCESS) goto 100
      if (maxval(abs(VXCz)) < 1e-6_c_double .or. &
          abs(exc - exc_flipped) > 1e-10_c_double .or. &
          maxval(abs(VXCz + VXCz_flipped)) > 1e-10_c_double) goto 100
      rc = 0

100   continue
      if (rc == 0) then
         write (*, '(A,ES9.2,A,ES9.2,A)') &
            '[PASS] Fortran H2 consistency (max finite-difference error: gradient ', worst, &
            ', potentials ', potential_error, ')'
      else
         write (*, '(A,A,A,A)') '[FAIL] Fortran H2 consistency: ', trim(why), ' : ', &
            trim(skalaxc_last_error())
      end if
   end function run_h2_consistency_case

   !> @brief Optional arguments reach the library, and failed calls keep valid handles.
   !> @details Each optional argument must change the result it controls: a coarser
   !> grid changes the energy, normalize=0 changes the basis, the batch mode is
   !> reported by the integrator. A failed re-creation must leave an existing valid
   !> handle untouched, and a rejected gradient call must report why.
   integer function run_optional_arguments_case() result(rc)
      real(c_double) :: xyz(6), Ps(4), Pz(4), exc_default, exc_coarse, exc_normalized, exc_raw
      real(c_double) :: VXCs(4), VXCz(4), gradient(6)
      type(skalaxc_grid_settings_t) :: coarse
      type(skalaxc_molecule_t) :: mol
      integer(c_int) :: probe_status
      integer(c_int32_t) :: conservative_mode, aggressive_mode
      type(skalaxc_xc_integrator_t) :: empty_xc
      type(skalaxc_diagnostics_snapshot_t) :: snapshot
#ifndef SKALAXC_HAS_CUDA
      type(skalaxc_runtime_environment_t) :: device_rt
      type(skalaxc_device_runtime_settings_t) :: device_settings
#endif
      logical :: valid
      integer(c_int64_t) :: atoms
      integer(c_int) :: status
      character(len=:), allocatable :: message
      character(len=64) :: why

      rc = 1
      why = 'setup'
      xyz = [-0.7_c_double, 0.2_c_double, 0.1_c_double, &
             0.7_c_double, -0.3_c_double, 0.4_c_double]
      Ps = [0.9_c_double, 0.3_c_double, 0.3_c_double, 0.7_c_double]
      Pz = 0.0_c_double

      why = 'grid settings are not forwarded'
      coarse = skalaxc_grid_settings_default()
      coarse%atomic_grid = skalaxc_atomicgridsize%finegrid
      call h2_evaluate(xyz, .true., Ps, Pz, .false., exc_default, VXCs, VXCz, gradient, status)
      if (status /= SKALAXC_SUCCESS) goto 100
      call h2_evaluate(xyz, .true., Ps, Pz, .false., exc_coarse, VXCs, VXCz, gradient, status, &
                       grid=coarse)
      if (status /= SKALAXC_SUCCESS) goto 100
      if (abs(exc_default - exc_coarse) < 1e-9_c_double) goto 100

      why = 'normalize flag is not forwarded'
      call h2_evaluate(xyz, .true., Ps, Pz, .false., exc_normalized, VXCs, VXCz, gradient, status, &
                       normalize=1_c_int32_t)
      if (status /= SKALAXC_SUCCESS) goto 100
      call h2_evaluate(xyz, .true., Ps, Pz, .false., exc_raw, VXCs, VXCz, gradient, status, &
                       normalize=0_c_int32_t)
      if (status /= SKALAXC_SUCCESS) goto 100
      if (abs(exc_normalized - exc_default) > 1e-10_c_double .or. &
          abs(exc_normalized - exc_raw) < 1e-9_c_double) goto 100

      why = 'domain batch mode is not forwarded'
      call h2_evaluate(xyz, .true., Ps, Pz, .false., exc_default, VXCs, VXCz, gradient, status, &
                       domain_batch_mode=skalaxc_domainbatchmode%conservative, &
                       reported_batch_mode=conservative_mode)
      if (status /= SKALAXC_SUCCESS) goto 100
      call h2_evaluate(xyz, .true., Ps, Pz, .false., exc_default, VXCs, VXCz, gradient, status, &
                       domain_batch_mode=skalaxc_domainbatchmode%aggressive, &
                       reported_batch_mode=aggressive_mode)
      if (status /= SKALAXC_SUCCESS) goto 100
      if (conservative_mode /= int(skalaxc_domainbatchmode%conservative, c_int32_t) .or. &
          aggressive_mode /= int(skalaxc_domainbatchmode%aggressive, c_int32_t)) goto 100

      why = 'a failed re-creation must keep the existing handle'
      status = mol%from_arrays([1_c_int64_t, 1_c_int64_t], xyz)
      if (status /= SKALAXC_SUCCESS) goto 100
      status = mol%from_arrays([1_c_int64_t, 1_c_int64_t], xyz(1:5))
      if (status /= SKALAXC_INVALID_ARGUMENT) goto 100
      atoms = mol%natoms()
      valid = mol%is_valid()
      if (.not. valid .or. atoms /= 2_c_int64_t) goto 100
      status = mol%from_arrays([1_c_int64_t], xyz(1:3))
      if (status /= SKALAXC_SUCCESS) goto 100
      atoms = mol%natoms()
      if (atoms /= 1_c_int64_t) goto 100

      why = 'rejected gradient must report the expected size'
      call h2_evaluate(xyz, .true., Ps, Pz, .false., exc_default, VXCs, VXCz, gradient, status, &
                       probe_status=probe_status, probe_message=message)
      if (status /= SKALAXC_SUCCESS) goto 100
      if (probe_status /= SKALAXC_ERROR .or. index(message, '3*natoms') == 0) goto 100

      why = 'diagnostics snapshot must be zeroed and sized by the caller'
      snapshot%points = 12345_c_int64_t
      snapshot%rank = 7_c_int32_t
      snapshot%timings(1)%last_nanoseconds = 99_c_int64_t
      status = empty_xc%diagnostics(snapshot)
      if (status == SKALAXC_SUCCESS) goto 100
      if (snapshot%struct_size /= int(c_sizeof(snapshot), c_int32_t) .or. &
          snapshot%points /= 0_c_int64_t .or. snapshot%rank /= 0_c_int32_t .or. &
          snapshot%timings(1)%last_nanoseconds /= 0_c_int64_t) goto 100

#ifndef SKALAXC_HAS_CUDA
      why = 'device settings are not forwarded'
      device_settings = skalaxc_device_runtime_settings_default()
#ifdef SKALAXC_HAS_MPI
      status = skalaxc_runtime_environment_create(device_rt, MPI_COMM_WORLD, device_settings)
#else
      status = skalaxc_runtime_environment_create(device_rt, device_settings)
#endif
      message = skalaxc_last_error()
      if (status /= SKALAXC_ERROR .or. index(message, 'CUDA') == 0) goto 100
#endif
      rc = 0

100   continue
      if (rc == 0) then
         write (*, '(A)') '[PASS] Fortran optional arguments and failed re-creation'
      else
         write (*, '(A,A,A,A)') '[FAIL] Fortran optional arguments: ', trim(why), ' : ', &
            trim(skalaxc_last_error())
      end if
   end function run_optional_arguments_case

   !> @brief Ownership of native handles: explicit release, self-move and intrinsic copies.
   integer function run_ownership_case() result(rc)
      type(skalaxc_molecule_t), target :: mol, fresh
      type(skalaxc_molecule_t), pointer :: alias
      type(skalaxc_molecule_t), allocatable :: copy, copies(:)
      integer(c_int) :: status
      integer(c_int64_t) :: atoms, atoms_copy, atoms_copies
      logical :: copy_valid(3), valid
      character(len=64) :: why

      rc = 1
      why = 'setup'
      status = mol%create()
      if (status /= SKALAXC_SUCCESS) goto 100
      status = mol%add_atom(1_c_int64_t, 0.0_c_double, 0.0_c_double, 0.0_c_double)
      if (status /= SKALAXC_SUCCESS) goto 100

      why = 'self move_from must keep the object'
      alias => mol
      call mol%move_from(alias)
      atoms = mol%natoms()
      valid = mol%is_valid()
      if (.not. valid .or. atoms /= 1_c_int64_t) goto 100

      why = 'explicit destroy must be idempotent'
      status = fresh%create()
      if (status /= SKALAXC_SUCCESS) goto 100
      call fresh%destroy()
      call fresh%destroy()
      atoms = fresh%natoms()
      valid = fresh%is_valid()
      if (valid .or. atoms /= -1_c_int64_t) goto 100

      why = 'copy made by allocate(source=) must not free twice'
      allocate (copy, source=mol)
      allocate (copies(2), source=mol)
      call mol%destroy()
      ! The native object is gone, so every copy must report that instead of
      ! reading freed memory.
      copy_valid = [copy%is_valid(), copies(1)%is_valid(), copies(2)%is_valid()]
      if (any(copy_valid)) goto 100
      atoms_copy = copy%natoms()
      atoms_copies = copies(2)%natoms()
      if (atoms_copy /= -1_c_int64_t .or. atoms_copies /= -1_c_int64_t) goto 100
      deallocate (copy)
      deallocate (copies)

      why = 'releasing through a copy must invalidate the original'
      status = mol%create()
      if (status /= SKALAXC_SUCCESS) goto 100
      allocate (copy, source=mol)
      deallocate (copy)
      atoms = mol%natoms()
      valid = mol%is_valid()
      if (valid .or. atoms /= -1_c_int64_t) goto 100

      why = 'move_from onto a copy sharing ownership must keep both'
      status = mol%create()
      if (status /= SKALAXC_SUCCESS) goto 100
      allocate (copy, source=mol)
      call copy%move_from(mol)
      copy_valid(1) = mol%is_valid()
      copy_valid(2) = copy%is_valid()
      if (.not. copy_valid(1) .or. .not. copy_valid(2)) goto 100
      deallocate (copy)
      valid = mol%is_valid()
      if (valid) goto 100
      rc = 0

100   continue
      if (rc == 0) then
         write (*, '(A)') '[PASS] Fortran handle ownership (release, self-move, copies)'
      else
         write (*, '(A,A)') '[FAIL] Fortran handle ownership: ', trim(why)
      end if
   end function run_ownership_case

#ifdef SKALAXC_HAS_MPI
   !> @brief A bad array on one rank must fail the collective evaluation on every rank.
   !> @details Rank 1 passes a too-short matrix while the other ranks pass valid
   !> ones. If the binding returned before the collective, the other ranks would
   !> wait for rank 1 and this test would time out.
   integer function run_mpi_collective_case() result(rc)
      type(skalaxc_runtime_environment_t) :: rt
      type(skalaxc_molecule_t)            :: mol
      type(skalaxc_basisset_t)            :: basis
      type(skalaxc_molgrid_t)             :: mg
      type(skalaxc_load_balancer_t)       :: lb
      type(skalaxc_molecular_weights_t)   :: mw
      type(skalaxc_functional_t)          :: func
      type(skalaxc_xc_integrator_t)       :: xc
      real(c_double) :: xyz(6), exponents(3), coefficients(3)
      real(c_double) :: Ps(4), Pz(4), VXCs(4), VXCz(4), gradient(6), exc, short_matrix(3)
      real(c_double) :: exc_min, exc_max
      integer(c_int) :: status, vxc_status, grad_status, follow_up
      integer :: rank, size_, mpi_error, local_ok, all_ok

      rc = 1
      call MPI_Comm_rank(MPI_COMM_WORLD, rank, mpi_error)
      call MPI_Comm_size(MPI_COMM_WORLD, size_, mpi_error)
      if (size_ < 2) then
         rc = 0
         write (*, '(A)') '[PASS] Fortran MPI collective case skipped (single rank)'
         return
      end if
      xyz = [-0.7_c_double, 0.0_c_double, 0.0_c_double, &
             0.7_c_double, 0.0_c_double, 0.0_c_double]
      exponents = [3.42525091_c_double, 0.62391373_c_double, 0.16885540_c_double]
      coefficients = [0.15432897_c_double, 0.53532814_c_double, 0.44463454_c_double]
      Ps = 0.5_c_double
      Pz = 0.0_c_double
      short_matrix = 0.5_c_double
      local_ok = 0
      status = skalaxc_runtime_environment_create(rt, MPI_COMM_WORLD)
      if (status == SKALAXC_SUCCESS) status = mol%from_arrays([1_c_int64_t, 1_c_int64_t], xyz)
      if (status == SKALAXC_SUCCESS) status = basis%from_arrays( &
                                              [0_c_int32_t, 0_c_int32_t], [0_c_int32_t, 0_c_int32_t], &
                                              xyz, [3_c_int32_t, 3_c_int32_t], &
                                              [exponents, exponents], [coefficients, coefficients])
      if (status == SKALAXC_SUCCESS) status = mg%create_default(mol)
      if (status == SKALAXC_SUCCESS) status = lb%create(skalaxc_executionspace%host, rt, mol, mg, basis)
      if (status == SKALAXC_SUCCESS) status = mw%create(skalaxc_executionspace%host, skalaxc_xcweightalg%ssf)
      if (status == SKALAXC_SUCCESS) status = mw%modify_weights(lb)
      if (status == SKALAXC_SUCCESS) status = func%create('LDA')
      if (status == SKALAXC_SUCCESS) status = xc%create(skalaxc_executionspace%host, func, lb)
      ! Every rank must agree that setup worked before any collective call, or a
      ! rank that failed would leave the others waiting.
      local_ok = merge(1, 0, status == SKALAXC_SUCCESS)
      call MPI_Allreduce(local_ok, all_ok, 1, MPI_INTEGER, MPI_MIN, MPI_COMM_WORLD, mpi_error)
      exc = 0.0_c_double
      local_ok = 0
      if (all_ok == 1) then
         if (rank == 1) then
            vxc_status = xc%eval_exc_vxc_uks(short_matrix, Pz, VXCs, VXCz, exc)
            grad_status = xc%eval_exc_grad_uks(Ps, Pz, gradient(1:5))
         else
            vxc_status = xc%eval_exc_vxc_uks(Ps, Pz, VXCs, VXCz, exc)
            grad_status = xc%eval_exc_grad_uks(Ps, Pz, gradient)
         end if
         follow_up = xc%eval_exc_vxc_uks(Ps, Pz, VXCs, VXCz, exc)
         if (vxc_status == SKALAXC_ERROR .and. grad_status == SKALAXC_ERROR .and. &
             follow_up == SKALAXC_SUCCESS) local_ok = 1
      end if
      call MPI_Allreduce(local_ok, all_ok, 1, MPI_INTEGER, MPI_MIN, MPI_COMM_WORLD, mpi_error)
      call MPI_Allreduce(exc, exc_min, 1, MPI_DOUBLE_PRECISION, MPI_MIN, MPI_COMM_WORLD, mpi_error)
      call MPI_Allreduce(exc, exc_max, 1, MPI_DOUBLE_PRECISION, MPI_MAX, MPI_COMM_WORLD, mpi_error)
      if (all_ok == 1 .and. abs(exc_max - exc_min) <= 1.0e-12_c_double) rc = 0
      if (rc == 0) then
         if (rank == 0) write (*, '(A)') '[PASS] Fortran MPI collective failure on every rank'
      else
         write (*, '(A,I0,A,A)') '[FAIL] Fortran MPI collective failure, rank ', rank, ' : ', &
            trim(skalaxc_last_error())
      end if
   end function run_mpi_collective_case
#endif

   !> @brief Build the full pipeline for one fixture.
   subroutine build(path, model, rt, mol, basis, mg, lb, mw, func, xc, status, &
                    execution_space, timing_settings)
      character(len=*), intent(in)                       :: path, model
      type(skalaxc_runtime_environment_t), intent(inout) :: rt
      type(skalaxc_molecule_t), intent(inout)            :: mol
      type(skalaxc_basisset_t), intent(inout)            :: basis
      type(skalaxc_molgrid_t), intent(inout)             :: mg
      type(skalaxc_load_balancer_t), intent(inout)       :: lb
      type(skalaxc_molecular_weights_t), intent(inout)   :: mw
      type(skalaxc_functional_t), intent(inout)          :: func
      type(skalaxc_xc_integrator_t), intent(inout)       :: xc
      integer(c_int), intent(out)                        :: status
      integer(c_int), intent(in), optional               :: execution_space
      type(skalaxc_timing_settings_t), intent(in), optional :: timing_settings
      integer(c_int) :: backend
      type(skalaxc_device_runtime_settings_t) :: device_settings

      backend = skalaxc_executionspace%host
      if (present(execution_space)) backend = execution_space

#ifdef SKALAXC_HAS_MPI
      if (backend == skalaxc_executionspace%device) then
         device_settings = skalaxc_device_runtime_settings_default()
         status = skalaxc_runtime_environment_create(rt, MPI_COMM_WORLD, &
                                                     device_settings)
      else
         status = skalaxc_runtime_environment_create(rt, MPI_COMM_WORLD)
      end if
#else
      if (backend == skalaxc_executionspace%device) then
         device_settings = skalaxc_device_runtime_settings_default()
         status = skalaxc_runtime_environment_create(rt, device_settings)
      else
         status = skalaxc_runtime_environment_create(rt)
      end if
#endif
      if (status /= SKALAXC_SUCCESS) return
      status = mol%from_hdf5(path, '/MOLECULE')
      if (status /= SKALAXC_SUCCESS) return
      status = basis%from_hdf5(path, '/BASIS')
      if (status /= SKALAXC_SUCCESS) return
      status = mg%create_default(mol)
      if (status /= SKALAXC_SUCCESS) return
      status = lb%create(backend, rt, mol, mg, basis)
      if (status /= SKALAXC_SUCCESS) return
      status = mw%create(backend, skalaxc_xcweightalg%ssf)
      if (status /= SKALAXC_SUCCESS) return
      status = mw%modify_weights(lb)
      if (status /= SKALAXC_SUCCESS) return
      status = func%create(model)
      if (status /= SKALAXC_SUCCESS) return
      if (present(timing_settings)) then
         status = xc%create(backend, func, lb, timing_settings=timing_settings)
      else
         status = xc%create(backend, func, lb)
      end if
   end subroutine build

   !> @brief Read a double dataset into a flat buffer. Returns .true. on success.
   logical function read_dset(file_id, name, buf, dims)
      integer(hid_t), intent(in)   :: file_id
      character(len=*), intent(in) :: name
      real(c_double), intent(out)  :: buf(:)
      integer(hsize_t), intent(in) :: dims(1)
      integer(hid_t) :: dset_id
      integer :: e, close_error
      read_dset = .false.
      call h5dopen_f(file_id, name, dset_id, e)
      if (e /= 0) return
      call h5dread_f(dset_id, H5T_NATIVE_DOUBLE, buf, dims, e)
      call h5dclose_f(dset_id, close_error)
      read_dset = (e == 0 .and. close_error == 0)
   end function read_dset

   !> @brief Evaluate one EXC/VXC reference case. Returns 0 on pass, 1 on fail.
   integer function run_case(path, model, name, execution_space, &
                             enable_diagnostics) result(rc)
      character(len=*), intent(in) :: path, model, name
      integer(c_int), intent(in), optional :: execution_space
      logical, intent(in), optional :: enable_diagnostics
      type(skalaxc_runtime_environment_t) :: rt
      type(skalaxc_molecule_t)            :: mol
      type(skalaxc_basisset_t)            :: basis
      type(skalaxc_molgrid_t)             :: mg
      type(skalaxc_load_balancer_t)       :: lb
      type(skalaxc_molecular_weights_t)   :: mw
      type(skalaxc_functional_t)          :: func
      type(skalaxc_xc_integrator_t)       :: xc
      real(c_double), allocatable :: Ps(:), Pz(:), VXCs(:), VXCz(:), one(:)
      real(c_double), allocatable :: VXCs_ref(:), VXCz_ref(:)
      real(c_double) :: exc, exc_ref, rel_err, denom, sym_err, d
      real(c_double) :: vxcs_error, vxcz_error
      integer(c_int) :: status
      integer(c_int64_t) :: nbf, n2, i, j
      integer(hid_t) :: file_id
      integer :: e
      logical :: ok, active_rank, idle_rank
      logical :: timing_enabled
      type(skalaxc_timing_settings_t) :: timing_settings
      type(skalaxc_diagnostics_snapshot_t) :: diagnostics

      rc = 1
      timing_enabled = .false.
      if (present(enable_diagnostics)) timing_enabled = enable_diagnostics
      if (timing_enabled) then
         timing_settings = skalaxc_timing_settings_default()
         call build(path, model, rt, mol, basis, mg, lb, mw, func, xc, status, &
                    execution_space, timing_settings)
      else
         call build(path, model, rt, mol, basis, mg, lb, mw, func, xc, status, &
                    execution_space)
      end if
      if (status /= SKALAXC_SUCCESS) then
         write (*, '(A,A,A,A)') '[FAIL] ', trim(name), ' : build failed: ', &
            trim(skalaxc_last_error())
         return
      end if

      nbf = xc%nbf()
      if (nbf <= 0) then
         write (*, '(A,A,A)') '[FAIL] ', trim(name), ' : nbf <= 0'
         return
      end if
      n2 = nbf*nbf
      allocate (Ps(n2), Pz(n2), VXCs(n2), VXCz(n2), one(1), &
                VXCs_ref(n2), VXCz_ref(n2))
      exc = ieee_value(0.0_c_double, ieee_quiet_nan)
      VXCs = exc
      VXCz = exc

      call h5fopen_f(path, H5F_ACC_RDONLY_F, file_id, e)
      ok = (e == 0)
      if (ok) ok = read_dset(file_id, '/DENSITY_SCALAR', Ps, [int(n2, hsize_t)])
      if (ok) ok = read_dset(file_id, '/DENSITY_Z', Pz, [int(n2, hsize_t)])
      if (ok) ok = read_dset(file_id, '/VXC_SCALAR', VXCs_ref, [int(n2, hsize_t)])
      if (ok) ok = read_dset(file_id, '/VXC_Z', VXCz_ref, [int(n2, hsize_t)])
      if (ok) ok = read_dset(file_id, '/EXC', one, [1_hsize_t])
      if (e == 0) call h5fclose_f(file_id, e)
      if (.not. ok) then
         write (*, '(A,A,A)') '[FAIL] ', trim(name), ' : HDF5 read failed'
         return
      end if
      exc_ref = one(1)

      status = xc%eval_exc_vxc_uks(Ps, Pz, VXCs, VXCz, exc)
      if (status /= SKALAXC_SUCCESS) then
         write (*, '(A,A,A,A)') '[FAIL] ', trim(name), ' : eval failed: ', &
            trim(skalaxc_last_error())
         return
      end if

      if (.not. ieee_is_finite(exc) .or. .not. ieee_is_finite(exc_ref) .or. &
          .not. all(ieee_is_finite(VXCs)) .or. &
          .not. all(ieee_is_finite(VXCz)) .or. &
          .not. all(ieee_is_finite(VXCs_ref)) .or. &
          .not. all(ieee_is_finite(VXCz_ref))) then
         write (*, '(A,A,A)') '[FAIL] ', trim(name), &
            ' : non-finite energy, potential, or reference'
         return
      end if
      vxcs_error = sqrt(sum((VXCs - VXCs_ref)**2))/real(nbf, c_double)
      vxcz_error = sqrt(sum((VXCz - VXCz_ref)**2))/real(nbf, c_double)

      if (timing_enabled) then
         status = xc%diagnostics(diagnostics)
         active_rank = diagnostics%tasks > 0_c_int64_t .and. &
                       diagnostics%points > 0_c_int64_t .and. &
                       diagnostics%local_atoms == 1_c_int64_t .and. &
                       diagnostics%configured_model_batches == 1_c_int64_t .and. &
                       diagnostics%task_points_min > 0_c_int64_t .and. &
                       diagnostics%task_points_max > 0_c_int64_t .and. &
                       diagnostics%model_batches == 1_c_int64_t .and. &
                       diagnostics%domains == 1_c_int64_t .and. &
                       diagnostics%timings(skalaxc_timing_model_forward)%status == &
                       skalaxc_timingstatus_complete .and. &
                       diagnostics%timings(skalaxc_timing_model_forward)%call_count == &
                       1_c_int64_t
         idle_rank = diagnostics%tasks == 0_c_int64_t .and. &
                     diagnostics%points == 0_c_int64_t .and. &
                     diagnostics%local_atoms == 0_c_int64_t .and. &
                     diagnostics%configured_model_batches == 0_c_int64_t .and. &
                     diagnostics%task_points_min == 0_c_int64_t .and. &
                     diagnostics%task_points_max == 0_c_int64_t .and. &
                     diagnostics%model_batches == 0_c_int64_t .and. &
                     diagnostics%domains == 0_c_int64_t .and. &
                     diagnostics%timings(skalaxc_timing_model_forward)%status == &
                     skalaxc_timingstatus_unavailable .and. &
                     diagnostics%timings(skalaxc_timing_model_forward)%call_count == &
                     0_c_int64_t
         if (status /= SKALAXC_SUCCESS .or. &
             diagnostics%communicator_size < 1_c_int32_t .or. &
             diagnostics%device_id /= -1_c_int32_t .or. &
             diagnostics%openmp_threads < 1_c_int32_t .or. &
             diagnostics%exc_vxc_calls /= 1_c_int64_t .or. &
             (.not. active_rank .and. .not. idle_rank) .or. &
             diagnostics%timings(skalaxc_timing_total_exc_vxc)%call_count /= &
             1_c_int64_t) return
         status = xc%reset_diagnostics()
         if (status /= SKALAXC_SUCCESS) return
         status = xc%diagnostics(diagnostics)
         if (status /= SKALAXC_SUCCESS .or. &
             diagnostics%exc_vxc_calls /= 0_c_int64_t .or. &
             diagnostics%model_batches /= 0_c_int64_t .or. &
             diagnostics%domains /= 0_c_int64_t .or. &
             diagnostics%configured_model_batches /= &
             merge(1_c_int64_t, 0_c_int64_t, &
                   diagnostics%tasks > 0_c_int64_t) .or. &
             .not. ((diagnostics%tasks > 0_c_int64_t .and. &
                     diagnostics%points > 0_c_int64_t) .or. &
                    (diagnostics%tasks == 0_c_int64_t .and. &
                     diagnostics%points == 0_c_int64_t)) .or. &
             diagnostics%timings(skalaxc_timing_model_load)%call_count /= &
             1_c_int64_t .or. &
             diagnostics%timings(skalaxc_timing_model_forward)%status /= &
             skalaxc_timingstatus_unavailable) return
      end if

      sym_err = 0.0_c_double
      do j = 1, nbf
         do i = 1, nbf
            d = abs(VXCs((j - 1)*nbf + i) - VXCs((i - 1)*nbf + j))
            if (d > sym_err) sym_err = d
            d = abs(VXCz((j - 1)*nbf + i) - VXCz((i - 1)*nbf + j))
            if (d > sym_err) sym_err = d
         end do
      end do

      denom = max(1.0_c_double, abs(exc_ref))
      rel_err = abs(exc - exc_ref)/denom

      if (rel_err < 1e-5_c_double .and. sym_err < 1e-10_c_double .and. &
          vxcs_error < 1e-7_c_double .and. vxcz_error < 1e-10_c_double) then
         write (*, '(A,A,A,I0,A,ES20.10,4(A,ES10.2))') '[PASS] ', &
            trim(name), ' : nbf=', nbf, ' EXC=', exc, ' rel=', rel_err, &
            ' sym=', sym_err, ' vxcs=', vxcs_error, ' vxcz=', vxcz_error
         rc = 0
      else
         write (*, '(A,A,A,ES20.10,4(A,ES10.2))') '[FAIL] ', trim(name), &
            ' : EXC=', exc, ' rel=', rel_err, ' sym=', sym_err, &
            ' vxcs=', vxcs_error, ' vxcz=', vxcz_error
      end if

   end function run_case

   !> @brief Evaluate the H2O2 gradient case. Returns 0 on pass, 1 on fail.
   integer function run_gradient_case(path, model, execution_space, name) result(rc)
      character(len=*), intent(in) :: path, model, name
      integer(c_int), intent(in) :: execution_space
      type(skalaxc_runtime_environment_t) :: rt
      type(skalaxc_molecule_t)            :: mol
      type(skalaxc_basisset_t)            :: basis
      type(skalaxc_molgrid_t)             :: mg
      type(skalaxc_load_balancer_t)       :: lb
      type(skalaxc_molecular_weights_t)   :: mw
      type(skalaxc_functional_t)          :: func
      type(skalaxc_xc_integrator_t)       :: xc
      real(c_double), allocatable :: Ps(:), Pz(:), gradient(:)
      real(c_double) :: squared_norm, translation(3)
      integer(c_int) :: status
      integer(c_int64_t) :: nbf, natoms, n2, i
      integer(hid_t) :: file_id
      integer :: e
      logical :: ok

      rc = 1
      call build(path, model, rt, mol, basis, mg, lb, mw, func, xc, status, &
                 execution_space)
      if (status /= SKALAXC_SUCCESS) then
         write (*, '(A,A,A)') '[FAIL] ', trim(name), ' : build failed: '// &
            trim(skalaxc_last_error())
         return
      end if

      nbf = xc%nbf()
      natoms = xc%natoms()
      n2 = nbf*nbf
      allocate (Ps(n2), Pz(n2), gradient(3*natoms))
      Pz = 0.0_c_double

      call h5fopen_f(path, H5F_ACC_RDONLY_F, file_id, e)
      ok = (e == 0)
      if (ok) ok = read_dset(file_id, '/DENSITY', Ps, [int(n2, hsize_t)])
      if (e == 0) call h5fclose_f(file_id, e)
      if (.not. ok) then
         write (*, '(A,A,A)') '[FAIL] ', trim(name), ' : HDF5 read failed'
         return
      end if

      status = xc%eval_exc_grad_uks(Ps, Pz, gradient)
      if (status /= SKALAXC_SUCCESS) then
         write (*, '(A,A,A)') '[FAIL] ', trim(name), ' : eval failed: '// &
            trim(skalaxc_last_error())
         return
      end if

      squared_norm = 0.0_c_double
      translation = 0.0_c_double
      do i = 1, 3*natoms
         if (.not. ieee_is_finite(gradient(i))) then
            return
         end if
         squared_norm = squared_norm + gradient(i)*gradient(i)
         translation(int(mod(i - 1, 3_c_int64_t)) + 1) = &
            translation(int(mod(i - 1, 3_c_int64_t)) + 1) + gradient(i)
      end do

      if (squared_norm > 1e-6_c_double .and. abs(translation(1)) < 1e-10_c_double &
          .and. abs(translation(2)) < 1e-10_c_double &
          .and. abs(translation(3)) < 1e-10_c_double) then
         write (*, '(A,A,A,I0,A,ES20.10)') &
            '[PASS] ', trim(name), ' : natoms=', natoms, &
            ' squared_norm=', squared_norm
         rc = 0
      else
         write (*, '(A,A,A)') '[FAIL] ', trim(name), &
            ' : validation failed'
      end if

   end function run_gradient_case

end program skalaxc_fortran_test
