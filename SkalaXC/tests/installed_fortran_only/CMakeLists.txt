cmake_minimum_required(VERSION 3.21 FATAL_ERROR)
# A project that enables only Fortran, to check the documented Fortran consumer path.
project(SkalaXCInstalledFortranOnlyConsumer LANGUAGES Fortran)
find_package(SkalaXC REQUIRED CONFIG COMPONENTS Fortran)
enable_testing()

add_executable(installed_consumer_fortran_only ../installed/consumer.F90)
set_source_files_properties(../installed/consumer.F90 PROPERTIES Fortran_PREPROCESS ON)
if(SkalaXC_MPI_ENABLED)
  target_compile_definitions(installed_consumer_fortran_only PRIVATE SKALAXC_HAS_MPI)
endif()
target_link_libraries(installed_consumer_fortran_only PRIVATE SkalaXC::skalaxc_fortran)
add_test(NAME installed_consumer_fortran_only COMMAND installed_consumer_fortran_only)
set_tests_properties(installed_consumer_fortran_only PROPERTIES
  ENVIRONMENT "SKALAXC_MODEL_PATH=${SkalaXC_MODEL_DIR}")
