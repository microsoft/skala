cmake_minimum_required(VERSION 3.21 FATAL_ERROR)
# A project that enables only C, to check the documented C-only consumer path.
project(SkalaXCInstalledCOnlyConsumer LANGUAGES C)
find_package(SkalaXC REQUIRED CONFIG COMPONENTS C)
enable_testing()

add_executable(installed_consumer_c_only ../installed/consumer.c)
target_link_libraries(installed_consumer_c_only PRIVATE SkalaXC::skalaxc)
add_test(NAME installed_consumer_c_only COMMAND installed_consumer_c_only)
set_tests_properties(installed_consumer_c_only PROPERTIES
  ENVIRONMENT "SKALAXC_MODEL_PATH=${SkalaXC_MODEL_DIR}")
