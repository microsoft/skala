#include "skala_model.hpp"

#include "exceptions.hpp"
#include "host/mpi_wrapper.hpp"
#include "host/skala_util.hpp"

#include <caffe2/serialize/in_memory_adapter.h>
#include <gauxc/runtime_environment.hpp>
#include <nlohmann/json.hpp>
#include <skalaxc/skalaxc_config.hpp>

#if defined(SKALAXC_MODEL_PATH_INSTALL_RELATIVE) && \
    (defined(__unix__) || defined(__APPLE__))
#include <dlfcn.h>
#define SKALAXC_HAS_LIBRARY_RELATIVE_MODELS 1
#endif

#include <algorithm>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

namespace SkalaXC {

namespace detail {

std::string resolve_model_path(const std::string& model,
                               const std::filesystem::path& model_directory) {
  if (model == "SKALA")
    detail::throw_error(
        "To use the Skala functional, specify a local checkpoint path.");

  // Named models resolve only from the model directory. Checking the working
  // directory first would let a stray file named e.g. "PBE" replace the
  // trusted checkpoint (and .fun files are executable TorchScript).
  std::filesystem::path filename = model;
  const bool is_alias = model == "PBE" || model == "TPSS" || model == "LDA";
  if (model == "PBE") filename = "pbe.fun";
  if (model == "TPSS") filename = "tpss.fun";
  if (model == "LDA") filename = "ldax.fun";

  if (!is_alias && std::filesystem::exists(model)) return model;

  const auto candidate = model_directory / filename;
  if (std::filesystem::exists(candidate)) return candidate.string();

  detail::throw_error(
      std::format("Model {} not found at {}", model, candidate.string()));
}

}  // namespace detail

namespace {

#ifdef SKALAXC_HAS_LIBRARY_RELATIVE_MODELS
// A relative dli_fname (e.g. from a relative RPATH) is only meaningful against
// the working directory at load time, so resolve it during static
// initialization, before application code can change directory.
std::filesystem::path loaded_library_path() {
  Dl_info info;
  if (dladdr(reinterpret_cast<const void*>(&loaded_library_path), &info) ==
          0 ||
      info.dli_fname == nullptr)
    return {};
  std::error_code error;
  auto loaded = std::filesystem::absolute(info.dli_fname, error);
  return error ? std::filesystem::path{} : loaded;
}

const std::filesystem::path library_path_at_load = loaded_library_path();
#endif

// Model directories to try, in order. Relative to this shared library so that
// a moved install tree keeps working: the real file location first (a symlink
// to the library can sit in a directory with its own, unrelated models), then
// where it was loaded from. The build-time absolute path is only the fallback
// when neither exists.
std::vector<std::filesystem::path> installed_model_directories() {
  std::vector<std::filesystem::path> directories;
#ifdef SKALAXC_HAS_LIBRARY_RELATIVE_MODELS
  if (!library_path_at_load.empty()) {
    std::error_code error;
    const auto real = std::filesystem::weakly_canonical(library_path_at_load,
                                                        error);
    std::vector<std::filesystem::path> libraries;
    if (!error) libraries.push_back(real);
    libraries.push_back(library_path_at_load);
    for (const auto& library : libraries) {
      const auto candidate = (library.parent_path() /
                              SKALAXC_MODEL_PATH_INSTALL_RELATIVE)
                                 .lexically_normal();
      std::error_code directory_error;
      if (std::filesystem::is_directory(candidate, directory_error) &&
          !directory_error &&
          std::find(directories.begin(), directories.end(), candidate) ==
              directories.end())
        directories.push_back(candidate);
    }
  }
#endif
  if (directories.empty()) directories.emplace_back(SKALAXC_MODEL_PATH_INSTALL);
  return directories;
}

std::string read_model_archive(const std::string& model) {
  const char* model_path_override = std::getenv("SKALAXC_MODEL_PATH");
  std::vector<std::filesystem::path> directories;
  if (model_path_override != nullptr && model_path_override[0] != '\0')
    directories.emplace_back(model_path_override);
  else
    directories = installed_model_directories();

  std::string path;
  std::exception_ptr first_error;
  for (const auto& directory : directories) {
    try {
      path = detail::resolve_model_path(model, directory);
      first_error = nullptr;
      break;
    } catch (...) {
      if (!first_error) first_error = std::current_exception();
    }
  }
  if (first_error) std::rethrow_exception(first_error);
  std::ifstream input(path, std::ios::binary);
  if (!input)
    detail::throw_error(std::format("Unable to open model archive {}", path));

  std::string archive((std::istreambuf_iterator<char>(input)),
                      std::istreambuf_iterator<char>());
  if (input.bad())
    detail::throw_error(std::format("Unable to read model archive {}", path));
  return archive;
}

std::string broadcast_model_archive(const std::string& model,
                                    const GauXC::RuntimeEnvironment& runtime) {
  std::string archive;
  std::string read_error;
  if (runtime.comm_rank() == 0) {
    try {
      archive = read_model_archive(model);
    } catch (const std::exception& error) {
      read_error = error.what();
    } catch (...) {
      read_error = "unknown model archive read error";
    }
  }

  mpi::broadcast_string(read_error, runtime);
  if (!read_error.empty())
    detail::throw_error(std::format(
        "Runtime rank 0 could not read the Skala model: {}", read_error));
  mpi::broadcast_string(archive, runtime);
  return archive;
}

}  // namespace

/** @brief Private TorchScript module, metadata, and callable model method. */
struct SkalaModel::Impl {
  Impl(const std::string& archive, const c10::Device& device) {
    torch::jit::ExtraFilesMap extra_files{{"features", ""},
                                          {"protocol_version", ""}};
    try {
      if (archive.size() >
          static_cast<std::size_t>(std::numeric_limits<off_t>::max()))
        detail::throw_error("Skala model archive exceeds LibTorch limits");
      auto adapter = std::make_shared<caffe2::serialize::MemoryReadAdapter>(
          archive.data(), static_cast<off_t>(archive.size()));
      module = torch::jit::load(adapter, device, extra_files);
    } catch (const c10::Error& error) {
      detail::throw_error(std::format("error loading skala model: {}",
                                      error.what_without_backtrace()));
    }

    const auto version =
        nlohmann::json::parse(extra_files.at("protocol_version")).get<int>();
    if (version != 2)
      detail::throw_error(
          std::format("Unsupported protocol version {}", version));

    const auto features = nlohmann::json::parse(extra_files.at("features"));
    if (!features.is_array()) detail::throw_error("features is not an array");

    for (const auto& feature : features) {
      if (!feature.is_string()) detail::throw_error("feature is not a string");
      feature_keys.push_back(feature.get<std::string>());
    }
    if (feature_keys.empty())
      detail::throw_error("No feature keys found in model");

    for (const auto& key : feature_keys) {
      if (!reverse_feat_map().contains(key))
        detail::throw_error(
            std::format("Feature Key Required Not Implemented: {}", key));
      if (key == feat_map().at(SKALA_FEATURE::TAU)) is_mgga = true;
      if (key == feat_map().at(SKALA_FEATURE::DDEN)) is_gga = true;
    }
    if (is_mgga && !is_gga)
      detail::throw_error(
          "Models requesting 'kin' must also declare 'grad'; "
          "kinetic-only models are not currently supported");
    if (is_mgga) is_gga = false;

    module.eval();
    for (auto parameter : module.parameters())
      parameter.set_requires_grad(false);
    energy_func = module.find_method("get_exc");
    if (!energy_func)
      detail::throw_error(
          "Model archive does not define the required get_exc method");
  }

  torch::jit::script::Module module;
  std::optional<torch::jit::Method> energy_func;
  std::vector<std::string> feature_keys;
  bool is_gga = false;
  bool is_mgga = false;
};

SkalaModel::SkalaModel(const std::string& model, c10::Device device)
    : pimpl_(std::make_unique<Impl>(read_model_archive(model), device)) {}

SkalaModel::SkalaModel(const std::string& model,
                       const GauXC::RuntimeEnvironment& runtime,
                       c10::Device device)
    : pimpl_(std::make_unique<Impl>(broadcast_model_archive(model, runtime),
                                    device)) {}

SkalaModel::~SkalaModel() noexcept = default;

const torch::jit::Method& SkalaModel::energy_function() const {
  if (!pimpl_->energy_func)
    detail::throw_error("Model integrated-energy function is not initialized");
  return *pimpl_->energy_func;
}

const std::vector<std::string>& SkalaModel::feature_keys() const noexcept {
  return pimpl_->feature_keys;
}

bool SkalaModel::is_gga() const noexcept { return pimpl_->is_gga; }

bool SkalaModel::is_mgga() const noexcept { return pimpl_->is_mgga; }

}  // namespace SkalaXC