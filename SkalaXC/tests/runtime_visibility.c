#ifdef __linux__
#define _GNU_SOURCE
#endif
#include <dlfcn.h>
#include <stdio.h>
#include <string.h>

static void* load(const char* path, int scope) {
  void* handle = dlopen(path, RTLD_NOW | scope);
  if (!handle) fprintf(stderr, "Cannot load %s: %s\n", path, dlerror());
  return handle;
}

static int check_symbols(void* skala, void* host) {
  const char* symbols[] = {"gauxc_molecule_new", "xc_func_init",
                           "gg_collocation"};
  for (size_t i = 0; i < sizeof(symbols) / sizeof(symbols[0]); ++i) {
    void* expected = host ? dlsym(host, symbols[i]) : NULL;
    if (host && !expected) {
      fprintf(stderr, "Missing host symbol: %s\n", symbols[i]);
      return 1;
    }
    if (dlsym(skala, symbols[i]) ||
        dlsym(RTLD_DEFAULT, symbols[i]) != expected) {
      fprintf(stderr, "SkalaXC exposes or overrides %s\n", symbols[i]);
      return 1;
    }
  }
  return 0;
}

int main(int argc, char** argv) {
  if (argc < 3 || argc > 4) return 1;
  const int host_first = strcmp(argv[2], "host-first") == 0;
  const int local = strcmp(argv[2], "local") == 0;
  if (argc == 3 ? !local && strcmp(argv[2], "global")
                : !host_first && strcmp(argv[2], "skala-first")) {
    fprintf(stderr, "Invalid load order: %s\n", argv[2]);
    return 1;
  }
  void* host = NULL;
  if (host_first) {
    host = load(argv[3], RTLD_GLOBAL);
    if (!host) return 1;
  }
  void* skala = load(argv[1], local ? RTLD_LOCAL : RTLD_GLOBAL);
  if (!skala) return 1;
  if (!dlsym(skala, "skalaxc_version")) {
    fprintf(stderr, "Missing SkalaXC API: %s\n", dlerror());
    return 1;
  }
  if (check_symbols(skala, host)) return 1;
  if (argc == 4 && !host_first) {
    host = load(argv[3], RTLD_GLOBAL);
    if (!host) return 1;
    return check_symbols(skala, host);
  }
  return 0;
}
