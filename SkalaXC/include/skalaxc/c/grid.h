/**
 * @file
 * @brief SkalaXC C API: molecular integration-grid settings.
 *
 * Part of the public C API; include <skalaxc/skalaxc.h> to get the whole API.
 */
#pragma once

#include <stdint.h>

#include <skalaxc/c/enums.h>
#include <skalaxc/skalaxc_export.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Molecular integration-grid parameters.
 *
 * Settings for the preset-based default molecular-grid factory.
 * For explicit point counts use skalaxc_molgrid_create_default_with_sizes().
 * Initialize with
 * skalaxc_grid_settings_default() (do NOT zero-initialize: the defaults are not
 * all zero), then override individual fields. Passing NULL to
 * skalaxc_molgrid_create_default selects the built-in preset.
 */
typedef struct {
  int32_t pruning;      ///< Pruning scheme, a SkalaXC_PruningScheme value
  int64_t batch_size;   ///< Grid-point batch size (> 0)
  int32_t radial_quad;  ///< Radial quadrature, a SkalaXC_RadialQuad value
  int32_t atomic_grid;  ///< Atomic grid size, a SkalaXC_AtomicGridSizeDefault
} skalaxc_grid_settings_t;

/**
 * @brief Initialize settings with the SkalaXC built-in preset.
 *
 * The preset is: unpruned, batch size 512, Mura-Knowles radial quadrature,
 * ultrafine atomic grid. No-op if settings is NULL.
 * @param settings Output grid settings to populate.
 */
void skalaxc_grid_settings_default(skalaxc_grid_settings_t* settings)
    SKALAXC_EXPORT;

#ifdef __cplusplus
}  // extern "C"
#endif
