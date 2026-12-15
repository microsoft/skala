/**
 * @file
 * @brief SkalaXC C API: molecular integration-grid handle.
 *
 * Mirrors SkalaXC::MolGrid / SkalaXC::MolGridFactory. Part of the public C API;
 * include <skalaxc/skalaxc.h> to get the whole API.
 */
#pragma once

#include <skalaxc/c/grid.h>
#include <skalaxc/c/molecule.h>
#include <skalaxc/c/status.h>
#include <skalaxc/skalaxc_export.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Opaque molecular-grid handle (mirrors SkalaXC::MolGrid).
 */
typedef struct skalaxc_molgrid* skalaxc_molgrid_t;

/**
 * @brief Create a default molecular grid for a molecule.
 * @param mol Molecule handle.
 * @param grid Grid settings, or NULL for the built-in preset.
 * @param out Output owning handle on success (free with
 *            skalaxc_molgrid_destroy).
 * @return SKALAXC_SUCCESS on success, or an error status.
 */
skalaxc_status_t skalaxc_molgrid_create_default(
    skalaxc_molecule_t mol, const skalaxc_grid_settings_t* grid,
    skalaxc_molgrid_t* out) SKALAXC_EXPORT;

/**
 * @brief Create a molecular grid using point counts instead of a preset.
 * @param mol Molecule handle.
 * @param pruning Pruning scheme, a SkalaXC_PruningScheme value.
 * @param batch_size Grid-point batch size (> 0).
 * @param radial_quad Radial quadrature, a SkalaXC_RadialQuad value.
 * @param radial_size Number of radial points per atom.
 * @param angular_size Angular point count (a supported Lebedev grid size).
 * @param out Output owning handle on success (free with
 *            skalaxc_molgrid_destroy), or NULL on failure.
 * @return SKALAXC_SUCCESS on success, or an error status.
 */
skalaxc_status_t skalaxc_molgrid_create_default_with_sizes(
    skalaxc_molecule_t mol, int32_t pruning, int64_t batch_size,
    int32_t radial_quad, int64_t radial_size, int64_t angular_size,
    skalaxc_molgrid_t* out) SKALAXC_EXPORT;

/**
 * @brief Destroy a molecular-grid handle (NULL is tolerated).
 * @param mg Molecular-grid handle to destroy.
 */
void skalaxc_molgrid_destroy(skalaxc_molgrid_t mg) SKALAXC_EXPORT;

#ifdef __cplusplus
}  // extern "C"
#endif
