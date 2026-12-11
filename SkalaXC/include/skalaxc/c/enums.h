/**
 * @file
 * @brief SkalaXC C API: pipeline enumerations.
 *
 * These mirror the SkalaXC:: C++ enums (which in turn mirror GauXC). The C API
 * maps them to the C++ enums explicitly and rejects out-of-range values, so
 * pass only the enumerators declared here. Function parameters and struct
 * members that hold one of these values are declared int32_t, so their size
 * does not depend on compiler options such as -fshort-enums.
 *
 * Part of the public C API; include <skalaxc/skalaxc.h> to get the whole API.
 */
#pragma once

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Radial quadrature scheme (mirrors SkalaXC::RadialQuad).
 */
enum SkalaXC_RadialQuad {
  SkalaXC_RadialQuad_Becke,        ///< Becke radial quadrature
  SkalaXC_RadialQuad_MuraKnowles,  ///< Mura-Knowles radial quadrature (default)
  SkalaXC_RadialQuad_MurrayHandyLaming,  ///< Murray-Handy-Laming radial
                                         ///< quadrature
  SkalaXC_RadialQuad_TreutlerAhlrichs  ///< Treutler-Ahlrichs radial quadrature
};

/**
 * @brief Atomic grid size preset (mirrors SkalaXC::AtomicGridSizeDefault).
 *
 * FineGrid through SuperFineGrid are in ascending accuracy. PySCF0 through
 * PySCF9 reproduce the per-element radial and angular sizes of PySCF's
 * ``Grids.level`` 0-9.
 */
enum SkalaXC_AtomicGridSizeDefault {
  SkalaXC_AtomicGridSizeDefault_FineGrid,       ///< Fine grid (least accurate)
  SkalaXC_AtomicGridSizeDefault_UltraFineGrid,  ///< Ultrafine grid (default)
  SkalaXC_AtomicGridSizeDefault_SuperFineGrid,  ///< Superfine grid (most
                                                ///< accurate)
  SkalaXC_AtomicGridSizeDefault_GM3,            ///< Treutler-Ahlrichs GM3
  SkalaXC_AtomicGridSizeDefault_GM5,            ///< Treutler-Ahlrichs GM5
  SkalaXC_AtomicGridSizeDefault_PySCF0,         ///< PySCF grid level 0
  SkalaXC_AtomicGridSizeDefault_PySCF1,         ///< PySCF grid level 1
  SkalaXC_AtomicGridSizeDefault_PySCF2,         ///< PySCF grid level 2
  SkalaXC_AtomicGridSizeDefault_PySCF3,         ///< PySCF grid level 3
  SkalaXC_AtomicGridSizeDefault_PySCF4,         ///< PySCF grid level 4
  SkalaXC_AtomicGridSizeDefault_PySCF5,         ///< PySCF grid level 5
  SkalaXC_AtomicGridSizeDefault_PySCF6,         ///< PySCF grid level 6
  SkalaXC_AtomicGridSizeDefault_PySCF7,         ///< PySCF grid level 7
  SkalaXC_AtomicGridSizeDefault_PySCF8,         ///< PySCF grid level 8
  SkalaXC_AtomicGridSizeDefault_PySCF9          ///< PySCF grid level 9
};

/**
 * @brief Atomic quadrature pruning scheme (mirrors SkalaXC::PruningScheme).
 */
enum SkalaXC_PruningScheme {
  SkalaXC_PruningScheme_Unpruned,  ///< Unpruned atomic quadrature (default)
  SkalaXC_PruningScheme_Robust,    ///< The "Robust" scheme of Psi4
  SkalaXC_PruningScheme_Treutler   ///< The Treutler-Ahlrichs scheme
};

/**
 * @brief Execution space selector (mirrors SkalaXC::ExecutionSpace).
 *
 * Device execution is available when SkalaXC is built with CUDA.
 */
enum SkalaXC_ExecutionSpace {
  SkalaXC_ExecutionSpace_Host,   ///< Host (CPU) evaluation
  SkalaXC_ExecutionSpace_Device  ///< CUDA device evaluation
};

/**
 * @brief Complete atomic-domain model batching policy.
 */
enum SkalaXC_DomainBatchMode {
  SkalaXC_DomainBatchMode_Conservative,  ///< One domain per model call
  SkalaXC_DomainBatchMode_Aggressive     ///< All exact-size local domains
};

/**
 * @brief XC weight partitioning scheme (mirrors SkalaXC::XCWeightAlg).
 */
enum SkalaXC_XCWeightAlg {
  SkalaXC_XCWeightAlg_NOTPARTITIONED = 0,  ///< Weights are not partitioned
  SkalaXC_XCWeightAlg_Becke = 1,           ///< Becke partitioning
  SkalaXC_XCWeightAlg_SSF = 2  ///< Stratmann-Scuseria-Frisch (default)
};

#ifdef __cplusplus
}  // extern "C"
#endif
