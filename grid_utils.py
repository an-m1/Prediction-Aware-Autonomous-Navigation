"""
GRID_UTILS ::: OCCUPANCY GRID MORPHOLOGY AND CLEARANCE MAPS

=================================

# WHY :
# Provides cached disc kernels, metric obstacle-clearance maps, and obstacle inflation helpers for occupancy grids.

# HOW :
# 1. Builds and caches circular boolean kernels of a given pixel radius
# 2. Computes Euclidean distance transforms scaled by grid resolution
# 3. Dilates boolean obstacle masks using binary morphology

# OUTPUT :
# Boolean disc kernels, metric clearance grids, and inflated obstacle masks
"""

# 01. LIBRARY IMPORTS AND CACHES - - - -

# WHY : Array operations, distance transforms, and morphological dilation with small lookup caches

import numpy as np  # Array masks, coordinate grids, and distance arrays
from scipy.ndimage import binary_dilation, distance_transform_edt  # Morphological dilation and Euclidean distance transform

# Caches keyed by pixel radius and grid state to avoid recomputing repeated queries
_DISC_KERNELS = {}
_CLEARANCE_CACHE = {}

# 02. DISC STRUCTURING ELEMENT - - - -

# 02.1 BUILD OR FETCH CACHED DISC KERNEL - - -
def disc_kernel(radius_px):
    """
    WHY : Creates a boolean circular disc structuring element for morphological grid operations

    HOW : Checks _DISC_KERNELS cache by integer radius and builds a circular mask via np.ogrid when missing

    RETURNS : Boolean 2D NumPy array representing a disc of radius_px
    """
    r = int(radius_px)

    # WATCH : Return a 1x1 True mask when radius_px is zero or negative
    if r <= 0:
        return np.array([[True]], dtype=bool)

    # Step 1. Return cached kernel if already generated for this radius
    kernel = _DISC_KERNELS.get(r)
    if kernel is None:
        # Step 2. Build circular boolean mask and store in cache
        yy, xx = np.ogrid[-r:r + 1, -r:r + 1]
        kernel = (xx * xx + yy * yy) <= r * r
        _DISC_KERNELS[r] = kernel

    return kernel

# 03. METRIC CLEARANCE MAP - - - -

# 03.1 COMPUTE OR FETCH CACHED CLEARANCE GRID - - -
def clearance_map(grid, resolution, free_threshold=128):
    """
    WHY : Computes metric distance from every grid cell to the nearest occupied cell

    HOW : Thresholds grid into occupied cells, runs distance_transform_edt on free space, scales by resolution, and caches by grid bytes

    RETURNS : Float 2D array of metric clearances (inf when no occupied cells exist)
    """
    mask = np.asarray(grid)
    key = (mask.shape, mask.tobytes(), float(resolution), int(free_threshold))

    # Step 1. Return cached clearance array when input grid and parameters match
    dist = _CLEARANCE_CACHE.get(key)
    if dist is None:
        # Step 2. Identify occupied cells and compute metric distance transform
        occ = mask < int(free_threshold)
        if np.any(occ):
            dist = distance_transform_edt(~occ).astype(float) * float(resolution)
        else:
            # WATCH : All cells have infinite clearance when the grid contains no occupied cells
            dist = np.full(mask.shape, np.inf, dtype=float)

        # Step 3. Replace previous cache entry with the latest grid's clearance map
        _CLEARANCE_CACHE.clear()
        _CLEARANCE_CACHE[key] = dist

    return dist

# 04. OBSTACLE MASK INFLATION - - - -

# 04.1 INFLATE BOOLEAN OBSTACLE MASK - - -
def inflate_disc(is_obs, radius_px):
    """
    WHY : Expands occupied obstacle cells by a circular disc of radius_px

    HOW : Converts input to boolean, copies if radius_px <= 0, or applies binary_dilation with disc_kernel

    RETURNS : Boolean 2D NumPy array of inflated obstacle cells
    """
    mask = np.asarray(is_obs, dtype=bool)
    r = int(radius_px)

    # WATCH : Return a copy without dilation if radius_px is zero or negative
    if r <= 0:
        return np.array(mask, copy=True)

    return binary_dilation(mask, structure=disc_kernel(r))