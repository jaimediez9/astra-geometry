// Fixed-size and batch types shared by the core headers.
//
// Row-major storage for the point batches, because the reference stores points
// one per row ((N, 3), docs/conventions.md §2.1) and the port copies semantics.

#pragma once

#include <Eigen/Core>

namespace astra {

using Matrix2 = Eigen::Matrix2d;
using Matrix3 = Eigen::Matrix3d;
using Matrix4 = Eigen::Matrix4d;

using Vector2 = Eigen::Vector2d;
using Vector3 = Eigen::Vector3d;
/// Quaternions are (w, x, y, z), scalar first. Eigen::Quaterniond is NOT used
/// as the public type: it stores its coefficients in a different internal order
/// and brings its own multiplication semantics, so mixing the two conventions
/// in one binary would be a silent source of the very swap this project
/// identified as its most dangerous failure mode.
using Vector4 = Eigen::Vector4d;

/// Points stored one per row, (N, 3).
using Points = Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>;

/// Image coordinates stored one per row, (N, 2): u to the right, v downwards,
/// origin at the top-left corner (docs/conventions.md §6.1). The parallel to
/// `Points` is deliberate, so the batch API reads the same everywhere.
using Pixels = Eigen::Matrix<double, Eigen::Dynamic, 2, Eigen::RowMajor>;

/// One scalar per correspondence, (N,): per-point depths and residuals.
///
/// A flat JSON array in the fixtures is read as a column ((N, 1)), which is the
/// shape an Eigen vector has; the fixture comparison is shape-strict, so that
/// mapping is stated here rather than applied silently somewhere else.
using Depths = Eigen::VectorXd;

/// A 3x4 projection matrix P = K [R | t] (docs/conventions.md §6.3). Fixed-size:
/// the shape is part of the type, so a (4, 4) or (3, 3) fixture cannot be
/// silently accepted.
using ProjectionMatrix = Eigen::Matrix<double, 3, 4>;

}  // namespace astra
