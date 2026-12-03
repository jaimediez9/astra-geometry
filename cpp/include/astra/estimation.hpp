// Rigid-transformation estimation from 3D-3D correspondences (Kabsch) -- a port
// of src/astra_geometry/estimation.py.
//
// Problem: given paired 3D points p_i (frame A) and q_i (frame B), find
// R in SO(3) and t minimising sum_i || q_i - (R p_i + t) ||^2.
//
// Why this orientation of the cross-covariance (docs/conventions.md §2.1):
// minimising the centred residual is equivalent to MAXIMISING trace(R H), with
// the cross-covariance H = sum_i p_i q_i^T = P^T Q, where P and Q are the
// CENTRED clouds stored one point per row. With H = U S V^T the maximiser over
// O(3) is R = V D U^T, D = diag(1, 1, det(V U^T)); the sign of that determinant
// is what turns a reflection into a proper rotation. The translation follows as
// t = q_bar - R p_bar. H = Q^T P is the transposed problem and is NOT the
// convention -- a swap there is silent and survives round-trip tests.
//
// A rotation is determined only if the source cloud spans more than a line:
// collinear (or coincident) points leave the rotation undetermined, and the
// reference rejects them. The test is the SECOND singular value of the centred
// source cloud against an ABSOLUTE atol: a small but two-dimensional cloud is
// rejected rather than resolved, which is a documented limitation, not a bug.
//
// Scope: 3D-3D only. No scale (not Umeyama), no weights, no RANSAC, so a single
// outlier contaminates the whole solution. PnP (3D-2D) and epipolar geometry
// (2D-2D) are different problems and are not reachable from here.
//
// Allocation: the result is a fixed-size Matrix4, but the algorithm needs the
// centred clouds and two SVDs, so this operation allocates a constant number of
// times. That is measured and reported, never claimed as zero.

#pragma once

#include <Eigen/Core>
#include <Eigen/LU>  // determinant() for fixed-size matrices lives here
#include <Eigen/SVD>

#include <cmath>
#include <stdexcept>
#include <string>

#include "astra/se3.hpp"
#include "astra/tolerance.hpp"
#include "astra/types.hpp"

namespace astra::estimation {

using astra::Matrix3;
using astra::Matrix4;
using astra::Points;
using astra::Tolerance;
using astra::Vector3;
using astra::kReferenceAtol;

/// A rotation in 3D needs correspondences that are not collinear; with fewer
/// than three points no non-collinear set can exist.
inline constexpr Eigen::Index kMinCorrespondences = 3;

namespace detail {

[[nodiscard]] inline bool points_are_finite(const Points& points) noexcept {
  return points.allFinite();
}

/// Port of estimation._as_atol: finite and non-negative.
inline void require_atol(Tolerance atol) {
  if (!is_valid_tolerance(atol)) {
    throw std::invalid_argument("atol debe ser un escalar real finito no negativo");
  }
}

}  // namespace detail

/// Port of estimation.estimate_rigid_transform: T_{B<-A} aligning `source`
/// (frame A) with `target` (frame B) in the least-squares sense.
///
/// `atol` is a distinct type for the same reason the Python parameter is
/// keyword-only (§7.2): a bare double binds positionally and silently. Its
/// semantics are absolute (rtol = 0) and it governs ONLY the degeneracy test.
[[nodiscard]] inline Matrix4 estimate_rigid_transform(const Points& source, const Points& target,
                                                     Tolerance atol = kReferenceAtol) {
  if (!detail::points_are_finite(source)) {
    throw std::invalid_argument("source debe contener valores finitos");
  }
  if (!detail::points_are_finite(target)) {
    throw std::invalid_argument("target debe contener valores finitos");
  }
  detail::require_atol(atol);

  if (source.rows() != target.rows()) {
    throw std::invalid_argument("source y target deben tener el mismo número de correspondencias (" +
                                std::to_string(source.rows()) + " frente a " +
                                std::to_string(target.rows()) + ")");
  }
  if (source.rows() < kMinCorrespondences) {
    throw std::invalid_argument("se necesitan al menos " +
                                std::to_string(kMinCorrespondences) + " correspondencias (" +
                                std::to_string(source.rows()) + " recibidas)");
  }

  const Vector3 source_centroid = source.colwise().mean().transpose();
  const Vector3 target_centroid = target.colwise().mean().transpose();

  // Both clouds are centred, as in the reference. Note for whoever audits this:
  // centring ONE of them already yields the same H, because
  //   sum_i (p_i - p_bar)(q_i - q_bar)^T = P'^T Q' + p_bar (sum_i (q_i - q_bar))^T
  // and that last sum is zero. The mutation check confirms it: removing either
  // centring leaves the result bit-identical. Keeping both is deliberate (it is
  // the standard statement of Kabsch and it makes the derivation symmetric), not
  // a load-bearing step, and no test can distinguish it -- so do not mistake
  // either line for the reflection correction.
  const Points centered_source = source.rowwise() - source_centroid.transpose();
  const Points centered_target = target.rowwise() - target_centroid.transpose();

  // Degeneracy: the rotation is determined only if the source spans more than a
  // line. Collinear == rank(centred_source) < 2 == the second singular value is
  // zero within atol. Computed on the REAL cloud, not on its 3x3 covariance:
  // squaring the condition number would move the boundary this test exists to
  // place, and the reference tests the cloud itself.
  const Eigen::JacobiSVD<Eigen::MatrixXd> cloud_svd(
      centered_source, Eigen::ComputeThinU | Eigen::ComputeThinV);
  if (cloud_svd.singularValues()[1] <= atol.value) {
    throw std::invalid_argument(
        "configuración degenerada: las correspondencias de source son colineales o coincidentes, "
        "y la rotación no queda determinada");
  }

  const Matrix3 cross_covariance = centered_source.transpose() * centered_target;  // H = P^T Q

  const Eigen::JacobiSVD<Matrix3> svd(cross_covariance, Eigen::ComputeFullU | Eigen::ComputeFullV);
  const Matrix3 U = svd.matrixU();
  const Matrix3 V = svd.matrixV();

  // Reflection correction: guarantee det(R) = +1 instead of -1.
  const double sign = (V * U.transpose()).determinant() < 0.0 ? -1.0 : 1.0;
  Matrix3 D = Matrix3::Identity();
  D(2, 2) = sign;
  const Matrix3 R = V * D * U.transpose();

  const Vector3 t = target_centroid - R * source_centroid;

  return se3::transformation_matrix(R, t);
}

}  // namespace astra::estimation
