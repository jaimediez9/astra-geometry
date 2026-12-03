// Two-view triangulation by linear DLT -- a port of
// src/astra_geometry/triangulation.py.
//
// Method (docs/conventions.md §6.3): with camera 1 as the reference,
//     P_1 = K_1 [I | 0],  P_2 = K_2 [R | t],  (R, t) = T_{2<-1}
// Each observation contributes two independent linear equations on the
// homogeneous coordinates X~ of the point, so two views give the four equations
// that fix X~ up to scale. The solution is the singular vector of the smallest
// singular value of the 4x4 matrix A built from both views. Coordinates are
// returned in the frame of camera 1.
//
// Sign and depth (§6.3): the homogeneous solution is defined up to scale, but
// its SIGN matters -- after dividing by the homogeneous coordinate, the third
// coordinate is the depth along the optical axis, and positive depth in both
// cameras is what cheirality consumes. This module does NOT impose that sign; it
// returns it.
//
// Degeneracies, both rejected with their own message:
//   1. (Nearly) parallel rays: the point is at infinity and the homogeneous
//      coordinate vanishes.
//   2. Coincident optical centres: the rows of A are combinations of rows of P
//      and P C = 0, so the common centre belongs to the null space of A. The rank
//      drops from 3 to 2 and the smallest singular vector can be the projection
//      centre itself, with zero depth. Detected with a RELATIVE rank criterion
//      (kRankRatio), because an absolute threshold would change meaning with the
//      pixel scale of K. Justified numerically in the reference and in
//      conventions.md §6.3(b).
//
// Allocation: one result buffer, constant in N.

#pragma once

#include <Eigen/Core>
#include <Eigen/SVD>

#include <cmath>
#include <stdexcept>
#include <string>

#include "astra/camera.hpp"
#include "astra/se3.hpp"
#include "astra/tolerance.hpp"
#include "astra/types.hpp"

namespace astra::triangulation {

using astra::Matrix3;
using astra::Matrix4;
using astra::Pixels;
using astra::Points;
using astra::ProjectionMatrix;
using astra::Tolerance;
using astra::Vector2;
using astra::Vector3;
using astra::Vector4;
using astra::kReferenceAtol;

/// Relative rank threshold of the DLT system.
///
/// Semantically DIFFERENT from `atol`: `atol` is absolute and governs the
/// homogeneous coordinate of the point at infinity on a unit-norm vector, while
/// this one is dimensionless and applies to the RATIO between singular values of
/// A. Substituting an absolute threshold here would make the test depend on the
/// pixel scale of K.
///
/// Measured in the reference: coincident centres give sigma_2/sigma_0 <= 7e-17
/// (round-off, invariant under a 0.1x..100x rescale of K); valid configurations
/// give >= 4e-7 with a 1e-6 baseline, >= 2e-4 adding 0.5 px of noise, and
/// >= 4e-3 over 200 random poses. 1e-12 sits ~4 orders above the degenerate
/// regime and ~5 below the valid one.
inline constexpr double kRankRatio = 1e-12;

/// Port of triangulation.projection_matrix: P = K [R | t] from the intrinsics and
/// an SE(3) pose.
[[nodiscard]] inline ProjectionMatrix projection_matrix(const Matrix3& K,
                                                        const Matrix4& T_cam_from_world) {
  camera::detail::require_intrinsic(K, "K");
  se3::detail::require_transform(T_cam_from_world, "T_cam_from_world", kReferenceAtol);

  return K * T_cam_from_world.topRows<3>();
}

namespace detail {

/// Port of triangulation._as_pixels' finiteness branch: the (N, 2) width is a
/// compile-time property of Pixels here.
template <typename Derived>
inline void require_pixels_finite(const Eigen::MatrixBase<Derived>& pixels, const char* nombre) {
  if (!pixels.allFinite()) {
    throw std::invalid_argument(std::string(nombre) + " debe contener valores finitos");
  }
}

inline void require_projection_matrix(const ProjectionMatrix& P, const char* nombre) {
  if (!P.allFinite()) {
    throw std::invalid_argument(std::string(nombre) + " debe contener valores finitos");
  }
}

inline void require_atol(Tolerance atol) {
  if (!is_valid_tolerance(atol)) {
    throw std::invalid_argument("atol debe ser un escalar real finito no negativo");
  }
}

/// One correspondence. Order of the two tests is copied from the reference: the
/// RANK test first (it is the strong statement about the system), then the
/// infinity test, so the two reasons survive as two distinct messages.
[[nodiscard]] inline Vector3 triangulate_one(const Vector2& x1, const Vector2& x2,
                                             const ProjectionMatrix& P1,
                                             const ProjectionMatrix& P2, Tolerance atol,
                                             Eigen::Index index) {
  Matrix4 A;
  A.row(0) = (x1[0] * P1.row(2) - P1.row(0)).eval();
  A.row(1) = (x1[1] * P1.row(2) - P1.row(1)).eval();
  A.row(2) = (x2[0] * P2.row(2) - P2.row(0)).eval();
  A.row(3) = (x2[1] * P2.row(2) - P2.row(1)).eval();

  const Eigen::JacobiSVD<Matrix4> svd(A, Eigen::ComputeFullV);
  const Vector4 homogeneous = svd.matrixV().col(3);  // unit norm

  if (!homogeneous.allFinite()) {
    throw std::invalid_argument("triangulación no finita para la correspondencia " +
                                std::to_string(index));
  }

  const Vector4 singular = svd.singularValues();
  if (singular[2] <= kRankRatio * singular[0]) {
    throw std::invalid_argument(
        "triangulación degenerada en la correspondencia " + std::to_string(index) +
        ": los centros ópticos de las dos cámaras coinciden, el sistema no tiene rango "
        "suficiente (rango 2 en lugar de 3) y la solución no es única");
  }

  if (std::abs(homogeneous[3]) <= atol.value) {
    throw std::invalid_argument("triangulación degenerada en la correspondencia " +
                                std::to_string(index) +
                                ": el punto está en el infinito (rayos paralelos, paralaje nulo)");
  }

  return Vector3(homogeneous[0] / homogeneous[3], homogeneous[1] / homogeneous[3],
                 homogeneous[2] / homogeneous[3]);
}

}  // namespace detail

/// Caller-buffer overload of triangulate_points: no allocation at all.
inline void triangulate_points(const Pixels& pixels1, const Pixels& pixels2,
                               const ProjectionMatrix& P1, const ProjectionMatrix& P2,
                               Tolerance atol, Eigen::Ref<Points> out) {
  detail::require_pixels_finite(pixels1, "pixels1");
  detail::require_pixels_finite(pixels2, "pixels2");
  detail::require_atol(atol);

  if (pixels1.rows() != pixels2.rows()) {
    throw std::invalid_argument("pixels1 y pixels2 deben tener el mismo número de correspondencias (" +
                                std::to_string(pixels1.rows()) + " frente a " +
                                std::to_string(pixels2.rows()) + ")");
  }
  detail::require_projection_matrix(P1, "P1");
  detail::require_projection_matrix(P2, "P2");

  if (out.rows() != pixels1.rows()) {
    throw std::invalid_argument("el buffer de salida debe tener una fila por correspondencia");
  }

  for (Eigen::Index i = 0; i < pixels1.rows(); ++i) {
    const Vector2 x1(pixels1(i, 0), pixels1(i, 1));
    const Vector2 x2(pixels2(i, 0), pixels2(i, 1));
    out.row(i) = detail::triangulate_one(x1, x2, P1, P2, atol, i).transpose();
  }
}

/// Port of triangulation.triangulate_points: mirror signature, one allocation.
[[nodiscard]] inline Points triangulate_points(const Pixels& pixels1, const Pixels& pixels2,
                                               const ProjectionMatrix& P1,
                                               const ProjectionMatrix& P2,
                                               Tolerance atol = kReferenceAtol) {
  Points out(pixels1.rows(), 3);
  triangulate_points(pixels1, pixels2, P1, P2, atol, out);
  return out;
}

/// Port of triangulation.triangulate: build P1 = K1 [I | 0] and P2 = K2 [R | t]
/// from the intrinsics and the relative pose T_{2<-1}, then triangulate.
[[nodiscard]] inline Points triangulate(const Pixels& pixels1, const Pixels& pixels2,
                                        const Matrix3& K1, const Matrix3& K2,
                                        const Matrix4& T_2_from_1,
                                        Tolerance atol = kReferenceAtol) {
  se3::detail::require_transform(T_2_from_1, "T_2_from_1", kReferenceAtol);

  const ProjectionMatrix P1 = projection_matrix(K1, Matrix4::Identity());
  const ProjectionMatrix P2 = projection_matrix(K2, T_2_from_1);

  return triangulate_points(pixels1, pixels2, P1, P2, atol);
}

}  // namespace astra::triangulation
