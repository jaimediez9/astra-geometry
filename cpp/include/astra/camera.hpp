// Camera geometry (pinhole) -- a port of src/astra_geometry/camera.py.
//
// Conventions (docs/conventions.md §6, §6.1 and §7), copied rather than
// reinvented:
//   - K = [[fx, s, cx], [0, fy, cy], [0, 0, 1]]. The last row and the element
//     below the diagonal are exact structure (K(1,0) == 0, K(2,:) == [0,0,1])
//     with NO tolerance; the skew s may be non-zero.
//   - Projection: lambda [u, v, 1]^T = K [X_c, Y_c, Z_c]^T with lambda = Z_c.
//     Points with Z_c <= 0 (on or behind the image plane) are rejected.
//   - Pixels (u, v) have their origin at the top-left CORNER, u to the right and
//     v downwards. (cx, cy) is the principal point, in pixels.
//   - The extrinsic pose is an SE(3) T_{C<-W} mapping world coordinates (W) into
//     the camera frame (C): p_C = T_{C<-W} p_W.
//
// NO function here takes a Tolerance, exactly as in the reference: everything
// it must check is either structure or a sign, and there is no approximated
// geometric property to compare. A Tolerance argument would suggest otherwise.
//
// Batch policy (decided for the full port, §14.7.1): every batch operation has a
// mirror signature that returns a new array, plus an overload that writes into
// the caller's buffer through Eigen::Ref. The mirror form is the one the
// conformance dispatch calls, so the ported semantics are exercised; the
// overload is the zero-allocation path. BOTH validate identically: this phase
// ports the VALIDATED contract only, and the split into validated vs trusted
// input is a separate decision that must not be smuggled in here.
//
// Allocations, measured rather than assumed: the caller-buffer overloads of
// project_points, backproject_pixels and reprojection_residual make no dynamic
// allocation at all. Everything else makes exactly one -- the result buffer --
// and `project` makes two, because it composes world_to_camera with
// project_points exactly as the reference does, re-validating K on the way.
// That redundancy is copied on purpose: removing it would be an optimisation of
// the validated path, which is not what a conformance port is allowed to do.

#pragma once

#include <Eigen/Core>

#include <cmath>
#include <stdexcept>
#include <string>

#include "astra/se3.hpp"
#include "astra/tolerance.hpp"
#include "astra/types.hpp"

namespace astra::camera {

using astra::Depths;
using astra::Matrix3;
using astra::Matrix4;
using astra::Pixels;
using astra::Points;
using astra::Vector3;
using astra::kReferenceAtol;

/// Port of camera.is_intrinsic_matrix: (3,3) real finite; K(1,0) == 0 and
/// K(2,:) == [0,0,1] exactly; fx > 0 and fy > 0. The skew is unrestricted
/// except by finiteness.
///
/// Returns false for an invalid matrix instead of throwing, as the reference
/// predicate does. The shape and dtype branches of the Python version are not
/// representable here: a Matrix3 is (3,3) and real by type, and a non-finite
/// value is caught by allFinite().
[[nodiscard]] inline bool is_intrinsic_matrix(const Matrix3& K) noexcept {
  if (!K.allFinite()) {
    return false;
  }
  if (K(1, 0) != 0.0) {
    return false;
  }
  // Element-wise equality, not bitwise: the reference uses np.array_equal, for
  // which -0.0 == 0.0 holds. Same rule as the SE(3) last row.
  if (!(K(2, 0) == 0.0 && K(2, 1) == 0.0 && K(2, 2) == 1.0)) {
    return false;
  }
  return K(0, 0) > 0.0 && K(1, 1) > 0.0;
}

namespace detail {

inline void require_finite_scalar(double value, const char* nombre) {
  if (!std::isfinite(value)) {
    throw std::invalid_argument(std::string(nombre) + " debe ser un escalar real finito");
  }
}

/// Port of camera._as_intrinsic. The shape and dtype branches of the Python
/// helper do not exist here; what remains is finiteness and the K contract.
inline void require_intrinsic(const Matrix3& K, const char* nombre) {
  if (!K.allFinite()) {
    throw std::invalid_argument(std::string(nombre) + " debe contener valores finitos");
  }
  if (!is_intrinsic_matrix(K)) {
    throw std::invalid_argument(std::string(nombre) +
                                " debe representar una matriz intrínseca válida "
                                "(K[1, 0] = 0, K[2, :] = [0, 0, 1], fx > 0, fy > 0)");
  }
}

/// Port of the finiteness branch of camera._as_points. The width is a
/// compile-time property of Points and Pixels here, so only N is dynamic.
///
/// Templated on the expression on purpose: taking `const Eigen::MatrixXd&` would
/// materialise a temporary MatrixXd on every call and turn the zero-allocation
/// claim of the caller-buffer overloads into a lie.
template <typename Derived>
inline void require_points_finite(const Eigen::MatrixBase<Derived>& points, const char* nombre) {
  if (!points.allFinite()) {
    throw std::invalid_argument(std::string(nombre) + " debe contener valores finitos");
  }
}

/// Port of camera._as_depths, in the reference's order: length first (the
/// shape check), then finiteness, then the sign.
inline void require_depths(const Depths& depths, const char* nombre, Eigen::Index n_expected) {
  if (depths.size() != n_expected) {
    throw std::invalid_argument(std::string(nombre) + " debe tener una profundidad por píxel (" +
                                std::to_string(n_expected) + " esperadas, " +
                                std::to_string(depths.size()) + " recibidas)");
  }
  if (!depths.allFinite()) {
    throw std::invalid_argument(std::string(nombre) + " debe contener valores finitos");
  }
  if (!(depths.array() > 0.0).all()) {
    throw std::invalid_argument(std::string(nombre) + " debe ser estrictamente positivo");
  }
}

}  // namespace detail

/// Port of camera.intrinsic_matrix: K = [[fx, skew, cx], [0, fy, cy], [0, 0, 1]].
///
/// `skew` is the last parameter with a default, mirroring Python, where the
/// first four are positional and `skew` is keyword-only (docs/conventions.md
/// §7.2). C++ has no keyword arguments, so the mirror is the trailing default:
/// it keeps the four meaningful values positional and leaves the correction
/// term optional.
[[nodiscard]] inline Matrix3 intrinsic_matrix(double fx, double fy, double cx, double cy,
                                              double skew = 0.0) {
  detail::require_finite_scalar(fx, "fx");
  detail::require_finite_scalar(fy, "fy");
  detail::require_finite_scalar(cx, "cx");
  detail::require_finite_scalar(cy, "cy");
  detail::require_finite_scalar(skew, "skew");

  if (fx <= 0.0 || fy <= 0.0) {
    throw std::invalid_argument("fx y fy deben ser positivos");
  }

  Matrix3 K;
  K << fx, skew, cx,
       0.0, fy, cy,
       0.0, 0.0, 1.0;
  return K;
}

/// Port of camera.world_to_camera: p_C = T_{C<-W} p_W for points stored by rows.
///
/// The transform is validated through se3's own helper with THIS argument's
/// name, so the error message names `T_cam_from_world` and not `T`. The
/// reference does the same thing (it reuses `_as_transform` from transforms.py)
/// rather than duplicating the contract and its messages.
///
/// Allocation: one -- the result array, inherited from se3::transform_points,
/// whose contract is to return a new (N, 3) array.
[[nodiscard]] inline Points world_to_camera(const Points& points_world,
                                            const Matrix4& T_cam_from_world) {
  detail::require_points_finite(points_world, "points_world");
  se3::detail::require_transform(T_cam_from_world, "T_cam_from_world", kReferenceAtol);
  return se3::transform_points(points_world, T_cam_from_world);
}

/// Caller-buffer overload of project_points: no allocation at all.
///
/// The buffer's WIDTH is a compile-time property of Pixels, so the only shape
/// that can be wrong at runtime is the row count, and that is the check here.
/// A (N, 3) buffer cannot even be passed: it would not bind to Ref<Pixels>.
///
/// The per-point arithmetic mirrors the reference's `points @ K.T` followed by a
/// division by the third homogeneous coordinate. Both compute the same three dot
/// products in the same order, so the result is bit-identical to materialising
/// the (N, 3) product and dividing, without needing that temporary.
inline void project_points(const Points& points_cam, const Matrix3& K, Eigen::Ref<Pixels> out) {
  detail::require_intrinsic(K, "K");
  detail::require_points_finite(points_cam, "points_cam");

  if (!(points_cam.col(2).array() > 0.0).all()) {
    throw std::invalid_argument(
        "points_cam debe tener Z_c > 0 (puntos delante de la cámara)");
  }
  if (out.rows() != points_cam.rows()) {
    throw std::invalid_argument("el buffer de salida debe tener una fila por punto");
  }

  for (Eigen::Index i = 0; i < points_cam.rows(); ++i) {
    const Vector3 homogeneous = K * points_cam.row(i).transpose();
    out(i, 0) = homogeneous[0] / homogeneous[2];
    out(i, 1) = homogeneous[1] / homogeneous[2];
  }
}

/// Port of camera.project_points: mirror signature, one allocation (the result).
[[nodiscard]] inline Pixels project_points(const Points& points_cam, const Matrix3& K) {
  Pixels out(points_cam.rows(), 2);
  project_points(points_cam, K, out);
  return out;
}

/// Port of camera.project: apply the extrinsic SE(3) and then K.
/// Equivalent to project_points(world_to_camera(points_world, T), K).
///
/// Written as that composition on purpose, which means K is validated twice and
/// two buffers are used. See the header comment.
[[nodiscard]] inline Pixels project(const Points& points_world, const Matrix3& K,
                                    const Matrix4& T_cam_from_world) {
  return project_points(world_to_camera(points_world, T_cam_from_world), K);
}

/// Caller-buffer overload of project: the camera-frame buffer remains, so this
/// is one allocation, not zero. Stated rather than implied.
inline void project(const Points& points_world, const Matrix3& K,
                    const Matrix4& T_cam_from_world, Eigen::Ref<Pixels> out) {
  const Points points_cam = world_to_camera(points_world, T_cam_from_world);
  project_points(points_cam, K, out);
}

/// Caller-buffer overload of backproject_pixels: no allocation at all.
///
/// Inverts the pinhole projection for a known Z_c:
///   Y = (v - cy) Z / fy
///   X = ((u - cx) Z - s Y) / fx
inline void backproject_pixels(const Pixels& pixels, const Matrix3& K, const Depths& depths,
                               Eigen::Ref<Points> out) {
  detail::require_intrinsic(K, "K");
  detail::require_points_finite(pixels, "pixels");
  detail::require_depths(depths, "depths", pixels.rows());

  if (out.rows() != pixels.rows()) {
    throw std::invalid_argument("el buffer de salida debe tener una fila por píxel");
  }

  const double fx = K(0, 0);
  const double skew = K(0, 1);
  const double cx = K(0, 2);
  const double fy = K(1, 1);
  const double cy = K(1, 2);

  for (Eigen::Index i = 0; i < pixels.rows(); ++i) {
    const double u = pixels(i, 0);
    const double v = pixels(i, 1);
    const double Z = depths[i];

    const double Y = (v - cy) * Z / fy;
    const double X = ((u - cx) * Z - skew * Y) / fx;

    out(i, 0) = X;
    out(i, 1) = Y;
    out(i, 2) = Z;
  }
}

/// Port of camera.backproject_pixels: mirror signature, one allocation.
[[nodiscard]] inline Points backproject_pixels(const Pixels& pixels, const Matrix3& K,
                                               const Depths& depths) {
  Points out(pixels.rows(), 3);
  backproject_pixels(pixels, K, depths, out);
  return out;
}

/// Caller-buffer overload of reprojection_residual.
///
/// One allocation remains (the projected batch); the residual itself is written
/// into the caller's buffer. Reporting "zero" here would be false.
inline void reprojection_residual(const Points& points_world, const Pixels& pixels_observed,
                                  const Matrix3& K, const Matrix4& T_cam_from_world,
                                  Eigen::Ref<Depths> out) {
  detail::require_points_finite(pixels_observed, "pixels_observed");
  const Pixels projected = project(points_world, K, T_cam_from_world);

  if (projected.rows() != pixels_observed.rows()) {
    throw std::invalid_argument(
        "points_world y pixels_observed deben tener el mismo número de filas");
  }
  if (out.size() != pixels_observed.rows()) {
    throw std::invalid_argument("el buffer de salida debe tener una entrada por correspondencia");
  }

  for (Eigen::Index i = 0; i < pixels_observed.rows(); ++i) {
    out[i] = (projected.row(i) - pixels_observed.row(i)).norm();
  }
}

/// Port of camera.reprojection_residual: euclidean distance in pixels between the
/// projection and the measured pixels, one residual per correspondence.
[[nodiscard]] inline Depths reprojection_residual(const Points& points_world,
                                                  const Pixels& pixels_observed, const Matrix3& K,
                                                  const Matrix4& T_cam_from_world) {
  Depths out(pixels_observed.rows());
  reprojection_residual(points_world, pixels_observed, K, T_cam_from_world, out);
  return out;
}

}  // namespace astra::camera
