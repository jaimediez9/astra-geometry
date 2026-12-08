// Epipolar geometry: essential matrix and relative pose -- a port of
// src/astra_geometry/essential.py.
//
// Convention (NORMATIVE, docs/conventions.md §6.2): x_2^T E x_1 = 0 with
// E = [t]_x R, and (R, t) = T_{2<-1}, i.e. x_1 are normalised coordinates in
// frame 1, x_2 in frame 2, and x_2 = R x_1 + t. The opposite product R [t]_x
// belongs to the inverted pairing and is NOT the convention. t lives in frame 2.
//
// Scale and sign: E is defined up to a non-zero scalar, so only the DIRECTION of
// t is observable and poses are returned with a unit t.
//
// WHY THE SIGN CORRECTION IS NEEDED (and why normalising signs afterwards does
// not work). With E = [t]_x R and E = U diag(s,s,0) V^T:
//     (a) E x = 0    <=> x ~ R^T t   (right null vector)
//     (b) y^T E = 0  <=> y ~ t       (left null vector)
// so u_3 ~ t and v_3 ~ R^T t. With W = [[0,-1,0],[1,0,0],[0,0,1]], S = diag(1,1,0)
// and s normalised to 1:
//     [u_3]_x U = +U [e_3]_x  if det(U) = +1
//     [u_3]_x U = -U [e_3]_x  if det(U) = -1
//     [e_3]_x W^T = S
// hence [u_3]_x (U W^T V^T) = det(U) U S V^T = det(U) E / s, i.e.
// E = [t]_x R with R = U W^T V^T and t ~ det(U) u_3. And
//     det(R) = det(U) det(W^T) det(V^T) = det(U) det(V),
// so that candidate is a PROPER rotation iff det(U) det(V) = +1. The only
// admissible sign freedom -- flipping the third column of both U and V, which
// leaves E unchanged because s_3 = 0 -- flips BOTH determinants, so
// det(U)det(V) is an INVARIANT of E. When it is -1 no relabelling produces a
// proper rotation and E must be refactored as (-U) diag(s,s,0) V^T, a valid SVD
// of -E. That is what decompose_essential_matrix does, and it is not the same
// step as the cosmetic flipping of u_3/v_3 further down.
//
// The four pose candidates are a SET, not an ordered list: with s_1 = s_2 the
// 2-D singular basis is not unique for the solver, and the order changes even
// under a rescale of E. Consumers must SCORE them (select_candidate does),
// never index them.

#pragma once

#include <Eigen/Core>
#include <Eigen/LU>  // determinant()
#include <Eigen/SVD>

#include <array>
#include <cmath>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "astra/camera.hpp"
#include "astra/se3.hpp"
#include "astra/so3.hpp"
#include "astra/tolerance.hpp"
#include "astra/triangulation.hpp"
#include "astra/types.hpp"

namespace astra::essential {

using astra::Matrix3;
using astra::Pixels;
using astra::Points;
using astra::Tolerance;
using astra::Vector3;
using astra::kReferenceAtol;

/// One pose hypothesis (R, t): R in SO(3) and a UNIT translation.
using Candidate = std::pair<Matrix3, Vector3>;

/// The four decompositions of an essential matrix.
using Candidates = std::array<Candidate, 4>;

/// Minimum correspondences of the linear eight-point method.
inline constexpr Eigen::Index kMinCorrespondences = 8;

inline constexpr double kSqrt2 = 1.4142135623730951;

/// Declared before the helpers below need it; defined after them.
[[nodiscard]] bool is_essential_matrix(const Matrix3& E, Tolerance atol) noexcept;

namespace detail {

inline void require_atol(Tolerance atol) {
  if (!is_valid_tolerance(atol)) {
    throw std::invalid_argument("atol debe ser un escalar real finito no negativo");
  }
}

/// Port of essential._as_essential, minus the shape and dtype branches, which
/// are compile-time properties here.
inline void require_essential(const Matrix3& E, Tolerance atol) {
  if (!E.allFinite()) {
    throw std::invalid_argument("E debe contener valores finitos");
  }
  if (!is_essential_matrix(E, atol)) {
    throw std::invalid_argument(
        "E debe ser una matriz esencial válida (rango 2 y dos valores singulares iguales)");
  }
}

/// Port of essential._as_candidate: a proper rotation and a non-zero vector,
/// returned with unit length.
[[nodiscard]] inline Candidate require_candidate(const Matrix3& R, const Vector3& t) {
  if (!so3::is_rotation_matrix(R)) {
    throw std::invalid_argument("cada candidato debe incluir una rotación válida de SO(3)");
  }
  if (!t.allFinite()) {
    throw std::invalid_argument("t debe contener valores finitos");
  }
  const double norm = t.norm();
  if (norm == 0.0) {
    throw std::invalid_argument("cada candidato debe incluir una traslación no nula");
  }
  return Candidate{R, t / norm};
}

/// Port of essential._normalize: pixels (N, 2) to normalised coordinates.
[[nodiscard]] inline Pixels normalize_pixels(const Pixels& pixels, const Matrix3& K) {
  const Matrix3 K_inverse = K.inverse();
  Pixels out(pixels.rows(), 2);
  for (Eigen::Index i = 0; i < pixels.rows(); ++i) {
    const Vector3 homogeneous(pixels(i, 0), pixels(i, 1), 1.0);
    const Vector3 normalized = K_inverse * homogeneous;
    out(i, 0) = normalized[0] / normalized[2];
    out(i, 1) = normalized[1] / normalized[2];
  }
  return out;
}

/// Port of essential._hartley_normalize: a 3x3 normalising transform and the
/// homogeneous (N, 3) points it produces.
struct Hartley {
  Matrix3 transform;
  Eigen::MatrixXd homogeneous;  ///< (N, 3)
};

[[nodiscard]] inline Hartley hartley_normalize(const Pixels& points) {
  Vector3 centroid = Vector3::Zero();
  for (Eigen::Index i = 0; i < points.rows(); ++i) {
    centroid[0] += points(i, 0);
    centroid[1] += points(i, 1);
  }
  centroid /= static_cast<double>(points.rows());

  double mean_distance = 0.0;
  for (Eigen::Index i = 0; i < points.rows(); ++i) {
    mean_distance += std::hypot(points(i, 0) - centroid[0], points(i, 1) - centroid[1]);
  }
  mean_distance /= static_cast<double>(points.rows());

  if (mean_distance == 0.0) {
    throw std::invalid_argument(
        "no se puede normalizar: todas las correspondencias coinciden (configuración degenerada)");
  }

  const double scale = kSqrt2 / mean_distance;

  Hartley out;
  out.transform << scale, 0.0, -scale * centroid[0],
                   0.0, scale, -scale * centroid[1],
                   0.0, 0.0, 1.0;

  out.homogeneous.resize(points.rows(), 3);
  for (Eigen::Index i = 0; i < points.rows(); ++i) {
    out.homogeneous(i, 0) = (points(i, 0) - centroid[0]) * scale;
    out.homogeneous(i, 1) = (points(i, 1) - centroid[1]) * scale;
    out.homogeneous(i, 2) = 1.0;
  }
  return out;
}

}  // namespace detail

/// Port of essential.is_essential_matrix: rank 2 with two equal non-zero singular
/// values, checked on the spectrum NORMALISED by its largest value.
///
/// E is defined up to scale (§6.2), so the check must be scale invariant: an
/// absolute tolerance on the entries of E would have no meaning, because those
/// entries are not fixed by the geometry. Returns false for invalid input
/// instead of throwing, as the reference predicate does.
[[nodiscard]] inline bool is_essential_matrix(const Matrix3& E,
                                              Tolerance atol = kReferenceAtol) noexcept {
  if (!is_valid_tolerance(atol)) {
    return false;
  }
  if (!E.allFinite()) {
    return false;
  }

  const Eigen::JacobiSVD<Matrix3> svd(E);
  const Vector3 singular = svd.singularValues();
  if (!singular.allFinite()) {
    return false;
  }
  if (!(singular[0] > 0.0)) {
    return false;
  }

  const Vector3 spectrum = singular / singular[0];
  return std::abs(spectrum[0] - spectrum[1]) <= atol.value && spectrum[2] <= atol.value;
}

/// Port of essential.essential_matrix: E = [t]_x R from the relative pose
/// T_{2<-1}. The orientation is normative and not interchangeable.
///
/// The result is returned unscaled, so its scale is ||t|| -- E is defined up to
/// scale anyway. A zero t is rejected: E would be the zero matrix and a pure
/// rotation does not determine the epipolar geometry (§6.2).
[[nodiscard]] inline Matrix3 essential_matrix(const Matrix3& R, const Vector3& t,
                                              Tolerance atol = kReferenceAtol) {
  if (!so3::is_rotation_matrix(R, atol)) {
    throw std::invalid_argument("R debe representar una matriz de rotación válida de SO(3)");
  }
  if (!t.allFinite()) {
    throw std::invalid_argument("t debe contener valores finitos");
  }
  if (t.norm() == 0.0) {
    throw std::invalid_argument(
        "t no puede ser nulo: E sería la matriz nula (rotación pura, geometría epipolar "
        "indeterminada)");
  }

  Matrix3 skew;
  skew << 0.0, -t[2], t[1],
          t[2], 0.0, -t[0],
          -t[1], t[0], 0.0;

  return skew * R;
}

/// Port of essential.estimate_essential_matrix: normalised eight-point method
/// (Hartley) on coordinates ALREADY normalised by K.
///
/// 1. Hartley normalisation of each set (centroid at the origin, mean distance
///    sqrt(2)), which is a conditioning transform, not a change of geometry.
/// 2. Linear system A e = 0, one row per correspondence, solved by SVD.
/// 3. Denormalisation.
/// 4. Projection onto the essential manifold: the third singular value is set to
///    zero (best rank-2 approximation in Frobenius norm, Eckart-Young-Mirsky) and
///    the two survivors are made equal. ORDER MATTERS: denormalisation is a
///    congruence with non-orthogonal matrices and would break the structure, so
///    the projection comes AFTER it.
/// 5. Canonical scale, ||E||_F = sqrt(2): arbitrary but reproducible.
///
/// Note on the null vector: the reference needs `full_matrices=True` at N = 8
/// because numpy's reduced SVD returns a (8, 9) Vh that does NOT contain the
/// ninth singular vector. Eigen's JacobiSVD with ComputeFullV always returns the
/// complete 9x9 V, so the null vector is present at every N here; what is copied
/// is the CHOICE (the last column) and the fact that U is never materialised --
/// that is what keeps the cost linear in N instead of the O(N^2) the reference
/// once paid.
[[nodiscard]] inline Matrix3 estimate_essential_matrix(const Pixels& x1, const Pixels& x2,
                                                       Tolerance atol = kReferenceAtol) {
  if (!x1.allFinite()) {
    throw std::invalid_argument("x1 debe contener valores finitos");
  }
  if (!x2.allFinite()) {
    throw std::invalid_argument("x2 debe contener valores finitos");
  }
  detail::require_atol(atol);

  if (x1.rows() != x2.rows()) {
    throw std::invalid_argument("x1 y x2 deben tener el mismo número de correspondencias (" +
                                std::to_string(x1.rows()) + " frente a " +
                                std::to_string(x2.rows()) + ")");
  }
  if (x1.rows() < kMinCorrespondences) {
    throw std::invalid_argument("el método de 8 puntos necesita al menos " +
                                std::to_string(kMinCorrespondences) + " correspondencias (" +
                                std::to_string(x1.rows()) + " recibidas)");
  }

  const detail::Hartley normal1 = detail::hartley_normalize(x1);
  const detail::Hartley normal2 = detail::hartley_normalize(x2);

  Eigen::MatrixXd rows(x1.rows(), 9);
  for (Eigen::Index i = 0; i < x1.rows(); ++i) {
    for (int a = 0; a < 3; ++a) {
      for (int b = 0; b < 3; ++b) {
        rows(i, a * 3 + b) = normal2.homogeneous(i, a) * normal1.homogeneous(i, b);
      }
    }
  }

  const Eigen::JacobiSVD<Eigen::MatrixXd> svd(rows, Eigen::ComputeFullV);
  const Eigen::VectorXd null_vector = svd.matrixV().col(8);

  Matrix3 E_solution;
  for (int a = 0; a < 3; ++a) {
    for (int b = 0; b < 3; ++b) {
      E_solution(a, b) = null_vector[a * 3 + b];
    }
  }

  if (!E_solution.allFinite()) {
    throw std::invalid_argument("la estimación de E no es finita (entradas degeneradas)");
  }

  const Matrix3 E_raw = normal2.transform.transpose() * E_solution * normal1.transform;

  // Projection onto the essential manifold, after denormalising.
  const Eigen::JacobiSVD<Matrix3> svd_E(E_raw, Eigen::ComputeFullU | Eigen::ComputeFullV);
  const Vector3 singular = svd_E.singularValues();
  const double sigma = 0.5 * (singular[0] + singular[1]);

  if (sigma <= 0.0) {
    throw std::invalid_argument(
        "estimación degenerada: todas las correspondencias son consistentes con la matriz nula "
        "(sin información epipolar)");
  }

  Matrix3 diagonal = Matrix3::Zero();
  diagonal(0, 0) = sigma;
  diagonal(1, 1) = sigma;
  const Matrix3 E = svd_E.matrixU() * diagonal * svd_E.matrixV().transpose();

  return E / (E.norm() / kSqrt2);
}

/// Port of essential.decompose_essential_matrix: the four pose candidates of
/// T_{2<-1}, as a SET (see the header comment on why the order is not stable).
[[nodiscard]] inline Candidates decompose_essential_matrix(const Matrix3& E,
                                                           Tolerance atol = kReferenceAtol) {
  detail::require_atol(atol);
  detail::require_essential(E, atol);

  Eigen::JacobiSVD<Matrix3> svd(E, Eigen::ComputeFullU | Eigen::ComputeFullV);
  Matrix3 U = svd.matrixU();
  Matrix3 V = svd.matrixV();

  // THE correction: det(U)det(V) is an invariant of E, so when it is negative no
  // sign relabelling helps and E must be refactored as a valid SVD of -E.
  if (U.determinant() * V.determinant() < 0.0) {
    const Eigen::JacobiSVD<Matrix3> flipped(-E, Eigen::ComputeFullU | Eigen::ComputeFullV);
    U = flipped.matrixU();
    V = flipped.matrixV();
  }

  // Cosmetic, NOT the correction above: with s_3 = 0 the third column of U and V
  // can be flipped together without changing E, which fixes det(U) = det(V) = +1
  // and only decides which sign of t is paired with which rotation in the nominal
  // order. It changes neither R_proper nor R_twisted nor the SET -- the mutation
  // check marks it as undetectable and that is correct. Kept so the output matches
  // the documented order; the correct consumer is select_candidate, which scores.
  if (U.determinant() < 0.0) {
    U.col(2) *= -1.0;
    V.col(2) *= -1.0;
  }

  Matrix3 W;
  W << 0.0, -1.0, 0.0,
       1.0, 0.0, 0.0,
       0.0, 0.0, 1.0;

  const Matrix3 R_proper = U * W.transpose() * V.transpose();
  const Matrix3 R_twisted = U * W * V.transpose();
  const Vector3 t_hat = U.col(2);

  return Candidates{Candidate{R_proper, t_hat}, Candidate{R_proper, -t_hat},
                    Candidate{R_twisted, t_hat}, Candidate{R_twisted, -t_hat}};
}

/// Port of essential.select_candidate: the valid candidate by cheirality.
///
/// Triangulates with each candidate and counts the correspondences with positive
/// depth in BOTH cameras (§6.3). The winner must be unique, and it must leave at
/// least one point in front.
///
/// Note what is NOT checked here: the correspondence counts of pixels1 and
/// pixels2 are not compared against each other -- triangulate does that -- so the
/// error a caller sees for a mismatch still comes from the operation that needs
/// it.
[[nodiscard]] inline Candidate select_candidate(std::span<const Candidate> candidates,
                                                const Pixels& pixels1, const Pixels& pixels2,
                                                const Matrix3& K1, const Matrix3& K2,
                                                Tolerance atol = kReferenceAtol) {
  detail::require_atol(atol);
  camera::detail::require_intrinsic(K1, "K1");
  camera::detail::require_intrinsic(K2, "K2");
  triangulation::detail::require_pixels_finite(pixels1, "pixels1");
  triangulation::detail::require_pixels_finite(pixels2, "pixels2");

  if (candidates.empty()) {
    throw std::invalid_argument("se necesita al menos un candidato de pose");
  }

  std::vector<Candidate> checked;
  checked.reserve(candidates.size());
  for (const Candidate& candidate : candidates) {
    checked.push_back(detail::require_candidate(candidate.first, candidate.second));
  }

  std::vector<Eigen::Index> counts;
  counts.reserve(checked.size());

  for (const Candidate& pose : checked) {
    Eigen::Index in_front = 0;
    try {
      const Points points = triangulation::triangulate(
          pixels1, pixels2, K1, K2, se3::transformation_matrix(pose.first, pose.second), atol);

      for (Eigen::Index i = 0; i < points.rows(); ++i) {
        const double depth1 = points(i, 2);
        const Vector3 in_frame_two =
            pose.first * points.row(i).transpose() + pose.second;
        if (depth1 > 0.0 && in_frame_two[2] > 0.0) {
          ++in_front;
        }
      }
    } catch (const std::invalid_argument&) {
      in_front = 0;  // degenerate triangulation with this candidate
    }
    counts.push_back(in_front);
  }

  Eigen::Index best = 0;
  for (Eigen::Index i = 1; i < static_cast<Eigen::Index>(counts.size()); ++i) {
    if (counts[static_cast<size_t>(i)] > counts[static_cast<size_t>(best)]) {
      best = i;
    }
  }

  const Eigen::Index best_count = counts[static_cast<size_t>(best)];
  if (best_count == 0) {
    throw std::invalid_argument(
        "ningún candidato deja puntos con profundidad positiva en ambas cámaras: configuración "
        "degenerada o poses inválidas");
  }

  Eigen::Index ties = 0;
  for (const Eigen::Index count : counts) {
    if (count == best_count) {
      ++ties;
    }
  }
  if (ties > 1) {
    throw std::invalid_argument("quiralidad ambigua: " + std::to_string(ties) +
                                " candidatos empatan con " + std::to_string(best_count) +
                                " puntos delante");
  }

  return checked[static_cast<size_t>(best)];
}

/// Port of essential.estimate_relative_pose: estimate E (normalised eight-point),
/// decompose, and select by cheirality. Returns (R, unit t): the DIRECTION of t is
/// recovered, its magnitude is not observable from E (§6.2).
[[nodiscard]] inline Candidate estimate_relative_pose(const Pixels& pixels1, const Pixels& pixels2,
                                                      const Matrix3& K1, const Matrix3& K2,
                                                      Tolerance atol = kReferenceAtol) {
  camera::detail::require_intrinsic(K1, "K1");
  camera::detail::require_intrinsic(K2, "K2");
  triangulation::detail::require_pixels_finite(pixels1, "pixels1");
  triangulation::detail::require_pixels_finite(pixels2, "pixels2");

  const Pixels x1 = detail::normalize_pixels(pixels1, K1);
  const Pixels x2 = detail::normalize_pixels(pixels2, K2);

  const Matrix3 E = estimate_essential_matrix(x1, x2, atol);
  const Candidates candidates = decompose_essential_matrix(E, atol);

  return select_candidate(candidates, pixels1, pixels2, K1, K2, atol);
}

}  // namespace astra::essential
