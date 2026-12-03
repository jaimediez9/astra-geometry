// Property tests for the estimation chapter (Kabsch 3D-3D).
//
// The expected transformation is built HERE with an explicit rotation matrix and
// an explicit translation, never with the function under test: a recovery test
// whose ground truth came from the estimator would only prove determinism.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <cmath>
#include <limits>
#include <stdexcept>

#include "astra/estimation.hpp"
#include "astra/se3.hpp"
#include "astra/so3.hpp"
#include "astra/tolerance.hpp"
#include "astra/types.hpp"
#include "test_helpers.hpp"

namespace {

using astra::Matrix3;
using astra::Matrix4;
using astra::Points;
using astra::Tolerance;
using astra::Vector3;
using astra::estimation::estimate_rigid_transform;

namespace se3 = astra::se3;

const double kNotANumber = std::numeric_limits<double>::quiet_NaN();

/// An explicit rotation: 30 degrees about Z, then 20 degrees about X. Written out
/// rather than built with so3::rotation_matrix3D so the ground truth does not
/// come from the library.
[[nodiscard]] Matrix3 ground_truth_rotation() {
  const double c1 = std::cos(0.5235987755982988);  // 30 deg
  const double s1 = std::sin(0.5235987755982988);
  const double c2 = std::cos(0.3490658503988659);  // 20 deg
  const double s2 = std::sin(0.3490658503988659);

  Matrix3 rz;
  rz << c1, -s1, 0.0,
        s1, c1, 0.0,
        0.0, 0.0, 1.0;

  Matrix3 rx;
  rx << 1.0, 0.0, 0.0,
        0.0, c2, -s2,
        0.0, s2, c2;

  return rx * rz;
}

[[nodiscard]] Vector3 ground_truth_translation() { return Vector3(1.4, -0.6, 0.35); }

/// A deterministic cloud that is neither collinear nor coplanar-degenerate.
[[nodiscard]] Points sample_cloud(Eigen::Index count) {
  Points points(count, 3);
  for (Eigen::Index i = 0; i < count; ++i) {
    const double a = static_cast<double>(i);
    points.row(i) << 0.31 * a - 0.07 * a * a * 0.01, std::sin(0.7 * a), 0.5 + 0.11 * a;
  }
  return points;
}

[[nodiscard]] Points apply(const Matrix3& R, const Vector3& t, const Points& points) {
  return se3::transform_points(points, se3::transformation_matrix(R, t));
}

[[nodiscard]] double rotation_error(const Matrix3& a, const Matrix3& b) {
  return (a - b).cwiseAbs().maxCoeff();
}

}  // namespace

TEST_CASE("estimate_rigid_transform recovers a known rigid transformation", "[estimation]") {
  const Points source = sample_cloud(12);
  const Matrix3 R = ground_truth_rotation();
  const Vector3 t = ground_truth_translation();
  const Points target = apply(R, t, source);

  const Matrix4 produced = estimate_rigid_transform(source, target);

  REQUIRE(astra::test::matrices_close(produced.topLeftCorner<3, 3>(), R, 1e-12));
  REQUIRE(astra::test::matrices_close(produced.topRightCorner<3, 1>(), t, 1e-12));

  // The result is an SE(3), and its last row is structure: exact, not tolerated.
  REQUIRE(produced(3, 0) == 0.0);
  REQUIRE(produced(3, 1) == 0.0);
  REQUIRE(produced(3, 2) == 0.0);
  REQUIRE(produced(3, 3) == 1.0);
  REQUIRE(astra::so3::is_rotation_matrix(produced.topLeftCorner<3, 3>()));

  // And the contract that names the direction: transforming the SOURCE with the
  // estimate reproduces the TARGET. The inverse would not.
  REQUIRE(astra::test::matrices_close(se3::transform_points(source, produced), target, 1e-12));
}

TEST_CASE("estimate_rigid_transform keeps the rotation proper under a reflection", "[estimation]") {
  // A mirror-valued pairing: the least-squares optimum over O(3) is a reflection.
  // Kabsch must return a proper rotation anyway (det = +1), which is what the
  // sign correction of the last singular vector exists for.
  //
  // The target is built BY HAND: se3::transformation_matrix correctly refuses a
  // determinant of -1, so routing this construction through it would test that
  // guard instead of the estimator.
  const Points source = sample_cloud(10);
  Matrix3 mirror = Matrix3::Identity();
  mirror(2, 2) = -1.0;
  const Vector3 t(0.2, -0.4, 0.1);

  Points target(source.rows(), 3);
  for (Eigen::Index i = 0; i < source.rows(); ++i) {
    target.row(i) = (mirror * source.row(i).transpose()).transpose() + t.transpose();
  }

  const Matrix3 R = estimate_rigid_transform(source, target).topLeftCorner<3, 3>();

  REQUIRE(astra::so3::is_rotation_matrix(R));
  REQUIRE(R.determinant() > 0.0);
  REQUIRE(std::abs(R.determinant() - 1.0) <= 1e-12);

  // It must NOT be the reflection: a port that skipped the correction returns
  // det = -1 and this fails.
  REQUIRE_FALSE(astra::test::matrices_close(R, mirror, 1e-6));
}

TEST_CASE("estimate_rigid_transform rejects degenerate correspondences", "[estimation]") {
  const Points source = sample_cloud(6);
  const Points target = apply(ground_truth_rotation(), ground_truth_translation(), source);

  SECTION("fewer than three correspondences") {
    REQUIRE_THROWS_WITH(estimate_rigid_transform(source.topRows(2), target.topRows(2)),
                        Catch::Matchers::ContainsSubstring("al menos 3 correspondencias"));
  }

  SECTION("collinear source") {
    Points collinear(5, 3);
    collinear << 0.0, 0.0, 0.0,
                 1.0, 2.0, 3.0,
                 2.0, 4.0, 6.0,
                 3.0, 6.0, 9.0,
                 4.0, 8.0, 12.0;
    REQUIRE_THROWS_WITH(estimate_rigid_transform(collinear, collinear),
                        Catch::Matchers::ContainsSubstring("colineales o coincidentes"));
  }

  SECTION("coincident source points") {
    const Points coincident = Points::Constant(5, 3, 0.25);
    REQUIRE_THROWS_WITH(estimate_rigid_transform(coincident, coincident),
                        Catch::Matchers::ContainsSubstring("colineales o coincidentes"));
  }

  SECTION("mismatched correspondence counts") {
    REQUIRE_THROWS_WITH(estimate_rigid_transform(source, target.topRows(4)),
                        Catch::Matchers::ContainsSubstring("mismo número de correspondencias"));
  }
}

TEST_CASE("estimate_rigid_transform validates its inputs and tolerance", "[estimation]") {
  const Points source = sample_cloud(6);
  const Points target = apply(ground_truth_rotation(), ground_truth_translation(), source);

  Points not_finite = source;
  not_finite(2, 1) = kNotANumber;
  REQUIRE_THROWS_WITH(estimate_rigid_transform(not_finite, target),
                      Catch::Matchers::ContainsSubstring("finitos"));

  // The tolerance contract of §7.2, checked at the point of use as in Python.
  REQUIRE_THROWS_WITH(estimate_rigid_transform(source, target, Tolerance{-1.0}),
                      Catch::Matchers::ContainsSubstring("atol"));
  REQUIRE_THROWS_WITH(estimate_rigid_transform(source, target, Tolerance{kNotANumber}),
                      Catch::Matchers::ContainsSubstring("atol"));

  // A zero tolerance is legal: it only forbids exact collinearity.
  REQUIRE_NOTHROW(estimate_rigid_transform(source, target, Tolerance{0.0}));
}

TEST_CASE("estimate_rigid_transform degrades monotonically with noise", "[estimation]") {
  // A bounded, monotone response to noise is the property the reference promises;
  // an exact-fit implementation would not show it, and a broken one would not be
  // monotone either.
  const Eigen::Index n = 60;
  Points source(n, 3);
  for (Eigen::Index i = 0; i < n; ++i) {
    const double a = static_cast<double>(i);
    source.row(i) << std::cos(0.37 * a), std::sin(0.11 * a), 0.2 * a - 3.0;
  }
  const Matrix3 R = ground_truth_rotation();
  const Vector3 t = ground_truth_translation();
  const Points clean = apply(R, t, source);

  auto noisy = [&](double amplitude) {
    Points out = clean;
    for (Eigen::Index i = 0; i < n; ++i) {
      const double s = std::sin(12.9898 * static_cast<double>(i) + amplitude);
      out(i, 0) += amplitude * s;
      out(i, 1) += amplitude * std::cos(7.233 * static_cast<double>(i));
      out(i, 2) += amplitude * s * 0.5;
    }
    return out;
  };

  const Matrix4 small_noise = estimate_rigid_transform(source, noisy(1e-3));
  const Matrix4 large_noise = estimate_rigid_transform(source, noisy(1e-2));

  const double small_error = rotation_error(small_noise.topLeftCorner<3, 3>(), R);
  const double large_error = rotation_error(large_noise.topLeftCorner<3, 3>(), R);

  REQUIRE(small_error <= 1e-2);
  REQUIRE(large_error > small_error);
}

TEST_CASE("estimate_rigid_transform is equivariant under a common translation", "[estimation]") {
  // Adding the same offset to both clouds cannot change the rotation, and the
  // translation must absorb it as t' = t + (I - R) offset. A port that forgot to
  // centre the clouds passes the first assertion and fails the second.
  const Points source = sample_cloud(9);
  const Matrix3 R = ground_truth_rotation();
  const Vector3 t = ground_truth_translation();
  const Points target = apply(R, t, source);

  const Vector3 offset(2.5, -1.25, 3.75);
  const Points source_shifted = source.rowwise() + offset.transpose();
  const Points target_shifted = target.rowwise() + offset.transpose();

  const Matrix4 base = estimate_rigid_transform(source, target);
  const Matrix4 shifted = estimate_rigid_transform(source_shifted, target_shifted);

  REQUIRE(astra::test::matrices_close(shifted.topLeftCorner<3, 3>(),
                                      base.topLeftCorner<3, 3>(), 1e-12));

  const Vector3 expected_shift =
      base.topRightCorner<3, 1>() + (Matrix3::Identity() - R) * offset;
  REQUIRE(astra::test::matrices_close(shifted.topRightCorner<3, 1>(), expected_shift, 1e-12));
}
