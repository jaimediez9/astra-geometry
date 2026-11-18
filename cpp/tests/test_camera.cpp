// Property tests for the camera chapter: pinhole intrinsics, the extrinsic SE(3),
// projection, back-projection and the reprojection residual.
//
// The expected values are built with formulas written out HERE, never with
// camera.hpp itself: a test that compares the library against the library proves
// only that it is deterministic.
//
// The structural rule has no tolerance (§6.1): K[1,0] == 0 and K[2,:] == [0,0,1]
// are structure of the representation, so a matrix that deviates there is not a
// slightly wrong intrinsic matrix, it is not an intrinsic matrix at all.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <cmath>
#include <limits>
#include <stdexcept>

#include "astra/camera.hpp"
#include "astra/se3.hpp"
#include "astra/so3.hpp"
#include "test_helpers.hpp"

namespace {

using astra::Depths;
using astra::Matrix3;
using astra::Matrix4;
using astra::Pixels;
using astra::Points;
using astra::Vector3;

using astra::camera::backproject_pixels;
using astra::camera::intrinsic_matrix;
using astra::camera::is_intrinsic_matrix;
using astra::camera::project;
using astra::camera::project_points;
using astra::camera::reprojection_residual;
using astra::camera::world_to_camera;

const double kNotANumber = std::numeric_limits<double>::quiet_NaN();
const double kInfinity = std::numeric_limits<double>::infinity();

[[nodiscard]] Matrix3 sample_intrinsic() {
  // fx = 800, fy = 780, principal point (640, 360), skew 3.5: the same values the
  // fixtures use, so a reader can compare the two by eye.
  return intrinsic_matrix(800.0, 780.0, 640.0, 360.0, 3.5);
}

[[nodiscard]] Matrix4 sample_pose() {
  return astra::se3::transformation_matrix(
      astra::so3::rotation_matrix3D(Vector3(0.2, -0.4, 0.7), 0.55), Vector3(0.3, -0.1, 1.2));
}

[[nodiscard]] Points sample_points_cam() {
  Points points(4, 3);
  points << -0.8, 0.4, 5.0,
            1.2, -0.6, 6.5,
            0.05, 0.9, 4.0,
            -1.5, -1.1, 7.25;
  return points;
}

[[nodiscard]] Points sample_points_world() {
  Points points(4, 3);
  points << -0.75, -0.96, 7.35,
            1.34, -0.45, 4.57,
            -0.93, -0.81, 8.48,
            0.42, 0.31, 5.12;
  return points;
}

/// The pinhole model written term by term:
///   u = (fx X + s Y + cx Z) / Z,  v = (fy Y + cy Z) / Z,  with lambda = Z.
[[nodiscard]] Pixels reference_projection(const Points& points_cam, const Matrix3& K) {
  Pixels out(points_cam.rows(), 2);
  for (Eigen::Index i = 0; i < points_cam.rows(); ++i) {
    const double X = points_cam(i, 0);
    const double Y = points_cam(i, 1);
    const double Z = points_cam(i, 2);
    out(i, 0) = (K(0, 0) * X + K(0, 1) * Y + K(0, 2) * Z) / Z;
    out(i, 1) = (K(1, 1) * Y + K(1, 2) * Z) / Z;
  }
  return out;
}

/// The inverse written term by term: Y = (v - cy) Z / fy, X = ((u - cx) Z - s Y) / fx.
[[nodiscard]] Points reference_backprojection(const Pixels& pixels, const Matrix3& K,
                                              const Depths& depths) {
  Points out(pixels.rows(), 3);
  for (Eigen::Index i = 0; i < pixels.rows(); ++i) {
    const double Z = depths[i];
    const double Y = (pixels(i, 1) - K(1, 2)) * Z / K(1, 1);
    const double X = ((pixels(i, 0) - K(0, 2)) * Z - K(0, 1) * Y) / K(0, 0);
    out.row(i) << X, Y, Z;
  }
  return out;
}

}  // namespace

TEST_CASE("intrinsic_matrix builds K with an exact last row and subdiagonal", "[camera]") {
  const Matrix3 K = intrinsic_matrix(800.0, 780.0, 640.0, 360.0, 3.5);

  REQUIRE(K(0, 0) == 800.0);
  REQUIRE(K(0, 1) == 3.5);
  REQUIRE(K(0, 2) == 640.0);

  // Structure, not geometry: compared for exact equality, never with a tolerance.
  REQUIRE(K(1, 0) == 0.0);
  REQUIRE(K(1, 1) == 780.0);
  REQUIRE(K(1, 2) == 360.0);
  REQUIRE(K(2, 0) == 0.0);
  REQUIRE(K(2, 1) == 0.0);
  REQUIRE(K(2, 2) == 1.0);

  REQUIRE(is_intrinsic_matrix(K));
}

TEST_CASE("intrinsic_matrix treats skew as an optional correction term", "[camera]") {
  // The Python signature makes skew keyword-only with a default; the C++ mirror is
  // a trailing default. Both must give a DIFFERENT matrix from an explicit 0.0 only
  // in the skew entry, and the same matrix bit for bit when the default is spelled
  // out -- a tolerance-based comparison would not establish the latter.
  const Matrix3 implicit_skew = intrinsic_matrix(800.0, 780.0, 640.0, 360.0);
  const Matrix3 explicit_skew = intrinsic_matrix(800.0, 780.0, 640.0, 360.0, 0.0);

  REQUIRE(astra::test::all_bit_identical(implicit_skew, explicit_skew));
  REQUIRE(implicit_skew(0, 1) == 0.0);
  REQUIRE(is_intrinsic_matrix(implicit_skew));
}

TEST_CASE("intrinsic_matrix rejects non-positive focal lengths and non-finite inputs", "[camera]") {
  REQUIRE_THROWS_AS(intrinsic_matrix(0.0, 780.0, 640.0, 360.0), std::invalid_argument);
  REQUIRE_THROWS_AS(intrinsic_matrix(800.0, 0.0, 640.0, 360.0), std::invalid_argument);
  REQUIRE_THROWS_AS(intrinsic_matrix(-800.0, 780.0, 640.0, 360.0), std::invalid_argument);

  REQUIRE_THROWS_AS(intrinsic_matrix(kNotANumber, 780.0, 640.0, 360.0), std::invalid_argument);
  REQUIRE_THROWS_AS(intrinsic_matrix(800.0, 780.0, kInfinity, 360.0), std::invalid_argument);
  REQUIRE_THROWS_AS(intrinsic_matrix(800.0, 780.0, 640.0, 360.0, kNotANumber),
                    std::invalid_argument);
}

TEST_CASE("is_intrinsic_matrix rejects structure inside a tolerance", "[camera]") {
  const Matrix3 valid = sample_intrinsic();
  REQUIRE(is_intrinsic_matrix(valid));

  // The fixture's `bad_last_row` case: the focal lengths are fine and the deviation
  // is 1e-6, far inside any atol, yet the matrix must be rejected because the last
  // row is structure with a ZERO threshold.
  Matrix3 noisy_last_row = valid;
  noisy_last_row(2, 2) = 1.0 + 1e-6;
  REQUIRE_FALSE(is_intrinsic_matrix(noisy_last_row));

  // Same argument for the element below the diagonal.
  Matrix3 noisy_subdiagonal = valid;
  noisy_subdiagonal(1, 0) = 1e-9;
  REQUIRE_FALSE(is_intrinsic_matrix(noisy_subdiagonal));

  // A principal-point term leaking into the last row.
  Matrix3 noisy_row_entry = valid;
  noisy_row_entry(2, 0) = 1e-9;
  REQUIRE_FALSE(is_intrinsic_matrix(noisy_row_entry));

  // Signs, not tolerances: a zero or negative focal length is not a focal length.
  Matrix3 zero_fx = valid;
  zero_fx(0, 0) = 0.0;
  REQUIRE_FALSE(is_intrinsic_matrix(zero_fx));

  Matrix3 negative_fy = valid;
  negative_fy(1, 1) = -780.0;
  REQUIRE_FALSE(is_intrinsic_matrix(negative_fy));

  // A predicate returns false for a non-finite matrix rather than throwing.
  Matrix3 not_finite = valid;
  not_finite(0, 2) = kNotANumber;
  REQUIRE_FALSE(is_intrinsic_matrix(not_finite));
}

TEST_CASE("is_intrinsic_matrix accepts a non-zero skew", "[camera]") {
  Matrix3 skewed = sample_intrinsic();
  REQUIRE(skewed(0, 1) == 3.5);
  REQUIRE(is_intrinsic_matrix(skewed));

  Matrix3 large_skew = sample_intrinsic();
  large_skew(0, 1) = 120.0;
  REQUIRE(is_intrinsic_matrix(large_skew));
}

TEST_CASE("world_to_camera matches transform_points and names its own argument", "[camera]") {
  const Points points = sample_points_world();
  const Matrix4 T = sample_pose();

  const Points produced = world_to_camera(points, T);
  const Points expected = astra::se3::transform_points(points, T);
  REQUIRE(astra::test::all_bit_identical(produced, expected));

  // A matrix whose last row is not structural is not an SE(3), and the message
  // must name T_cam_from_world rather than the bare `T` of the transforms module.
  Matrix4 bad_row = T;
  bad_row(3, 0) = 1e-6;
  REQUIRE_THROWS_WITH(world_to_camera(points, bad_row),
                      Catch::Matchers::ContainsSubstring("T_cam_from_world"));
}

TEST_CASE("project_points reproduces the pinhole formula", "[camera]") {
  const Points points_cam = sample_points_cam();
  const Matrix3 K = sample_intrinsic();

  const Pixels produced = project_points(points_cam, K);
  const Pixels expected = reference_projection(points_cam, K);

  REQUIRE(produced.rows() == points_cam.rows());
  REQUIRE(produced.cols() == 2);
  REQUIRE(astra::test::matrices_close(produced, expected));
}

TEST_CASE("project composes the extrinsic with K, in that order", "[camera]") {
  const Points points_world = sample_points_world();
  const Matrix3 K = sample_intrinsic();
  const Matrix4 T = sample_pose();

  const Pixels composed = project_points(world_to_camera(points_world, T), K);
  const Pixels produced = project(points_world, K, T);
  REQUIRE(astra::test::all_bit_identical(produced, composed));

  // The frame direction is not symmetric: using the inverse transform must give a
  // different answer, so a port that silently inverted T would not pass.
  const Pixels with_inverse = project(points_world, K, astra::se3::inverse_transform(T));
  REQUIRE_FALSE(astra::test::matrices_close(produced, with_inverse, 1e-6));

  // Independently: rotate and translate by hand, then project term by term.
  const Matrix3 R = T.topLeftCorner<3, 3>();
  const Vector3 t = T.topRightCorner<3, 1>();
  Points points_cam(points_world.rows(), 3);
  for (Eigen::Index i = 0; i < points_world.rows(); ++i) {
    points_cam.row(i) = (R * points_world.row(i).transpose()).transpose() + t.transpose();
  }
  REQUIRE(astra::test::matrices_close(produced, reference_projection(points_cam, K)));
}

TEST_CASE("projection rejects points on or behind the image plane", "[camera]") {
  const Matrix3 K = sample_intrinsic();

  Points points(3, 3);
  points << 0.1, 0.2, 5.0,
            -0.3, 0.4, 0.0,
            0.0, 0.0, 4.0;

  REQUIRE_THROWS_WITH(project_points(points, K),
                      Catch::Matchers::ContainsSubstring("Z_c > 0"));

  points(1, 2) = -3.0;  // behind the camera
  REQUIRE_THROWS_WITH(project_points(points, K),
                      Catch::Matchers::ContainsSubstring("Z_c > 0"));

  // project propagates the same contract through the composition.
  const Points points_world = sample_points_world();
  const Matrix4 T = sample_pose();
  const Points points_cam = world_to_camera(points_world, T);
  Points with_zero = points_cam;
  with_zero(2, 2) = 0.0;
  REQUIRE_THROWS_WITH(project_points(with_zero, K),
                      Catch::Matchers::ContainsSubstring("Z_c > 0"));
}

TEST_CASE("project_points rejects a K that is not an intrinsic matrix", "[camera]") {
  const Points points_cam = sample_points_cam();

  Matrix3 broken = sample_intrinsic();
  broken(1, 0) = 1e-9;
  REQUIRE_THROWS_WITH(project_points(points_cam, broken),
                      Catch::Matchers::ContainsSubstring("intrínseca válida"));

  Matrix3 not_finite = sample_intrinsic();
  not_finite(0, 0) = kNotANumber;
  REQUIRE_THROWS_WITH(project_points(points_cam, not_finite),
                      Catch::Matchers::ContainsSubstring("finitos"));
}

TEST_CASE("backproject_pixels inverts the projection", "[camera]") {
  const Points points_cam = sample_points_cam();
  const Matrix3 K = sample_intrinsic();

  const Pixels pixels = reference_projection(points_cam, K);
  const Depths depths = points_cam.col(2);

  const Points produced = backproject_pixels(pixels, K, depths);
  REQUIRE(astra::test::matrices_close(produced, reference_backprojection(pixels, K, depths)));
  REQUIRE(astra::test::matrices_close(produced, points_cam));

  // Round trip through the library both ways.
  REQUIRE(astra::test::matrices_close(project_points(backproject_pixels(pixels, K, depths), K),
                                      pixels));

  // The depth is carried through verbatim: it is an input, not a recovered value.
  for (Eigen::Index i = 0; i < points_cam.rows(); ++i) {
    REQUIRE(produced(i, 2) == depths[i]);
  }
}

TEST_CASE("backproject_pixels validates depths against the pixels", "[camera]") {
  const Pixels pixels = project_points(sample_points_cam(), sample_intrinsic());
  const Matrix3 K = sample_intrinsic();

  Depths too_few(pixels.rows() - 1);
  too_few.setOnes();
  REQUIRE_THROWS_WITH(backproject_pixels(pixels, K, too_few),
                      Catch::Matchers::ContainsSubstring("una profundidad por píxel"));

  Depths not_positive = Depths::Ones(pixels.rows());
  not_positive[1] = 0.0;
  REQUIRE_THROWS_WITH(backproject_pixels(pixels, K, not_positive),
                      Catch::Matchers::ContainsSubstring("estrictamente positivo"));

  Depths negative = Depths::Ones(pixels.rows());
  negative[0] = -2.0;
  REQUIRE_THROWS_WITH(backproject_pixels(pixels, K, negative),
                      Catch::Matchers::ContainsSubstring("estrictamente positivo"));

  Depths not_finite = Depths::Ones(pixels.rows());
  not_finite[2] = kNotANumber;
  REQUIRE_THROWS_WITH(backproject_pixels(pixels, K, not_finite),
                      Catch::Matchers::ContainsSubstring("finitos"));
}

TEST_CASE("reprojection_residual is zero for self-projected pixels", "[camera]") {
  const Points points_world = sample_points_world();
  const Matrix3 K = sample_intrinsic();
  const Matrix4 T = sample_pose();

  const Pixels observed = project(points_world, K, T);
  const Depths residual = reprojection_residual(points_world, observed, K, T);

  REQUIRE(residual.size() == points_world.rows());
  REQUIRE(residual.cwiseAbs().maxCoeff() <= astra::test::kTolerance);

  // One pixel moved by a known amount: the residual is that distance, per
  // correspondence and not summed.
  Pixels shifted = observed;
  shifted(1, 0) += 3.0;
  shifted(2, 1) -= 4.0;
  const Depths moved = reprojection_residual(points_world, shifted, K, T);
  REQUIRE(moved[1] == 3.0);
  REQUIRE(moved[2] == 4.0);
  REQUIRE(moved[0] <= astra::test::kTolerance);
}

TEST_CASE("reprojection_residual requires one residual per correspondence", "[camera]") {
  const Points points_world = sample_points_world();
  const Matrix3 K = sample_intrinsic();
  const Matrix4 T = sample_pose();

  Pixels short_pixels = project(points_world, K, T).topRows(2);
  REQUIRE_THROWS_WITH(reprojection_residual(points_world, short_pixels, K, T),
                      Catch::Matchers::ContainsSubstring("mismo número de filas"));
}

TEST_CASE("the caller-buffer overloads agree with the mirror signatures", "[camera]") {
  // The buffer overloads are the zero-allocation path; they must be the same
  // operation, not a cheaper approximation of it. Bit equality is the strongest
  // statement available and it is the right one here: same code, different
  // destination.
  const Points points_world = sample_points_world();
  const Points points_cam = sample_points_cam();
  const Matrix3 K = sample_intrinsic();
  const Matrix4 T = sample_pose();

  Pixels projected_buffer(points_cam.rows(), 2);
  project_points(points_cam, K, projected_buffer);
  REQUIRE(astra::test::all_bit_identical(projected_buffer, project_points(points_cam, K)));

  Pixels projected_pose(points_world.rows(), 2);
  project(points_world, K, T, projected_pose);
  REQUIRE(astra::test::all_bit_identical(projected_pose, project(points_world, K, T)));

  const Pixels observed = project(points_world, K, T);
  Points unprojected_buffer(points_cam.rows(), 3);
  backproject_pixels(observed, K, Depths::Constant(observed.rows(), 5.0), unprojected_buffer);
  REQUIRE(astra::test::all_bit_identical(
      unprojected_buffer, backproject_pixels(observed, K, Depths::Constant(observed.rows(), 5.0))));

  Depths residual_buffer(observed.rows());
  reprojection_residual(points_world, observed, K, T, residual_buffer);
  REQUIRE(astra::test::all_bit_identical(residual_buffer,
                                         reprojection_residual(points_world, observed, K, T)));

  // A buffer with the wrong number of ROWS is a contract violation, not a silent
  // truncation. The width cannot be wrong: Pixels has two columns by type, and a
  // (N, 3) buffer would not bind to Ref<Pixels> at all.
  Pixels too_few_rows(points_cam.rows() - 1, 2);
  REQUIRE_THROWS_WITH(project_points(points_cam, K, too_few_rows),
                      Catch::Matchers::ContainsSubstring("una fila por punto"));
}
