// Property tests for the triangulation chapter (linear DLT, two views).
//
// The expected geometry is built from a scene with a KNOWN position in the frame
// of camera 1 and projected through camera.hpp: the round trip is scene ->
// pixels -> triangulate -> scene, so an error in either direction shows up.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <cmath>
#include <limits>
#include <stdexcept>

#include "astra/camera.hpp"
#include "astra/se3.hpp"
#include "astra/so3.hpp"
#include "astra/triangulation.hpp"
#include "astra/types.hpp"
#include "test_helpers.hpp"

namespace {

using astra::Matrix3;
using astra::Matrix4;
using astra::Pixels;
using astra::Points;
using astra::ProjectionMatrix;
using astra::Vector3;
using astra::triangulation::projection_matrix;
using astra::triangulation::triangulate;
using astra::triangulation::triangulate_points;

namespace se3 = astra::se3;

[[nodiscard]] Matrix3 sample_intrinsic() {
  return astra::camera::intrinsic_matrix(800.0, 780.0, 640.0, 360.0, 3.5);
}

[[nodiscard]] Matrix3 other_intrinsic() {
  return astra::camera::intrinsic_matrix(760.0, 750.0, 620.0, 340.0, 0.0);
}

[[nodiscard]] Matrix4 relative_pose() {
  return se3::transformation_matrix(
      astra::so3::rotation_matrix3D(Vector3(0.2, -0.4, 0.7), 0.55), Vector3(0.3, -0.1, 1.2));
}

/// Scene points expressed in the frame of camera 1, all in front of it.
[[nodiscard]] Points scene_in_frame_one(Eigen::Index count) {
  Points points(count, 3);
  for (Eigen::Index i = 0; i < count; ++i) {
    const double a = static_cast<double>(i);
    points.row(i) << 0.6 * std::sin(0.9 * a) - 0.4, 0.5 * std::cos(1.3 * a), 4.0 + 0.9 * a;
  }
  return points;
}

}  // namespace

TEST_CASE("projection_matrix builds P = K [R | t] with the right shape", "[triangulation]") {
  const Matrix3 K = sample_intrinsic();
  const Matrix4 T = relative_pose();

  const ProjectionMatrix P = projection_matrix(K, T);

  // Built independently: K times the first three rows of T.
  const ProjectionMatrix expected = K * T.topRows<3>();
  REQUIRE(astra::test::matrices_close(P, expected, 1e-12));

  // The last row of P is the last row of K times [R|t], i.e. the rotation's third
  // row: structure inherited from K, not a free parameter.
  REQUIRE(astra::test::matrices_close(P.row(2), T.row(2).leftCols<4>(), 1e-12));

  // Invalid inputs are rejected with their own names.
  Matrix3 broken = K;
  broken(1, 0) = 1e-9;
  REQUIRE_THROWS_WITH(projection_matrix(broken, T),
                      Catch::Matchers::ContainsSubstring("intrínseca válida"));

  Matrix4 bad_row = T;
  bad_row(3, 1) = 1e-9;
  REQUIRE_THROWS_WITH(projection_matrix(K, bad_row),
                      Catch::Matchers::ContainsSubstring("T_cam_from_world"));
}

TEST_CASE("triangulate recovers a scene with a known position in frame 1", "[triangulation]") {
  const Matrix3 K1 = sample_intrinsic();
  const Matrix3 K2 = other_intrinsic();
  const Matrix4 T_2_from_1 = relative_pose();
  const Points scene = scene_in_frame_one(6);

  // Pixels through the camera chapter, each camera with its own intrinsics and
  // pose; the scene is expressed in frame 1, so camera 1's pose is the identity.
  const Pixels pixels1 = astra::camera::project(scene, K1, Matrix4::Identity());
  const Pixels pixels2 = astra::camera::project(scene, K2, T_2_from_1);

  const Points produced = triangulate(pixels1, pixels2, K1, K2, T_2_from_1);

  REQUIRE(produced.rows() == scene.rows());
  REQUIRE(astra::test::matrices_close(produced, scene, 1e-8));

  // The frame is the one of camera 1: every depth is positive there.
  for (Eigen::Index i = 0; i < produced.rows(); ++i) {
    REQUIRE(produced(i, 2) > 0.0);
  }
}

TEST_CASE("triangulate_points matches the composed form", "[triangulation]") {
  const Matrix3 K1 = sample_intrinsic();
  const Matrix3 K2 = other_intrinsic();
  const Matrix4 T_2_from_1 = relative_pose();
  const Points scene = scene_in_frame_one(5);

  const Pixels pixels1 = astra::camera::project(scene, K1, Matrix4::Identity());
  const Pixels pixels2 = astra::camera::project(scene, K2, T_2_from_1);

  const ProjectionMatrix P1 = projection_matrix(K1, Matrix4::Identity());
  const ProjectionMatrix P2 = projection_matrix(K2, T_2_from_1);

  const Points direct = triangulate_points(pixels1, pixels2, P1, P2);
  const Points composed = triangulate(pixels1, pixels2, K1, K2, T_2_from_1);
  REQUIRE(astra::test::all_bit_identical(direct, composed));

  // And the caller-buffer overload agrees bit for bit with the mirror signature.
  Points buffer(pixels1.rows(), 3);
  triangulate_points(pixels1, pixels2, P1, P2, astra::kReferenceAtol, buffer);
  REQUIRE(astra::test::all_bit_identical(buffer, direct));
}

TEST_CASE("triangulation rejects coincident optical centres", "[triangulation]") {
  // Same camera twice: the rows of A are combinations of the rows of P and the
  // common centre lies in the null space, so the rank drops from 3 to 2. This is
  // the correctivo B case and it must be named as such, not as "infinity".
  const Matrix3 K = sample_intrinsic();
  const ProjectionMatrix P = projection_matrix(K, relative_pose());
  const Pixels pixels = astra::camera::project(scene_in_frame_one(4), K, relative_pose());

  REQUIRE_THROWS_WITH(triangulate_points(pixels, pixels, P, P),
                      Catch::Matchers::ContainsSubstring("centros ópticos"));
}

TEST_CASE("triangulation rejects a point at infinity", "[triangulation]") {
  // Same orientation, baseline along the optical axis: the rays are parallel and
  // the homogeneous coordinate vanishes. The rank is still 3, so the message must
  // be the infinity one -- the two reasons stay distinguishable.
  const Matrix3 K = sample_intrinsic();
  Matrix4 along_axis = Matrix4::Identity();
  along_axis(2, 3) = 1.0;

  const ProjectionMatrix P1 = projection_matrix(K, Matrix4::Identity());
  const ProjectionMatrix P2 = projection_matrix(K, along_axis);

  Pixels pixels1(3, 2);
  pixels1 << 400.0, 300.0,
             640.0, 360.0,
             800.0, 420.0;

  REQUIRE_THROWS_WITH(triangulate_points(pixels1, pixels1, P1, P2),
                      Catch::Matchers::ContainsSubstring("infinito"));
}

TEST_CASE("the rank criterion is scale invariant", "[triangulation]") {
  // The rank test must be ADIMENSIONAL. Scaling K and the pixels by a factor
  // leaves the geometry identical -- only the units change -- so the same scene
  // must triangulate. An absolute sigma threshold stops being meaningful here:
  // once sigma_2 falls below it, a perfectly valid configuration is rejected.
  // This is the test that separates kRankRatio*sigma_0 from a bare kRankRatio;
  // no fixture vector can, because the fixture's scale keeps both criteria in
  // agreement. The factor is chosen from a MEASURED probe of the system: at
  // s=1e-15 this well-conditioned configuration gives sigma_2 ~ 2.6e-13, above
  // the relative threshold (1e-12 * 1.2e-12) and BELOW a bare 1e-12, so the two
  // criteria disagree and only the correct one accepts.
  const double s = 1e-15;

  const Matrix3 K = sample_intrinsic();
  Matrix3 K_scaled = K;
  K_scaled.row(0) *= s;
  K_scaled.row(1) *= s;
  // Structure survives the scaling: K[1,0] stays 0 and the last row stays exact.
  REQUIRE(K_scaled(1, 0) == 0.0);
  REQUIRE(K_scaled(2, 0) == 0.0);
  REQUIRE(K_scaled(2, 1) == 0.0);
  REQUIRE(K_scaled(2, 2) == 1.0);
  REQUIRE(astra::camera::is_intrinsic_matrix(K_scaled));

  const Matrix4 T = relative_pose();
  const Points scene = scene_in_frame_one(6);

  const Pixels pixels1 = astra::camera::project(scene, K_scaled, Matrix4::Identity());
  const Pixels pixels2 = astra::camera::project(scene, K_scaled, T);

  // Same geometry in different units: the recovered scene is unchanged.
  const Points produced = triangulate(pixels1, pixels2, K_scaled, K_scaled, T);
  REQUIRE(astra::test::matrices_close(produced, scene, 1e-8));
}

TEST_CASE("triangulation validates counts, buffers and inputs", "[triangulation]") {
  const Matrix3 K = sample_intrinsic();
  const ProjectionMatrix P1 = projection_matrix(K, Matrix4::Identity());
  const ProjectionMatrix P2 = projection_matrix(K, relative_pose());
  const Pixels pixels = astra::camera::project(scene_in_frame_one(5), K, relative_pose());

  SECTION("mismatched correspondence counts") {
    REQUIRE_THROWS_WITH(triangulate_points(pixels, pixels.topRows(3), P1, P2),
                        Catch::Matchers::ContainsSubstring("mismo número de correspondencias"));
  }

  SECTION("buffer with the wrong number of rows") {
    Points short_buffer(pixels.rows() - 1, 3);
    REQUIRE_THROWS_WITH(triangulate_points(pixels, pixels, P1, P2, astra::kReferenceAtol,
                                           short_buffer),
                        Catch::Matchers::ContainsSubstring("una fila por correspondencia"));
  }

  SECTION("non-finite pixels") {
    Pixels broken = pixels;
    broken(1, 0) = std::numeric_limits<double>::quiet_NaN();
    REQUIRE_THROWS_WITH(triangulate_points(broken, pixels, P1, P2),
                        Catch::Matchers::ContainsSubstring("finitos"));
  }
}
