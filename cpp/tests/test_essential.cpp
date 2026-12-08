// Property tests for the essential chapter: essential matrix, decomposition into
// the four candidates, and selection by cheirality.
//
// The ground truth is a scene with a KNOWN pose, and E is built BY HAND with an
// explicit skew product in the test -- never with essential.hpp -- so the
// orientation of the convention is checked against something the library did not
// produce. The decisive test is the epipolar residual: x_2^T E x_1 = 0 for the
// documented convention, and O(1) for the transposed one, which no round-trip
// test can detect.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "astra/camera.hpp"
#include "astra/essential.hpp"
#include "astra/se3.hpp"
#include "astra/so3.hpp"
#include "astra/tolerance.hpp"
#include "astra/triangulation.hpp"
#include "astra/types.hpp"
#include "test_helpers.hpp"

namespace {

using astra::Matrix3;
using astra::Matrix4;
using astra::Pixels;
using astra::Points;
using astra::Tolerance;
using astra::Vector3;
using astra::essential::Candidate;
using astra::essential::Candidates;

using astra::essential::decompose_essential_matrix;
using astra::essential::essential_matrix;
using astra::essential::estimate_essential_matrix;
using astra::essential::estimate_relative_pose;
using astra::essential::is_essential_matrix;
using astra::essential::select_candidate;

namespace se3 = astra::se3;

const double kNotANumber = std::numeric_limits<double>::quiet_NaN();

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

[[nodiscard]] Points scene_in_frame_one(Eigen::Index count) {
  Points points(count, 3);
  for (Eigen::Index i = 0; i < count; ++i) {
    const double a = static_cast<double>(i);
    points.row(i) << 0.6 * std::sin(0.9 * a) - 0.4, 0.5 * std::cos(1.3 * a), 4.0 + 0.9 * a;
  }
  return points;
}

/// The skew product written HERE, term by term: the independent reference for the
/// convention.
[[nodiscard]] Matrix3 skew(const Vector3& t) {
  Matrix3 out;
  out << 0.0, -t[2], t[1],
         t[2], 0.0, -t[0],
         -t[1], t[0], 0.0;
  return out;
}

[[nodiscard]] Matrix3 hand_built_essential(const Matrix3& R, const Vector3& t) {
  return skew(t) * R;
}

/// Normalised image coordinates: K = I is a valid intrinsic matrix (fx = fy = 1),
/// so project with it gives normalised coordinates directly.
[[nodiscard]] Pixels normalised(const Points& points, const Matrix4& T) {
  return astra::camera::project(points, Matrix3::Identity(), T);
}

/// The epipolar residual x_2^T E x_1, one value per correspondence.
[[nodiscard]] double worst_epipolar_residual(const Matrix3& E, const Pixels& x1,
                                             const Pixels& x2) {
  double worst = 0.0;
  for (Eigen::Index i = 0; i < x1.rows(); ++i) {
    const Vector3 h1(x1(i, 0), x1(i, 1), 1.0);
    const Vector3 h2(x2(i, 0), x2(i, 1), 1.0);
    worst = std::max(worst, std::abs(h2.dot(E * h1)));
  }
  return worst;
}

/// How many correspondences have positive depth in BOTH cameras with this pose.
[[nodiscard]] Eigen::Index in_front_count(const Candidate& pose, const Pixels& pixels1,
                                          const Pixels& pixels2) {
  const Points points = astra::triangulation::triangulate(
      pixels1, pixels2, Matrix3::Identity(), Matrix3::Identity(),
      se3::transformation_matrix(pose.first, pose.second));
  Eigen::Index front = 0;
  for (Eigen::Index i = 0; i < points.rows(); ++i) {
    const Vector3 in_two = pose.first * points.row(i).transpose() + pose.second;
    if (points(i, 2) > 0.0 && in_two[2] > 0.0) {
      ++front;
    }
  }
  return front;
}

}  // namespace

TEST_CASE("essential_matrix builds [t]_x R and satisfies the epipolar constraint", "[essential]") {
  const Matrix3 R = ground_truth_rotation();
  const Vector3 t = ground_truth_translation();

  const Matrix3 E = essential_matrix(R, t);

  // Independent reference: the skew product written out in this test.
  REQUIRE(astra::test::matrices_close(E, hand_built_essential(R, t), 1e-12));

  // Unscaled: the SCALE of E is ||t|| (its non-zero singular value), which is what
  // the reference means by "no normalizar". The Frobenius norm follows from
  // ||E||_F = sqrt(2) sigma, so it is sqrt(2) ||t|| -- an easy factor to get wrong,
  // which is why the test pins both quantities by name.
  REQUIRE(std::abs(E.norm() - astra::essential::kSqrt2 * t.norm()) <= 1e-12);

  // And the constraint that defines it, on a real scene.
  const Matrix4 T = se3::transformation_matrix(R, t);
  const Points scene = scene_in_frame_one(10);
  const Pixels x1 = normalised(scene, Matrix4::Identity());
  const Pixels x2 = normalised(scene, T);

  REQUIRE(worst_epipolar_residual(E, x1, x2) <= 1e-12);
  REQUIRE(is_essential_matrix(E));
}

TEST_CASE("the convention is [t]_x R, tied to T_{2<-1}, and not the transposed one",
          "[essential]") {
  // No centred round trip can see this: both products satisfy a symmetric-looking
  // test. Only the residual against a scene with a KNOWN pose separates them.
  const Matrix3 R = ground_truth_rotation();
  const Vector3 t = ground_truth_translation();
  const Matrix4 T = se3::transformation_matrix(R, t);
  const Points scene = scene_in_frame_one(8);

  const Pixels x1 = normalised(scene, Matrix4::Identity());
  const Pixels x2 = normalised(scene, T);

  const Matrix3 documented = hand_built_essential(R, t);  // [t]_x R
  const Matrix3 transposed = R * skew(t);                 // R [t]_x

  REQUIRE(worst_epipolar_residual(documented, x1, x2) <= 1e-12);
  REQUIRE(worst_epipolar_residual(transposed, x1, x2) > 1e-2);

  // The library agrees with the documented orientation.
  REQUIRE(astra::test::matrices_close(essential_matrix(R, t), documented, 1e-12));
}

TEST_CASE("essential_matrix validates its inputs", "[essential]") {
  const Matrix3 R = ground_truth_rotation();

  REQUIRE_THROWS_WITH(essential_matrix(R, Vector3::Zero()),
                      Catch::Matchers::ContainsSubstring("t no puede ser nulo"));

  Matrix3 broken = R;
  broken(0, 1) = 0.5;
  REQUIRE_THROWS_WITH(essential_matrix(broken, ground_truth_translation()),
                      Catch::Matchers::ContainsSubstring("rotación válida de SO(3)"));

  REQUIRE_THROWS_WITH(essential_matrix(R, Vector3(kNotANumber, 0.0, 1.0)),
                      Catch::Matchers::ContainsSubstring("finitos"));

  // The tolerance is checked at the point of use and R goes FIRST, exactly as in
  // the reference: with an invalid atol, is_rotation_matrix returns false and the
  // message names R, not atol. That ordering is the contract, not an accident.
  REQUIRE_THROWS_WITH(essential_matrix(R, ground_truth_translation(), Tolerance{-1.0}),
                      Catch::Matchers::ContainsSubstring("rotación válida de SO(3)"));

  // atol alone is still validated by the predicate and by estimate/decompose.
  REQUIRE_FALSE(is_essential_matrix(essential_matrix(R, ground_truth_translation()),
                                    Tolerance{-1.0}));
}

TEST_CASE("is_essential_matrix requires rank 2 with two equal singular values", "[essential]") {
  const Matrix3 R = ground_truth_rotation();
  const Matrix3 E = essential_matrix(R, ground_truth_translation());

  REQUIRE(is_essential_matrix(E));
  REQUIRE(is_essential_matrix(1e6 * E));   // scale invariant
  REQUIRE(is_essential_matrix(-E));        // sign invariant
  REQUIRE(is_essential_matrix(E / 3e4));

  REQUIRE_FALSE(is_essential_matrix(Matrix3::Identity()));  // rank 3

  Matrix3 unequal;
  unequal << 2.0, 0.0, 0.0,
             0.0, 1.0, 0.0,
             0.0, 0.0, 0.0;
  REQUIRE_FALSE(is_essential_matrix(unequal));  // sigma_1 != sigma_2

  Matrix3 zero = Matrix3::Zero();
  REQUIRE_FALSE(is_essential_matrix(zero));

  Matrix3 not_finite = E;
  not_finite(1, 1) = kNotANumber;
  REQUIRE_FALSE(is_essential_matrix(not_finite));

  REQUIRE_FALSE(is_essential_matrix(E, Tolerance{-1.0}));
}

TEST_CASE("estimate_essential_matrix recovers E at N = 8 and at N = 12", "[essential]") {
  // N = 8 is the case where the design matrix is 8x9 (WIDE): the min(m,n) = 8
  // singular values do NOT include the null direction, which lives in the last
  // column of V with no associated singular value. That is the shape rule the
  // reference had to fix, and eight points is the minimum the method accepts.
  const Matrix3 R = ground_truth_rotation();
  const Vector3 t = ground_truth_translation();
  const Matrix4 T = se3::transformation_matrix(R, t);
  const Matrix3 E_true = hand_built_essential(R, t);

  for (const Eigen::Index n : {Eigen::Index{8}, Eigen::Index{12}}) {
    const Points scene = scene_in_frame_one(n);
    const Pixels x1 = normalised(scene, Matrix4::Identity());
    const Pixels x2 = normalised(scene, T);

    const Matrix3 E = estimate_essential_matrix(x1, x2);

    // Compared up to the global sign E and -E are the same matrix (§6.2).
    const double same =
        (E / E.norm() - E_true / E_true.norm()).cwiseAbs().maxCoeff();
    const double flipped =
        (E / E.norm() + E_true / E_true.norm()).cwiseAbs().maxCoeff();
    REQUIRE(std::min(same, flipped) <= 1e-12);

    REQUIRE(is_essential_matrix(E));
    REQUIRE(std::abs(E.norm() - astra::essential::kSqrt2) <= 1e-12);
  }
}

TEST_CASE("estimate_essential_matrix rejects its degenerate inputs", "[essential]") {
  const Points scene = scene_in_frame_one(10);
  const Pixels x1 = normalised(scene, Matrix4::Identity());
  const Pixels x2 = x1;

  SECTION("fewer than eight correspondences") {
    REQUIRE_THROWS_WITH(estimate_essential_matrix(x1.topRows(7), x2.topRows(7)),
                        Catch::Matchers::ContainsSubstring("al menos 8 correspondencias"));
  }

  SECTION("mismatched counts") {
    REQUIRE_THROWS_WITH(estimate_essential_matrix(x1, x2.topRows(4)),
                        Catch::Matchers::ContainsSubstring("mismo número de correspondencias"));
  }

  SECTION("non-finite pixels") {
    Pixels broken = x1;
    broken(0, 1) = kNotANumber;
    REQUIRE_THROWS_WITH(estimate_essential_matrix(broken, x2),
                        Catch::Matchers::ContainsSubstring("finitos"));
  }

  SECTION("all correspondences coincident") {
    const Pixels same = Pixels::Constant(10, 2, 0.25);
    REQUIRE_THROWS_WITH(estimate_essential_matrix(same, same),
                        Catch::Matchers::ContainsSubstring("todas las correspondencias coinciden"));
  }

  SECTION("bad tolerance") {
    REQUIRE_THROWS_WITH(estimate_essential_matrix(x1, x2, Tolerance{kNotANumber}),
                        Catch::Matchers::ContainsSubstring("atol"));
  }
}

TEST_CASE("decompose_essential_matrix returns four proper rotations", "[essential]") {
  // The invariant that the sign correction exists for: whatever branch the SVD
  // picks, all four candidates must be in SO(3). Without it the twisted pair can
  // come out with det = -1, which is not a pose at all.
  const Matrix3 R = ground_truth_rotation();
  const Matrix3 E = hand_built_essential(R, ground_truth_translation());

  const Candidates candidates = decompose_essential_matrix(E);

  for (const Candidate& pose : candidates) {
    REQUIRE(astra::so3::is_rotation_matrix(pose.first));
    REQUIRE(pose.first.determinant() > 0.0);
    REQUIRE(std::abs(pose.first.determinant() - 1.0) <= 1e-12);
  }

  // The true rotation is in the set. The DIRECTION of t is NOT asserted on the
  // nominal index: with s_1 = s_2 the 2-D singular basis is not unique, so which
  // sign of t̂ lands next to R in the nominal order is not stable -- and E built
  // by hand (scale ||t||) and E estimated (scale sqrt2) can pick different
  // branches. What is invariant is the SET; the sign is resolved by
  // select_candidate, which scores all four.
  bool found_rotation = false;
  for (const Candidate& pose : candidates) {
    if (astra::test::matrices_close(pose.first, R, 1e-9)) {
      found_rotation = true;
      const Vector3 t_hat = ground_truth_translation() / ground_truth_translation().norm();
      const bool either_sign = astra::test::matrices_close(pose.second, t_hat, 1e-9) ||
                               astra::test::matrices_close(pose.second, -t_hat, 1e-9);
      REQUIRE(either_sign);
    }
  }
  REQUIRE(found_rotation);
}

TEST_CASE("exactly one candidate passes cheirality", "[essential]") {
  const Matrix3 R = ground_truth_rotation();
  const Vector3 t = ground_truth_translation();
  const Matrix4 T = se3::transformation_matrix(R, t);
  const Points scene = scene_in_frame_one(12);

  const Pixels x1 = normalised(scene, Matrix4::Identity());
  const Pixels x2 = normalised(scene, T);

  const Candidates candidates = decompose_essential_matrix(hand_built_essential(R, t));

  Eigen::Index winners = 0;
  for (const Candidate& pose : candidates) {
    if (in_front_count(pose, x1, x2) == x1.rows()) {
      ++winners;
    }
  }
  REQUIRE(winners == 1);

  const Candidate chosen = select_candidate(candidates, x1, x2, Matrix3::Identity(),
                                            Matrix3::Identity());

  REQUIRE(astra::test::matrices_close(chosen.first, R, 1e-9));
  REQUIRE(astra::test::matrices_close(chosen.second, t / t.norm(), 1e-9));
}

TEST_CASE("select_candidate rejects an ambiguous or empty winner", "[essential]") {
  const Matrix3 R = ground_truth_rotation();
  const Vector3 t = ground_truth_translation();
  const Matrix4 T = se3::transformation_matrix(R, t);
  const Points scene = scene_in_frame_one(10);
  const Pixels x1 = normalised(scene, Matrix4::Identity());
  const Pixels x2 = normalised(scene, T);

  const Candidates candidates = decompose_essential_matrix(hand_built_essential(R, t));

  // Both cases are built from what the scene MEASURES, not from an assumed index:
  // the nominal order of the four candidates is not stable (see the header), so
  // "the winner" and "the losers" have to be found by scoring, exactly as a
  // caller must.
  const Candidate winner =
      select_candidate(candidates, x1, x2, Matrix3::Identity(), Matrix3::Identity());

  std::vector<Candidate> losers;
  for (const Candidate& pose : candidates) {
    if (in_front_count(pose, x1, x2) == 0) {
      losers.push_back(pose);
    }
  }

  SECTION("two identical winning candidates tie") {
    const std::vector<Candidate> tied{winner, winner};
    REQUIRE_THROWS_WITH(select_candidate(tied, x1, x2, Matrix3::Identity(), Matrix3::Identity()),
                        Catch::Matchers::ContainsSubstring("quiralidad ambigua"));
  }

  SECTION("no candidate leaves points in front") {
    REQUIRE_FALSE(losers.empty());
    REQUIRE_THROWS_WITH(select_candidate(losers, x1, x2, Matrix3::Identity(), Matrix3::Identity()),
                        Catch::Matchers::ContainsSubstring("ningún candidato"));
  }

  SECTION("an empty candidate list") {
    const std::vector<Candidate> none;
    REQUIRE_THROWS_WITH(select_candidate(none, x1, x2, Matrix3::Identity(), Matrix3::Identity()),
                        Catch::Matchers::ContainsSubstring("al menos un candidato"));
  }

  SECTION("a candidate that is not a rotation") {
    Matrix3 broken = Matrix3::Identity();
    broken(0, 1) = 0.5;
    const std::vector<Candidate> invalid{Candidate{broken, Vector3(0.0, 0.0, 1.0)}};
    REQUIRE_THROWS_WITH(select_candidate(invalid, x1, x2, Matrix3::Identity(), Matrix3::Identity()),
                        Catch::Matchers::ContainsSubstring("rotación válida de SO(3)"));
  }

  SECTION("a candidate with a zero translation") {
    const std::vector<Candidate> invalid{Candidate{Matrix3::Identity(), Vector3::Zero()}};
    REQUIRE_THROWS_WITH(select_candidate(invalid, x1, x2, Matrix3::Identity(), Matrix3::Identity()),
                        Catch::Matchers::ContainsSubstring("traslación no nula"));
  }
}

TEST_CASE("estimate_relative_pose closes the pipeline up to scale", "[essential]") {
  const Matrix3 R = ground_truth_rotation();
  const Vector3 t = ground_truth_translation();
  const Matrix4 T = se3::transformation_matrix(R, t);
  const Points scene = scene_in_frame_one(12);

  const Pixels x1 = normalised(scene, Matrix4::Identity());
  const Pixels x2 = normalised(scene, T);

  const Candidate pose = estimate_relative_pose(x1, x2, Matrix3::Identity(), Matrix3::Identity());

  REQUIRE(astra::test::matrices_close(pose.first, R, 1e-9));

  // Only the DIRECTION of t is observable, and it must come with the right sign:
  // the opposite direction is a different pose, not a different scale.
  REQUIRE(std::abs(pose.second.norm() - 1.0) <= 1e-12);
  REQUIRE(astra::test::matrices_close(pose.second, t / t.norm(), 1e-9));

  // And the recovered pose reproduces the observations: triangulating with the
  // unit translation returns the scene SCALED by 1/||t||, because the magnitude
  // of t is exactly what E does not observe. That is the claim, stated with the
  // scaling in it instead of hidden.
  const Points reconstructed = astra::triangulation::triangulate(
      x1, x2, Matrix3::Identity(), Matrix3::Identity(),
      se3::transformation_matrix(pose.first, pose.second));
  REQUIRE(astra::test::matrices_close(reconstructed, scene / t.norm(), 1e-9));
}
