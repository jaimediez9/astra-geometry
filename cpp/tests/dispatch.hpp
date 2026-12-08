// Dispatch of the fixture `function` names onto the core, harness-side only.
//
// The table is 1:1 with the Python names on purpose: the port copies the API, so
// the dispatch is auditable line against line and no translation layer can hide
// a mismatch. Twenty-seven functions are reachable here: the twenty exercised by
// the SO(3)/SE(3)/quaternion subset and the seven of `camera`.

#pragma once

#include <Eigen/Core>

#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "astra/camera.hpp"
#include "astra/essential.hpp"
#include "astra/estimation.hpp"
#include "astra/quaternion.hpp"
#include "astra/se3.hpp"
#include "astra/so3.hpp"
#include "astra/triangulation.hpp"
#include "fixture_io.hpp"

namespace astra::harness {

/// Modules of the fixture file that this spike does not cover. They must be
/// reported, never silently skipped.
[[nodiscard]] inline bool is_module_in_scope(const std::string& module) {
  return module == "rotation" || module == "transforms" || module == "quaternions" ||
         module == "camera" || module == "estimation" || module == "triangulation" ||
         module == "essential";
}

// Every value crosses into the comparison as an Eigen::MatrixXd: a vector keeps
// its column shape and a point batch keeps (N, 3), so the shape check in
// compare_close is meaningful rather than always true.
[[nodiscard]] inline Eigen::MatrixXd to_matrix(const Matrix2& m) { return m; }
[[nodiscard]] inline Eigen::MatrixXd to_matrix(const Matrix3& m) { return m; }
[[nodiscard]] inline Eigen::MatrixXd to_matrix(const Matrix4& m) { return m; }
[[nodiscard]] inline Eigen::MatrixXd to_matrix(const Vector3& v) { return v; }
[[nodiscard]] inline Eigen::MatrixXd to_matrix(const Vector4& v) { return v; }
[[nodiscard]] inline Eigen::MatrixXd to_matrix(const Points& p) { return p; }
/// (N, 2) image coordinates keep their width, so a (N, 3) or (N, 1) mismatch is
/// a shape failure instead of a silent pass.
[[nodiscard]] inline Eigen::MatrixXd to_matrix(const Pixels& p) { return p; }
/// (N,) quantities cross as a column, which is the shape a flat fixture array
/// has when read by as_matrix. Documented in types.hpp and pinned by a test.
[[nodiscard]] inline Eigen::MatrixXd to_matrix(const Depths& d) { return d; }
/// 3x4 projection matrices keep their shape, so a (4, 4) or (3, 3) mismatch is a
/// failure instead of a silent pass.
[[nodiscard]] inline Eigen::MatrixXd to_matrix(const triangulation::ProjectionMatrix& p) {
  return p;
}

/// Call the operation named by the fixture. Throws fixture_error for an unknown
/// name -- a silent skip would be exactly the kind of gap this harness exists to
/// expose.
[[nodiscard]] inline Value dispatch(const std::string& function, const json& inputs) {
  // SO(3)
  if (function == "is_rotation_matrix") {
    return so3::is_rotation_matrix(matrix3_from(inputs, "R"));
  }
  if (function == "rotation_matrix3D") {
    return to_matrix(so3::rotation_matrix3D(vector3_from(inputs, "axis"), as_scalar(inputs, "theta")));
  }
  if (function == "rotation_matrix2D") {
    return to_matrix(so3::rotation_matrix2D(as_scalar(inputs, "theta")));
  }
  if (function == "compose_rotations") {
    return to_matrix(so3::compose_rotations(matrix3_from(inputs, "R1"), matrix3_from(inputs, "R2")));
  }
  if (function == "inverse_rotation") {
    return to_matrix(so3::inverse_rotation(matrix3_from(inputs, "R")));
  }
  if (function == "rotate_points") {
    return to_matrix(so3::rotate_points(points_from(inputs, "points"), vector3_from(inputs, "axis"),
                                        as_scalar(inputs, "theta")));
  }

  // quaternions
  if (function == "is_unit_quaternion") {
    return quaternion::is_unit_quaternion(vector4_from(inputs, "q"));
  }
  if (function == "normalize_quaternion") {
    return to_matrix(quaternion::normalize_quaternion(vector4_from(inputs, "q")));
  }
  if (function == "conjugate_quaternion") {
    return to_matrix(quaternion::conjugate_quaternion(vector4_from(inputs, "q")));
  }
  if (function == "quaternion_multiply") {
    return to_matrix(quaternion::quaternion_multiply(vector4_from(inputs, "q1"),
                                                     vector4_from(inputs, "q2")));
  }
  if (function == "rotation_matrix_to_quaternion") {
    return to_matrix(quaternion::rotation_matrix_to_quaternion(matrix3_from(inputs, "R")));
  }
  if (function == "quaternion_to_rotation_matrix") {
    return to_matrix(quaternion::quaternion_to_rotation_matrix(vector4_from(inputs, "q")));
  }

  // SE(3)
  if (function == "is_transformation_matrix") {
    return se3::is_transformation_matrix(matrix4_from(inputs, "T"));
  }
  if (function == "transformation_matrix") {
    return to_matrix(se3::transformation_matrix(matrix3_from(inputs, "R"), vector3_from(inputs, "t")));
  }
  if (function == "identity_transform") {
    return to_matrix(se3::identity_transform());
  }
  if (function == "rotation_part") {
    return to_matrix(se3::rotation_part(matrix4_from(inputs, "T")));
  }
  if (function == "translation_part") {
    return to_matrix(se3::translation_part(matrix4_from(inputs, "T")));
  }
  if (function == "compose_transforms") {
    return to_matrix(
        se3::compose_transforms(matrix4_from(inputs, "T1"), matrix4_from(inputs, "T2")));
  }
  if (function == "inverse_transform") {
    return to_matrix(se3::inverse_transform(matrix4_from(inputs, "T")));
  }
  if (function == "transform_points") {
    return to_matrix(
        se3::transform_points(points_from(inputs, "points"), matrix4_from(inputs, "T")));
  }

  // camera
  if (function == "is_intrinsic_matrix") {
    return camera::is_intrinsic_matrix(matrix3_from(inputs, "K"));
  }
  if (function == "intrinsic_matrix") {
    // `skew` is optional in the signature and present in every fixture; read it
    // defensively so a future vector may omit it and get the default.
    const double skew = inputs.contains("skew") ? as_scalar(inputs, "skew") : 0.0;
    return to_matrix(camera::intrinsic_matrix(as_scalar(inputs, "fx"), as_scalar(inputs, "fy"),
                                              as_scalar(inputs, "cx"), as_scalar(inputs, "cy"),
                                              skew));
  }
  if (function == "world_to_camera") {
    return to_matrix(camera::world_to_camera(points_from(inputs, "points_world"),
                                             matrix4_from(inputs, "T_cam_from_world")));
  }
  if (function == "project_points") {
    return to_matrix(
        camera::project_points(points_from(inputs, "points_cam"), matrix3_from(inputs, "K")));
  }
  if (function == "project") {
    return to_matrix(camera::project(points_from(inputs, "points_world"),
                                     matrix3_from(inputs, "K"),
                                     matrix4_from(inputs, "T_cam_from_world")));
  }
  if (function == "backproject_pixels") {
    return to_matrix(camera::backproject_pixels(pixels_from(inputs, "pixels"),
                                                matrix3_from(inputs, "K"),
                                                depths_from(inputs, "depths")));
  }
  if (function == "reprojection_residual") {
    return to_matrix(camera::reprojection_residual(
        points_from(inputs, "points_world"), pixels_from(inputs, "pixels_observed"),
        matrix3_from(inputs, "K"), matrix4_from(inputs, "T_cam_from_world")));
  }

  // estimation
  if (function == "estimate_rigid_transform") {
    // The reference default atol, exactly as the Python dispatch calls it: the
    // fixture's own `atol` is a COMPARISON tolerance and is never forwarded.
    return to_matrix(estimation::estimate_rigid_transform(points_from(inputs, "source"),
                                                          points_from(inputs, "target")));
  }

  // triangulation
  if (function == "projection_matrix") {
    return to_matrix(triangulation::projection_matrix(matrix3_from(inputs, "K"),
                                                      matrix4_from(inputs, "T_cam_from_world")));
  }
  if (function == "triangulate") {
    return to_matrix(triangulation::triangulate(
        pixels_from(inputs, "pixels1"), pixels_from(inputs, "pixels2"),
        matrix3_from(inputs, "K1"), matrix3_from(inputs, "K2"),
        matrix4_from(inputs, "T_2_from_1")));
  }
  if (function == "triangulate_points") {
    return to_matrix(triangulation::triangulate_points(
        pixels_from(inputs, "pixels1"), pixels_from(inputs, "pixels2"),
        projection_from(inputs, "P1"), projection_from(inputs, "P2")));
  }

  // essential
  if (function == "is_essential_matrix") {
    return essential::is_essential_matrix(matrix3_from(inputs, "E"));
  }
  if (function == "essential_matrix") {
    return to_matrix(essential::essential_matrix(matrix3_from(inputs, "R"),
                                                 vector3_from(inputs, "t")));
  }
  if (function == "estimate_essential_matrix") {
    return to_matrix(essential::estimate_essential_matrix(pixels_from(inputs, "x1"),
                                                          pixels_from(inputs, "x2")));
  }
  if (function == "select_candidate") {
    const std::vector<CandidateInput> raw = candidates_from(inputs, "candidates");
    std::vector<essential::Candidate> candidates;
    candidates.reserve(raw.size());
    for (const CandidateInput& entry : raw) {
      candidates.push_back(essential::Candidate{entry.rotation, entry.translation});
    }

    const essential::Candidate pose = essential::select_candidate(
        std::span<const essential::Candidate>(candidates), pixels_from(inputs, "pixels1"),
        pixels_from(inputs, "pixels2"), matrix3_from(inputs, "K1"), matrix3_from(inputs, "K2"));
    return Compound{pose.first, pose.second};
  }
  if (function == "estimate_relative_pose") {
    const essential::Candidate pose = essential::estimate_relative_pose(
        pixels_from(inputs, "pixels1"), pixels_from(inputs, "pixels2"),
        matrix3_from(inputs, "K1"), matrix3_from(inputs, "K2"));
    // A COMPOUND result, compared part by part: R and t. Handing back a
    // concatenated matrix would let a transposition pass.
    return Compound{pose.first, pose.second};
  }

  throw fixture_error("function '" + function + "' is not dispatched by this spike");
}

}  // namespace astra::harness
