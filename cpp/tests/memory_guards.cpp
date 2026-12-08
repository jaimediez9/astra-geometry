// Allocation guards and the measurements they support.
//
// This translation unit replaces operator new/new[]/delete and overrides
// eigen_assert, so memory_guard.hpp comes FIRST: it must be processed before any
// Eigen header.

#include "memory_guard.hpp"

#include <catch2/catch_test_macros.hpp>

#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <new>
#include <string>
#include <vector>

#include "astra/camera.hpp"
#include "astra/essential.hpp"
#include "astra/estimation.hpp"
#include "astra/quaternion.hpp"
#include "astra/se3.hpp"
#include "astra/so3.hpp"
#include "astra/triangulation.hpp"
#include "test_helpers.hpp"

// --- layer 1: the C++ allocator ---------------------------------------------
// Replaced here rather than interposed: it is portable, and it is what sees the
// standard library and our own code. Eigen does NOT use operator new (it calls
// aligned_malloc, which reaches std::malloc), so this layer alone would miss
// every Eigen allocation -- which is the complementarity the report claims.

namespace {

inline void note_cxx_allocation() noexcept {
  auto& counters = astra::guard::counters();
  if (counters.armed.load(std::memory_order_relaxed)) {
    counters.cxx_allocations.fetch_add(1, std::memory_order_relaxed);
  }
}

/// Results are accumulated here, with volatile semantics and external linkage, so
/// that the optimiser cannot eliminate the call being measured. Without a sink
/// this whole measurement would be vacuous at -O2: a pure function whose result
/// nobody reads is exactly what a compiler is entitled to delete.
volatile double g_result_sink = 0.0;

template <typename Derived>
[[nodiscard]] double consume(const Eigen::MatrixBase<Derived>& value) noexcept {
  return value.derived().sum();
}

}  // namespace

void* operator new(std::size_t size) {
  note_cxx_allocation();
  void* pointer = std::malloc(size == 0 ? 1 : size);
  if (pointer == nullptr) {
    throw std::bad_alloc();
  }
  return pointer;
}

void* operator new[](std::size_t size) {
  // Implemented independently rather than delegating to operator new: a
  // replacement that hands a scalar-new pointer to array-delete is a mismatched
  // pair, which the compiler flags (and rightly so).
  note_cxx_allocation();
  void* pointer = std::malloc(size == 0 ? 1 : size);
  if (pointer == nullptr) {
    throw std::bad_alloc();
  }
  return pointer;
}

void* operator new(std::size_t size, std::align_val_t alignment) {
  note_cxx_allocation();
  const std::size_t align = static_cast<std::size_t>(alignment);
  const std::size_t rounded = ((size == 0 ? 1 : size) + align - 1) / align * align;
  void* pointer = std::aligned_alloc(align, rounded);
  if (pointer == nullptr) {
    throw std::bad_alloc();
  }
  return pointer;
}

void* operator new[](std::size_t size, std::align_val_t alignment) {
  note_cxx_allocation();
  const std::size_t align = static_cast<std::size_t>(alignment);
  const std::size_t rounded = ((size == 0 ? 1 : size) + align - 1) / align * align;
  void* pointer = std::aligned_alloc(align, rounded);
  if (pointer == nullptr) {
    throw std::bad_alloc();
  }
  return pointer;
}

#if defined(__GNUC__) && !defined(__clang__)
// GCC's -Wmismatched-new-delete cannot see that the operator new above is
// implemented on top of std::malloc, so it flags the matching std::free. The
// pairing here IS malloc/free by construction, which is exactly what the warning
// exists to catch elsewhere, so it is silenced for these definitions only rather
// than "fixed" with a mismatched allocator.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmismatched-new-delete"
#endif

void operator delete(void* pointer) noexcept { std::free(pointer); }
void operator delete[](void* pointer) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::size_t) noexcept { std::free(pointer); }
void operator delete[](void* pointer, std::size_t) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::align_val_t) noexcept { std::free(pointer); }
void operator delete[](void* pointer, std::align_val_t) noexcept { std::free(pointer); }

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

// --- layers 2 and 3 ----------------------------------------------------------

namespace astra::guard {

namespace {

void report_and_abort(const char* condition, const char* file, int line) noexcept {
  // Reachable only when no guard is armed, i.e. a genuine Eigen assertion
  // outside a measurement. Allocation-free on purpose.
  std::fprintf(stderr, "astra guard: assertion failed (%s) at %s:%d\n", condition, file, line);
  std::abort();
}

}  // namespace

void on_eigen_assert_failure(const char* condition, const char* file, int line) {
  if (counters().armed.load(std::memory_order_relaxed)) {
    counters().eigen_violations.fetch_add(1, std::memory_order_relaxed);
    return;
  }
  report_and_abort(condition, file, line);
}

const MallocLayer& malloc_layer() noexcept {
  static const MallocLayer layer = [] {
    MallocLayer resolved;
    resolved.reset =
        reinterpret_cast<MallocLayer::VoidFn>(dlsym(RTLD_DEFAULT, "astra_malloc_guard_reset"));
    resolved.arm =
        reinterpret_cast<MallocLayer::VoidFn>(dlsym(RTLD_DEFAULT, "astra_malloc_guard_arm"));
    resolved.disarm =
        reinterpret_cast<MallocLayer::VoidFn>(dlsym(RTLD_DEFAULT, "astra_malloc_guard_disarm"));
    resolved.count =
        reinterpret_cast<MallocLayer::CountFn>(dlsym(RTLD_DEFAULT, "astra_malloc_guard_count"));
    return resolved;
  }();
  return layer;
}

void arm() noexcept {
  // Resolve the layer FIRST: dlsym may allocate, and that allocation belongs to
  // the harness, not to the operation under measurement.
  const bool malloc_available = malloc_layer().available();
  if (malloc_available && malloc_layer().reset != nullptr) {
    malloc_layer().reset();
  }

  counters().cxx_allocations.store(0, std::memory_order_relaxed);
  counters().eigen_violations.store(0, std::memory_order_relaxed);
  counters().armed.store(true, std::memory_order_relaxed);

  if (malloc_available) {
    malloc_layer().arm();
  }
  // Eigen 3.4.0 checks this as the first statement of aligned_malloc(), but it
  // is an eigen_assert: it does nothing unless this target is compiled without
  // NDEBUG. See the CMake target and the header comment.
  Eigen::internal::set_is_malloc_allowed(false);
}

void disarm() noexcept {
  Eigen::internal::set_is_malloc_allowed(true);
  if (malloc_layer().available()) {
    malloc_layer().disarm();
  }
  counters().armed.store(false, std::memory_order_relaxed);
}

long cxx_allocations() noexcept {
  return counters().cxx_allocations.load(std::memory_order_relaxed);
}

long eigen_violations() noexcept {
  return counters().eigen_violations.load(std::memory_order_relaxed);
}

long malloc_allocations() noexcept {
  return malloc_layer().available() ? malloc_layer().count() : -1;
}

bool malloc_layer_available() noexcept { return malloc_layer().available(); }

const char* malloc_layer_platform() noexcept {
  using PlatformFn = const char* (*)();
  static const PlatformFn fn =
      reinterpret_cast<PlatformFn>(dlsym(RTLD_DEFAULT, "astra_malloc_guard_platform"));
  return fn != nullptr ? fn() : "unavailable (interposer not preloaded)";
}

}  // namespace astra::guard

// --- inputs used by the measurements ----------------------------------------

namespace {

using astra::Depths;
using astra::Matrix3;
using astra::Matrix4;
using astra::Pixels;
using astra::Points;
using astra::Vector3;
using astra::Vector4;
using astra::essential::Candidate;

const Vector3 kAxis(0.3, -0.5, 0.81);
const double kTheta = 0.7;
const Matrix4 kTransform = astra::se3::transformation_matrix(
    astra::so3::rotation_matrix3D(kAxis, kTheta), Vector3(0.1, -0.2, 0.3));
const Vector4 kUnitQuaternion(1.0, 0.0, 0.0, 0.0);
const Vector4 kQuaternionB(0.5, 0.5, 0.5, 0.5);

[[nodiscard]] Points make_points(Eigen::Index count) {
  Points points(count, 3);
  for (Eigen::Index i = 0; i < count; ++i) {
    const double x = static_cast<double>(i) * 0.01;
    points.row(i) << x, -x, 1.0 + x;
  }
  return points;
}

/// Image coordinates in front of a 640x480 sensor with the fixture's intrinsics:
/// the depths used with them are positive by construction, so a measurement never
/// fails on a contract violation instead of on an allocation.
const Matrix3 kIntrinsic = astra::camera::intrinsic_matrix(800.0, 780.0, 640.0, 360.0, 3.5);

[[nodiscard]] Pixels make_pixels(Eigen::Index count) {
  Pixels pixels(count, 2);
  for (Eigen::Index i = 0; i < count; ++i) {
    const double u = static_cast<double>(i) * 0.01;
    pixels.row(i) << 320.0 + u, 240.0 - u;
  }
  return pixels;
}

[[nodiscard]] Depths make_depths(Eigen::Index count) {
  return Depths::Constant(count, 5.0);
}

/// A cloud that spans two dimensions: make_points above traces a straight line
/// (x, -x, 1+x), which estimation CORRECTLY rejects as degenerate. Same shape,
/// different construction, so a measurement never fails on a contract violation.
[[nodiscard]] Points make_cloud(Eigen::Index count) {
  Points points(count, 3);
  for (Eigen::Index i = 0; i < count; ++i) {
    const double a = static_cast<double>(i);
    points.row(i) << 0.31 * a - 0.0007 * a * a, std::sin(0.7 * a), 0.5 + 0.11 * a;
  }
  return points;
}

/// A bounded, genuinely 3-D scene: x, y and z all vary, nothing walks behind the
/// camera, and the points stay distinct at any N. The repeated pattern of
/// make_bounded_scene is not enough for the essential chapter -- repeating eight
/// distinct points leaves a degenerate configuration where the quiralidad ties.
[[nodiscard]] Points make_volumetric_scene(Eigen::Index count) {
  Points points(count, 3);
  for (Eigen::Index i = 0; i < count; ++i) {
    const double a = static_cast<double>(i);
    points.row(i) << 0.4 * std::sin(0.13 * a), 0.35 * std::cos(0.09 * a),
        5.0 + 1.5 * std::sin(0.02 * a) + 0.5 * std::cos(0.05 * a);
  }
  return points;
}

struct Measurement {
  long eigen{0};
  long malloc_layer{-1};  ///< -1 means NOT MEASURED, never "none"
  long cxx_new{0};
};

/// Run the callable with every available layer armed and collect the counts.
/// No Catch2 machinery is used inside the guarded region: the assertion
/// framework is part of the harness and allocates as such.
template <typename Callable>
[[nodiscard]] Measurement measure(Callable&& callable) {
  astra::guard::arm();
  callable();
  astra::guard::disarm();

  Measurement measurement;
  measurement.eigen = astra::guard::eigen_violations();
  measurement.malloc_layer = astra::guard::malloc_allocations();
  measurement.cxx_new = astra::guard::cxx_allocations();
  return measurement;
}

void report(const char* label, Eigen::Index n, const Measurement& measurement) {
  std::printf("MEMORY op=%-30s n=%-6ld eigen_runtime=%-3ld malloc_layer=%-3ld cxx_new=%-3ld\n",
              label, static_cast<long>(n), measurement.eigen, measurement.malloc_layer,
              measurement.cxx_new);
}

[[nodiscard]] bool no_allocation_anywhere(const Measurement& measurement) {
  return measurement.eigen == 0 && measurement.cxx_new == 0 && measurement.malloc_layer <= 0;
}

}  // namespace

// --- controls ----------------------------------------------------------------

TEST_CASE("positive control: the guards detect allocations they must detect", "[guard][control]") {
  // Without this, "no allocations detected" is unfalsifiable: a guard that never
  // fires proves nothing about the code it is supposed to watch.
  const bool malloc_available = astra::guard::malloc_layer_available();
  std::printf("GUARD malloc_layer_available=%s platform=%s\n", malloc_available ? "yes" : "no",
              astra::guard::malloc_layer_platform());

  SECTION("a dynamic Eigen matrix is seen by the Eigen layer and the malloc layer") {
    const Measurement measurement = measure([] {
      Eigen::MatrixXd dynamic = Eigen::MatrixXd::Zero(8, 8);
      dynamic(0, 0) = 1.0;
      g_result_sink = consume(dynamic);
    });
    report("CONTROL Eigen::MatrixXd(8,8)", 8, measurement);

    REQUIRE(measurement.eigen > 0);
    if (malloc_available) {
      REQUIRE(measurement.malloc_layer > 0);
    }
    // ...and layer 1 does NOT see it, because Eigen does not use operator new.
    // That is the evidence that the layers complement each other.
    REQUIRE(measurement.cxx_new == 0);
  }

  SECTION("a std::vector is seen by the operator new layer") {
    const Measurement measurement = measure([] {
      const std::size_t length = static_cast<std::size_t>(g_result_sink) + 100;
      std::vector<double> values(length, 1.0);
      g_result_sink = values[0] + values.back();
    });
    report("CONTROL std::vector<double>(100)", 100, measurement);
    REQUIRE(measurement.cxx_new > 0);
    if (malloc_available) {
      REQUIRE(measurement.malloc_layer > 0);
    }
  }

  SECTION("a std::string is seen by the operator new layer") {
    const Measurement measurement = measure([] {
      // The length comes from a volatile read so that the optimiser cannot fold
      // the whole construction away: with a literal size, the first version of
      // this control measured zero allocations because the string never existed.
      const std::size_t length = static_cast<std::size_t>(g_result_sink) + 100;
      std::string text(length, 'x');
      g_result_sink = static_cast<double>(text.size()) + static_cast<double>(text.front());
    });
    report("CONTROL std::string(100)", 100, measurement);
    REQUIRE(measurement.cxx_new > 0);
  }
}

TEST_CASE("the Eigen layer is armed rather than vacuous", "[guard][control]") {
  // The most important layer depends on eigen_assert being live, which depends
  // on this target NOT being compiled with NDEBUG: Eigen defines EIGEN_NO_DEBUG
  // from NDEBUG and turns eigen_assert into a no-op. If someone changed that,
  // this test fails instead of the report quietly showing zero.
#if defined(NDEBUG)
  FAIL("memory_guards was compiled with NDEBUG: the Eigen layer is vacuous");
#else
  const Measurement measurement = measure([] {
    Eigen::MatrixXd dynamic = Eigen::MatrixXd::Ones(4, 4);
    g_result_sink = consume(dynamic);
  });
  REQUIRE(measurement.eigen > 0);
#endif
}

// --- the operations ----------------------------------------------------------

TEST_CASE("the fixed-size operations make no dynamic allocation", "[guard][memory]") {
  // The twenty operations that return fixed-size values. rotate_points and
  // transform_points are measured separately, because their contract is to
  // return a new (N, 3) array.
  struct Case {
    const char* label;
    Measurement measurement;
  };
  std::vector<Case> cases;

  cases.push_back({"is_rotation_matrix", measure([] {
                     const Matrix3 R = Matrix3::Identity();
                     g_result_sink = astra::so3::is_rotation_matrix(R) ? 1.0 : 0.0;
                   })});
  cases.push_back({"rotation_matrix3D", measure([] {
                     const Matrix3 R = astra::so3::rotation_matrix3D(kAxis, kTheta);
                     g_result_sink = consume(R);
                   })});
  cases.push_back({"rotation_matrix2D", measure([] {
                     const astra::Matrix2 R = astra::so3::rotation_matrix2D(kTheta);
                     g_result_sink = R.sum();
                   })});
  cases.push_back({"compose_rotations", measure([] {
                     const Matrix3 R = astra::so3::compose_rotations(Matrix3::Identity(),
                                                                    Matrix3::Identity());
                     g_result_sink = consume(R);
                   })});
  cases.push_back({"inverse_rotation", measure([] {
                     const Matrix3 R = astra::so3::inverse_rotation(Matrix3::Identity());
                     g_result_sink = consume(R);
                   })});
  cases.push_back({"is_unit_quaternion", measure([] {
                     g_result_sink = astra::quaternion::is_unit_quaternion(kUnitQuaternion) ? 1.0 : 0.0;
                   })});
  cases.push_back({"normalize_quaternion", measure([] {
                     const Vector4 q = astra::quaternion::normalize_quaternion(Vector4(2.0, 0.0, 0.0, 1.0));
                     g_result_sink = consume(q);
                   })});
  cases.push_back({"conjugate_quaternion", measure([] {
                     const Vector4 q = astra::quaternion::conjugate_quaternion(kUnitQuaternion);
                     g_result_sink = consume(q);
                   })});
  cases.push_back({"quaternion_multiply", measure([] {
                     const Vector4 q = astra::quaternion::quaternion_multiply(kUnitQuaternion, kQuaternionB);
                     g_result_sink = consume(q);
                   })});
  cases.push_back({"rotation_matrix_to_quaternion", measure([] {
                     const Vector4 q = astra::quaternion::rotation_matrix_to_quaternion(Matrix3::Identity());
                     g_result_sink = consume(q);
                   })});
  cases.push_back({"quaternion_to_rotation_matrix", measure([] {
                     const Matrix3 R = astra::quaternion::quaternion_to_rotation_matrix(kQuaternionB);
                     g_result_sink = consume(R);
                   })});
  cases.push_back({"is_transformation_matrix", measure([] {
                     g_result_sink = astra::se3::is_transformation_matrix(kTransform) ? 1.0 : 0.0;
                   })});
  cases.push_back({"transformation_matrix", measure([] {
                     const Matrix4 T = astra::se3::transformation_matrix(Matrix3::Identity(), Vector3::Zero());
                     g_result_sink = consume(T);
                   })});
  cases.push_back({"identity_transform", measure([] {
                     const Matrix4 T = astra::se3::identity_transform();
                     g_result_sink = consume(T);
                   })});
  cases.push_back({"rotation_part", measure([] {
                     const Matrix3 R = astra::se3::rotation_part(kTransform);
                     g_result_sink = consume(R);
                   })});
  cases.push_back({"translation_part", measure([] {
                     const Vector3 t = astra::se3::translation_part(kTransform);
                     g_result_sink = consume(t);
                   })});
  cases.push_back({"compose_transforms", measure([] {
                     const Matrix4 T = astra::se3::compose_transforms(kTransform, kTransform);
                     g_result_sink = consume(T);
                   })});
  cases.push_back({"inverse_transform", measure([] {
                     const Matrix4 T = astra::se3::inverse_transform(kTransform);
                     g_result_sink = consume(T);
                   })});
  // camera: the two fixed-size operations. The K contract and the construction
  // are structure and signs, so nothing here may allocate.
  cases.push_back({"is_intrinsic_matrix", measure([] {
                     g_result_sink = astra::camera::is_intrinsic_matrix(kIntrinsic) ? 1.0 : 0.0;
                   })});
  cases.push_back({"intrinsic_matrix", measure([] {
                     const Matrix3 K =
                         astra::camera::intrinsic_matrix(800.0, 780.0, 640.0, 360.0, 3.5);
                     g_result_sink = consume(K);
                   })});

  int failures = 0;
  for (const auto& entry : cases) {
    report(entry.label, 1, entry.measurement);
    if (!no_allocation_anywhere(entry.measurement)) {
      ++failures;
    }
  }
  REQUIRE(failures == 0);
}

TEST_CASE("the point-batch operations allocate a constant number of times", "[guard][memory]") {
  // Their contract is to return a new (N, 3) array, so the useful claim is not
  // "zero allocations" but "the count does not grow with N": one result buffer
  // and no per-point scratch. The exact value is reported rather than assumed.
  constexpr Eigen::Index kSmall = 3;
  constexpr Eigen::Index kLarge = 2000;

  const Points small = make_points(kSmall);
  const Points large = make_points(kLarge);

  const Measurement small_rotate = measure([&] {
    const Points moved = astra::so3::rotate_points(small, kAxis, kTheta);
    g_result_sink = consume(moved);
  });
  const Measurement large_rotate = measure([&] {
    const Points moved = astra::so3::rotate_points(large, kAxis, kTheta);
    g_result_sink = consume(moved);
  });
  const Measurement small_transform = measure([&] {
    const Points moved = astra::se3::transform_points(small, kTransform);
    g_result_sink = consume(moved);
  });
  const Measurement large_transform = measure([&] {
    const Points moved = astra::se3::transform_points(large, kTransform);
    g_result_sink = consume(moved);
  });

  report("rotate_points", kSmall, small_rotate);
  report("rotate_points", kLarge, large_rotate);
  report("transform_points", kSmall, small_transform);
  report("transform_points", kLarge, large_transform);

  // The count is the claim: identical for N = 3 and N = 2000.
  REQUIRE(small_rotate.eigen == large_rotate.eigen);
  REQUIRE(small_transform.eigen == large_transform.eigen);
  REQUIRE(small_rotate.eigen <= 4);
  REQUIRE(small_transform.eigen <= 4);
  REQUIRE(small_rotate.cxx_new == 0);
  REQUIRE(small_transform.cxx_new == 0);
  if (astra::guard::malloc_layer_available()) {
    REQUIRE(small_rotate.malloc_layer == large_rotate.malloc_layer);
    REQUIRE(small_transform.malloc_layer == large_transform.malloc_layer);
  }
}

TEST_CASE("the camera batch operations allocate a constant number of times", "[guard][memory]") {
  // Same claim as above, and the same reason for it: the contract of the mirror
  // signatures is to RETURN a new array, so the honest statement is "constant in
  // N", never "zero". The exact count is reported: project composes two
  // operations and therefore uses two buffers, and reprojection_residual projects
  // internally before taking the norm.
  constexpr Eigen::Index kSmall = 3;
  constexpr Eigen::Index kLarge = 2000;

  const Points small_points = make_points(kSmall);
  const Points large_points = make_points(kLarge);
  const Pixels small_pixels = make_pixels(kSmall);
  const Pixels large_pixels = make_pixels(kLarge);
  const Depths small_depths = make_depths(kSmall);
  const Depths large_depths = make_depths(kLarge);

  struct Case {
    const char* label;
    Measurement small;
    Measurement large;
    long budget;  ///< upper bound for the mirror signature
  };
  std::vector<Case> cases;

  cases.push_back({"project_points",
                   measure([&] { g_result_sink = consume(astra::camera::project_points(small_points, kIntrinsic)); }),
                   measure([&] { g_result_sink = consume(astra::camera::project_points(large_points, kIntrinsic)); }),
                   1});
  cases.push_back({"world_to_camera",
                   measure([&] { g_result_sink = consume(astra::camera::world_to_camera(small_points, kTransform)); }),
                   measure([&] { g_result_sink = consume(astra::camera::world_to_camera(large_points, kTransform)); }),
                   1});
  cases.push_back({"project",
                   measure([&] { g_result_sink = consume(astra::camera::project(small_points, kIntrinsic, kTransform)); }),
                   measure([&] { g_result_sink = consume(astra::camera::project(large_points, kIntrinsic, kTransform)); }),
                   2});
  cases.push_back({"backproject_pixels",
                   measure([&] { g_result_sink = consume(astra::camera::backproject_pixels(small_pixels, kIntrinsic, small_depths)); }),
                   measure([&] { g_result_sink = consume(astra::camera::backproject_pixels(large_pixels, kIntrinsic, large_depths)); }),
                   1});
  cases.push_back({"reprojection_residual",
                   measure([&] { g_result_sink = consume(astra::camera::reprojection_residual(small_points, small_pixels, kIntrinsic, kTransform)); }),
                   measure([&] { g_result_sink = consume(astra::camera::reprojection_residual(large_points, large_pixels, kIntrinsic, kTransform)); }),
                   3});

  for (const auto& entry : cases) {
    report(entry.label, kSmall, entry.small);
    report(entry.label, kLarge, entry.large);

    // The claim is the CONSTRAINT, not a remembered constant: the count does not
    // grow with N.
    REQUIRE(entry.small.eigen == entry.large.eigen);
    REQUIRE(entry.small.eigen <= entry.budget);
    REQUIRE(entry.small.cxx_new == 0);
    if (astra::guard::malloc_layer_available()) {
      REQUIRE(entry.small.malloc_layer == entry.large.malloc_layer);
    }
  }
}

TEST_CASE("the caller-buffer overloads make no dynamic allocation", "[guard][memory]") {
  // This is the strong claim of the batch policy, and it rests on the guards of
  // this file being armed -- which the positive controls above establish. The
  // exception is stated in the same place it is measured: project and
  // reprojection_residual still build a camera-frame (or projected) buffer, so
  // they are one allocation, not zero.
  constexpr Eigen::Index kN = 4000;

  const Points points = make_points(kN);
  const Pixels pixels = make_pixels(kN);
  const Depths depths = make_depths(kN);

  Pixels pixels_out(kN, 2);
  Points points_out(kN, 3);
  Depths residual_out(kN);

  const Measurement project_points_buffer = measure([&] {
    astra::camera::project_points(points, kIntrinsic, pixels_out);
    g_result_sink = pixels_out(0, 0);
  });
  const Measurement backproject_buffer = measure([&] {
    astra::camera::backproject_pixels(pixels, kIntrinsic, depths, points_out);
    g_result_sink = points_out(0, 2);
  });
  const Measurement project_buffer = measure([&] {
    astra::camera::project(points, kIntrinsic, kTransform, pixels_out);
    g_result_sink = pixels_out(0, 1);
  });
  const Measurement residual_buffer = measure([&] {
    astra::camera::reprojection_residual(points, pixels, kIntrinsic, kTransform, residual_out);
    g_result_sink = residual_out(0);
  });

  report("project_points (buffer)", kN, project_points_buffer);
  report("backproject_pixels (buffer)", kN, backproject_buffer);
  report("project (buffer)", kN, project_buffer);
  report("reprojection_residual (buffer)", kN, residual_buffer);

  REQUIRE(no_allocation_anywhere(project_points_buffer));
  REQUIRE(no_allocation_anywhere(backproject_buffer));

  // Not zero, and said so: project builds the camera-frame (N, 3) buffer and the
  // projected (N, 2) one; the residual overload builds the projection and writes
  // the residuals into the caller's buffer. Both numbers are MEASURED, and the
  // measurement is what the comment quotes.
  REQUIRE(project_buffer.eigen == 1);
  REQUIRE(residual_buffer.eigen == 2);
  REQUIRE(project_buffer.cxx_new == 0);
  REQUIRE(residual_buffer.cxx_new == 0);
}

TEST_CASE("estimate_rigid_transform allocates a constant number of times", "[guard][memory]") {
  // It RETURNS a fixed-size Matrix4, but the algorithm centres both clouds and
  // factorises them, so the honest claim is "constant in N", not zero. The
  // number is reported and then pinned at what was measured.
  constexpr Eigen::Index kSmall = 4;
  constexpr Eigen::Index kLarge = 2000;

  const Points small_source = make_cloud(kSmall);
  const Points large_source = make_cloud(kLarge);
  const Points small_target = make_cloud(kSmall).rowwise() + Vector3(0.1, 0.2, 0.3).transpose();
  const Points large_target = make_cloud(kLarge).rowwise() + Vector3(0.1, 0.2, 0.3).transpose();

  const Measurement small = measure([&] {
    const Matrix4 T = astra::estimation::estimate_rigid_transform(small_source, small_target);
    g_result_sink = consume(T);
  });
  const Measurement large = measure([&] {
    const Matrix4 T = astra::estimation::estimate_rigid_transform(large_source, large_target);
    g_result_sink = consume(T);
  });

  report("estimate_rigid_transform", kSmall, small);
  report("estimate_rigid_transform", kLarge, large);

  REQUIRE(small.eigen == large.eigen);
  // MEASURED, not assumed: 16 at N = 4 and 16 at N = 2000. The count is not one
  // per buffer -- Eigen's dynamic JacobiSVD owns an internal workspace it does
  // not expose -- so it is pinned at the measurement with headroom rather than
  // decomposed into a story about which allocation is which. The load-bearing
  // claim is the equality above.
  REQUIRE(small.eigen <= 16);
  REQUIRE(small.cxx_new == 0);
  if (astra::guard::malloc_layer_available()) {
    REQUIRE(small.malloc_layer == large.malloc_layer);
  }
}

TEST_CASE("the triangulation batch operations allocate a constant number of times",
          "[guard][memory]") {
  constexpr Eigen::Index kN = 2000;

  const astra::ProjectionMatrix P1 =
      astra::triangulation::projection_matrix(kIntrinsic, Matrix4::Identity());
  const astra::ProjectionMatrix P2 =
      astra::triangulation::projection_matrix(kIntrinsic, kTransform);

  // Real correspondences, generated through the camera chapter, so the measured
  // path cannot die on a degeneracy instead of on an allocation. The scene is
  // bounded and repeated: make_cloud grows without limit and, at N = 2000, walks
  // behind the camera once kTransform is applied.
  Points scene(kN, 3);
  for (Eigen::Index i = 0; i < kN; ++i) {
    const double a = static_cast<double>(i % 50);
    scene.row(i) << 0.3 * a - 7.5, std::sin(0.7 * a), 4.0 + 0.2 * a;
  }
  const Pixels pixels1 = astra::camera::project(scene, kIntrinsic, Matrix4::Identity());
  const Pixels pixels2 = astra::camera::project(scene, kIntrinsic, kTransform);
  Points out(kN, 3);

  const Measurement buffer = measure([&] {
    astra::triangulation::triangulate_points(pixels1, pixels2, P1, P2, astra::kReferenceAtol, out);
    g_result_sink = out(0, 2);
  });
  const Measurement mirror = measure([&] {
    const Points produced = astra::triangulation::triangulate_points(pixels1, pixels2, P1, P2);
    g_result_sink = consume(produced);
  });

  report("triangulate_points (buffer)", kN, buffer);
  report("triangulate_points", kN, mirror);

  // The caller-buffer path is the strong claim; the mirror form returns one array.
  REQUIRE(no_allocation_anywhere(buffer));
  REQUIRE(mirror.eigen <= 1);
  REQUIRE(mirror.cxx_new == 0);
}

TEST_CASE("the essential operations allocate a bounded number of times", "[guard][memory]") {
  // estimate_essential_matrix is the only operation in the library that forces a
  // DYNAMIC-size SVD (the (N, 9) design matrix); estimate_relative_pose composes it
  // with decompose and select.
  //
  // Measured, and NOT a constant: Eigen's JacobiSVD allocates in blocks whose
  // number depends on the size it is handed, so the count FLUCTUATES with N (17 at
  // N = 8, 15 at N = 2000, same code). Pinning equality across sizes would be a
  // false assertion that passes today and fails on a different Eigen build. What is
  // true and load-bearing is that the count is BOUNDED -- it does not scale with N
  // -- so three sizes are measured and each is held under the same ceiling.
  //
  // select_candidate itself makes exactly two C++ allocations, constant in N: the
  // vector of validated candidates and the vector of per-candidate counts. That is
  // why estimate_relative_pose reports cxx_new = 2 rather than 0.
  const Matrix3 K = kIntrinsic;
  const Matrix4 T = kTransform;

  struct Size {
    Eigen::Index n;
    Measurement estimate;
    Measurement pose;
  };
  std::vector<Size> sizes;

  for (const Eigen::Index n : {Eigen::Index{8}, Eigen::Index{100}, Eigen::Index{2000}}) {
    const Points scene = make_volumetric_scene(n);
    const Pixels x1 = astra::camera::project(scene, K, Matrix4::Identity());
    const Pixels x2 = astra::camera::project(scene, K, T);

    Measurement estimate = measure([&] {
      const Matrix3 E = astra::essential::estimate_essential_matrix(x1, x2);
      g_result_sink = consume(E);
    });
    Measurement pose = measure([&] {
      const Candidate candidate =
          astra::essential::estimate_relative_pose(x1, x2, K, K);
      g_result_sink = consume(candidate.first) + consume(candidate.second);
    });

    report("estimate_essential_matrix", n, estimate);
    report("estimate_relative_pose", n, pose);
    sizes.push_back({n, estimate, pose});
  }

  for (const Size& entry : sizes) {
    // Bounded, not constant: the ceiling is the measured worst case with headroom.
    REQUIRE(entry.estimate.eigen <= 24);
    REQUIRE(entry.pose.eigen <= 28);
    REQUIRE(entry.estimate.cxx_new == 0);
    REQUIRE(entry.pose.cxx_new == 2);
    if (astra::guard::malloc_layer_available()) {
      REQUIRE(entry.estimate.malloc_layer >= 0);
      REQUIRE(entry.pose.malloc_layer >= 0);
    }
  }
}
