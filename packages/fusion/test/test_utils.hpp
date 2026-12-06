#ifndef PCMS_FUSION_TEST_TEST_UTILS_HPP
#define PCMS_FUSION_TEST_TEST_UTILS_HPP

// The few helpers the Fusion-IO tests need, written against PCMS's installed
// headers (PCMS's own test utilities are not installed).

#include <Kokkos_Core.hpp>
#include <pcms/utility/coordinate_system.hpp>
#include <pcms/utility/coordinate_view.hpp>
#include <pcms/field/field.hpp>
#include <pcms/field/function_space.hpp>
#include <pcms/field/point_evaluator.hpp>
#include <pcms/field/value_array.hpp>
#include <pcms/field/value_view.hpp>
#include <pcms/geometry/geometry.hpp>
#include <pcms/utility/arrays.hpp>
#include <pcms/utility/memory_spaces.hpp>
#include <pcms/fusion/fusion.hpp>
#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

namespace pcms::fusion::test
{

inline constexpr double ExactTol = 1e-12;
inline constexpr double EvalTol = 1e-10;

using pcms::DeviceMemorySpace;
using pcms::HostMemorySpace;
using pcms::Real;

/// Device coordinates and a view of them in a coordinate system.
struct DeviceCoordinates
{
  Kokkos::View<Real**, DeviceMemorySpace> view;
  pcms::CoordinateView<DeviceMemorySpace> coordinate_view;
};

/// Copies interleaved points (dim values per point) to the device.
inline DeviceCoordinates CreateDeviceCoordinateView(
  const std::vector<Real>& pts,
  std::shared_ptr<const pcms::CoordinateSystem> coordinate_system, int dim = 2)
{
  const int n = static_cast<int>(pts.size()) / dim;
  Kokkos::View<Real**, HostMemorySpace> host("host", n, dim);
  for (int i = 0; i < n; ++i) {
    for (int c = 0; c < dim; ++c) {
      host(i, c) = pts[static_cast<size_t>(i) * dim + c];
    }
  }
  Kokkos::View<Real**, DeviceMemorySpace> device("device", n, dim);
  pcms::DeepCopyMismatchLayouts(device, host);
  return DeviceCoordinates{
    device, pcms::CoordinateView<DeviceMemorySpace>{
              std::move(coordinate_system), pcms::MakeRank2View(device)}};
}

/// Copies device coordinates (any layout) to a host view.
template <typename CoordView>
inline Kokkos::View<const Real**, HostMemorySpace> CopyCoordinatesToHost(
  const CoordView& coords_device)
{
  auto coords_view = Kokkos::View<Real**, HostMemorySpace>(
    "coords_view", coords_device.extent(0), coords_device.extent(1));
  auto coords_view_device =
    Kokkos::create_mirror_view(DeviceMemorySpace(), coords_view);
  pcms::ConvertMismatchLayoutView2D(coords_view_device, coords_device);
  Kokkos::deep_copy(coords_view, coords_view_device);
  return coords_view;
}

/// Tags a device output buffer with a field's stored value basis.
template <typename T>
inline pcms::ValueView<T, DeviceMemorySpace> TagLike(
  const pcms::Field<T>& field, Kokkos::View<T**, DeviceMemorySpace> values)
{
  return pcms::ValueView<T, DeviceMemorySpace>(field.GetData().GetValueBasis(),
                                               pcms::MakeRank2View(values));
}

/// Binds `points` (row-major, the geometry's dimension per point) on
/// `geometry`.
inline std::shared_ptr<const pcms::BoundPoints> Bind(
  const pcms::Geometry& geometry, const std::vector<Real>& points,
  pcms::OutOfBoundsPolicy policy = {})
{
  const int dim = geometry.GetCoordinateSystem()->Dimension();
  const auto coords =
    CreateDeviceCoordinateView(points, geometry.GetCoordinateSystem(), dim);
  return geometry.Bind(coords.coordinate_view, policy);
}

/// `op` of `field` evaluated by `evaluator`, on the host: one row per point.
inline Kokkos::View<Real**, HostMemorySpace> EvaluateWith(
  const pcms::PointEvaluator<Real>& evaluator, const pcms::Field<Real>& field)
{
  const auto values = pcms::CopyToHost(evaluator.Evaluate(field));
  const auto from = values.GetValues();
  Kokkos::View<Real**, HostMemorySpace> host("host", from.extent(0),
                                             from.extent(1));
  for (size_t i = 0; i < host.extent(0); ++i) {
    for (size_t c = 0; c < host.extent(1); ++c) {
      host(i, c) = from(i, c);
    }
  }
  return host;
}

/// `op` of `function` at `points` (row-major, in its geometry's coordinates),
/// evaluated through its own space, on the host.
inline Kokkos::View<Real**, HostMemorySpace> EvaluateAt(
  const pcms::Function<Real>& function, const std::vector<Real>& points,
  pcms::DifferentialOperator op = pcms::DifferentialOperator::Value)
{
  const auto& space = function.GetSpace();
  const auto evaluator =
    space.CreatePointEvaluator<Real>(Bind(*space.GetGeometry(), points), op);
  return EvaluateWith(*evaluator, function);
}

/// Gradient of the scalar `function` at `points`: (d/dR, (1/R) d/dphi, d/dZ)
/// per row on a cylindrical (R, phi, Z) geometry.
inline Kokkos::View<Real**, HostMemorySpace> EvaluateGradientAt(
  const pcms::Function<Real>& function, const std::vector<Real>& points)
{
  return EvaluateAt(function, points, pcms::DifferentialOperator::Gradient);
}

/// `op` of the weighted sum of the terms' quantities at `points`, each
/// term's function evaluated on its own.
inline Kokkos::View<Real**, HostMemorySpace> EvaluateTermsAt(
  Quantity quantity, const std::vector<SumTerm>& terms,
  const std::vector<Real>& points,
  pcms::DifferentialOperator op = pcms::DifferentialOperator::Value)
{
  Kokkos::View<Real**, HostMemorySpace> sum;
  for (const auto& term : terms) {
    const auto values = EvaluateAt(
      term.source->CreateFunction(quantity, term.options), points, op);
    if (sum.extent(0) == 0) {
      sum = Kokkos::View<Real**, HostMemorySpace>("sum", values.extent(0),
                                                  values.extent(1));
    }
    for (size_t i = 0; i < values.extent(0); ++i) {
      for (size_t c = 0; c < values.extent(1); ++c) {
        sum(i, c) += term.weight * values(i, c);
      }
    }
  }
  return sum;
}

/// The largest difference of `a` and `b` (host rows of equal extents)
/// relative to the largest magnitude of its column in `b`.
template <typename A, typename B>
Real MaxColumnRelativeDifference(const A& a, const B& b)
{
  Real worst = 0;
  for (size_t c = 0; c < b.extent(1); ++c) {
    Real scale = 0;
    for (size_t i = 0; i < b.extent(0); ++i) {
      scale = std::max(scale, std::abs(b(i, c)));
    }
    for (size_t i = 0; i < b.extent(0); ++i) {
      const Real d = std::abs(a(i, c) - b(i, c));
      worst = std::max(worst, scale > 0 ? d / scale : d);
    }
  }
  return worst;
}

} // namespace pcms::fusion::test

#endif // PCMS_FUSION_TEST_TEST_UTILS_HPP
