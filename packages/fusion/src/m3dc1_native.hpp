#ifndef PCMS_FUSION_SRC_M3DC1_NATIVE_HPP
#define PCMS_FUSION_SRC_M3DC1_NATIVE_HPP

// Private (not installed): M3D-C1 fields evaluated natively, by Kokkos
// kernels on the file's triangles, instead of by Fusion-IO 1.x. Fusion-IO
// 1.x still reads the file (mesh and coefficients); the evaluation reproduces
// m3dc1_field::eval.

#include "pcms/fusion/fusion.hpp"
#include "pcms/localization/candidate_map.hpp"
#include "pcms/localization/shapes.hpp"
#include "pcms/utility/memory_spaces.hpp"
#include <Kokkos_Core.hpp>
#include <memory>
#include <optional>
#include <string>
#include <vector>

class m3dc1_mesh;

namespace pcms::fusion::detail
{

class FusionIOSource;

/// The (R, Z) mesh of an M3D-C1 file: its elements as triangles, binned for
/// the point search, and their frames.
///
/// M3D-C1 stores each triangle as a frame: the origin (x, z), the rotation
/// (co, sn) of its local (xi, eta) axes and the extents a, b, c of its
/// vertices (-b, 0), (a, 0), (0, c) in them (m3dc1_mesh::local_to_global).
/// The triangles are those corners, in the file's order, so an element id is
/// the file's element. Evaluation uses the frames, as 1.x does.
class M3DC1NativeMesh final
{
public:
  /// [element][x, z, co, sn, b]: what global_to_local needs
  using Frames = Kokkos::View<const pcms::Real**, Kokkos::LayoutRight,
                              pcms::DeviceMemorySpace>;

  /// @param mesh a 2D (not stellarator) M3D-C1 mesh
  explicit M3DC1NativeMesh(const m3dc1_mesh& mesh);

  [[nodiscard]] const Frames& GetFrames() const noexcept { return frames_; }

  [[nodiscard]] pcms::LO NumElements() const noexcept
  {
    return static_cast<pcms::LO>(frames_.extent(0));
  }

  /// The toroidal period of the file's mesh (m3dc1_mesh::period).
  [[nodiscard]] pcms::Real ToroidalPeriod() const noexcept { return period_; }

  /// The elements as triangles: the corners of their frames.
  [[nodiscard]] const Kokkos::View<const pcms::Simplex<2>*>& GetTriangles()
    const noexcept
  {
    return triangles_;
  }

  /// The triangles binned on a uniform grid over their bounding box.
  [[nodiscard]] const pcms::CandidateMap<2>& GetCandidateMap() const noexcept
  {
    return candidates_;
  }

  /// Distance from an element's edges within which a point is in it: 1e-4 of
  /// the smallest element's a + b + c (as 1.x's m3dc1_mesh::shared_nodes and
  /// m3dc1_mesh::is_in_element_local; it covers the gaps between neighbours
  /// whose single-precision frames do not quite meet), or the environment
  /// variable PCMS_FUSION_NATIVE_SEARCH_TOLERANCE.
  [[nodiscard]] pcms::Real SearchTolerance() const noexcept
  {
    return tolerance_;
  }

private:
  Frames frames_;
  pcms::Real period_;
  pcms::Real tolerance_;
  Kokkos::View<const pcms::Simplex<2>*> triangles_;
  pcms::CandidateMap<2> candidates_;
};

/// The native binds' search: per point of `rz`, the first (lowest) triangle
/// of its candidates in `map` that contains it within `tolerance`, or -1, in
/// `elements`. With `warm`, a point whose element in `elements` (of the
/// previous search) still contains it keeps it, and only the others are
/// searched.
/// @return the number of points not found
pcms::LO LocateInElementTriangles(
  Kokkos::View<const pcms::Real* [2]> rz,
  Kokkos::View<const pcms::Simplex<2>*> triangles,
  const pcms::CandidateMap<2>& map, pcms::Real tolerance, bool warm,
  Kokkos::View<pcms::LO*, pcms::DeviceMemorySpace> elements);

/// Whether `source` is an M3D-C1 source with a 2D mesh, which
/// CreateM3DC1NativeSource evaluates.
[[nodiscard]] bool EvaluatesNatively(const FusionIOSource& source);

/// An M3D-C1 source whose functions are evaluated natively. GetGeometry()
/// takes (R, phi, Z) points (CylindricalRThetaZ, as the Fusion-IO 1.x
/// source's) and locates their (R, Z) projection in the M3DC1NativeMesh's
/// triangles. CreateFunction creates the fields of `source` on its 2D mesh,
/// axisymmetric or of one toroidal mode (linear runs): the scalar quantities
/// of Fusion-IO 1.x's M3D-C1 reader (poloidal flux and its normalized form,
/// pressures, densities, temperatures, resistivity, radiation,
/// bootstrap-current terms), with Gradient and Hessian, and its vectors
/// (electric and magnetic field, vector potential, current density, fluid
/// velocity) as physical cylindrical components. Quantities() lists
/// those whose stored fields the file has; times and series are `wrapped`'s.
/// @param source an M3D-C1 source
/// @param wrapped the Fusion-IO 1.x source of `source`
/// @param path the file `source` reads
/// @throws pcms_error if the file's mesh is not a 2D M3D-C1 mesh
std::shared_ptr<Source> CreateM3DC1NativeSource(
  std::shared_ptr<FusionIOSource> source, std::shared_ptr<Source> wrapped,
  const std::string& path);

/// pcms::fusion::CreateSum of the terms of a source from
/// CreateM3DC1NativeSource; nullopt for other sources.
[[nodiscard]] std::optional<pcms::Function<pcms::Real>> CreateM3DC1NativeSum(
  Quantity quantity, const std::vector<SumTerm>& terms);

} // namespace pcms::fusion::detail

#endif // PCMS_FUSION_SRC_M3DC1_NATIVE_HPP
